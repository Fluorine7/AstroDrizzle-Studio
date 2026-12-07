use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ndarray::{Array2, Array3, ArrayView3};

use crate::extractor::CancelFlag;
use crate::numeric::{linspace_indices, median, percentile};
use crate::{
    AlignmentResult, BayerPattern, CoreError, CoreResult, ExtractedDataset, bayer_channel_slices,
};

#[derive(Debug, Clone, PartialEq)]
pub struct LunarAPSelection {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    /// Phase coordinates for R/B or mono, indexed by (phase channel, frame, xy).
    pub phases_xy: Array3<f64>,
    pub is_sky: bool,
    pub offset_xy: [f64; 2],
    pub centers_xy: Array2<f64>,
    pub origins_xy: Array2<i32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LunarSamplingPlan {
    pub aps: Vec<LunarAPSelection>,
    pub angles_deg: Vec<f64>,
    pub has_rotation: bool,
    pub scale: f64,
    pub is_color: bool,
    pub bayer_pattern: BayerPattern,
    pub channel_scales: Vec<f64>,
    pub channel_offsets_xy: Array3<f64>,
    pub crop_hw: [usize; 2],
    pub ap_size: usize,
    pub key: u64,
}

impl LunarSamplingPlan {
    pub fn requires_coverage_check(&self) -> bool {
        self.has_rotation
            || self
                .channel_scales
                .iter()
                .any(|scale| (*scale - 1.0).abs() > f64::EPSILON)
    }
}

#[derive(Clone)]
pub struct LunarSamplingOptions {
    pub keep_frac: Option<f64>,
    pub use_quality_weights: bool,
    pub use_rgb_align: bool,
    pub derot_rate_deg_per_min: f64,
    pub epoch_offset_deg: f64,
    pub cancel_flag: Option<Arc<CancelFlag>>,
}

impl Default for LunarSamplingOptions {
    fn default() -> Self {
        Self {
            keep_frac: None,
            use_quality_weights: false,
            use_rgb_align: true,
            derot_rate_deg_per_min: 0.0,
            epoch_offset_deg: 0.0,
            cancel_flag: None,
        }
    }
}

pub fn lunar_sampling_key(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    eligible_indices: &[usize],
    is_color: bool,
    bayer_pattern: BayerPattern,
    scale: f64,
    options: &LunarSamplingOptions,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    dataset.included.hash(&mut hasher);
    eligible_indices.hash(&mut hasher);
    dataset.crop_h.hash(&mut hasher);
    dataset.crop_w.hash(&mut hasher);
    is_color.hash(&mut hasher);
    bayer_pattern.hash(&mut hasher);
    scale.to_bits().hash(&mut hasher);
    options
        .keep_frac
        .unwrap_or(1.0)
        .clamp(0.01, 1.0)
        .to_bits()
        .hash(&mut hasher);
    options.derot_rate_deg_per_min.to_bits().hash(&mut hasher);
    options.epoch_offset_deg.to_bits().hash(&mut hasher);
    if options.derot_rate_deg_per_min != 0.0 {
        for value in &dataset.timestamps_sec {
            value.to_bits().hash(&mut hasher);
        }
    }
    if is_color && options.use_rgb_align {
        for channel in [0_usize, 2] {
            for value in alignment.rgb_offsets_2x[channel] {
                value.to_bits().hash(&mut hasher);
            }
        }
        for value in alignment.rgb_scales {
            value.to_bits().hash(&mut hasher);
        }
    }
    hasher.finish()
}

#[allow(
    clippy::too_many_arguments,
    reason = "the arguments form one fixed lunar sampling calculation"
)]
fn local_phases(
    centers_xy: Array2<f64>,
    ap_offset: [f64; 2],
    channel_sites: &[[f64; 2]],
    channel_scales: &[f64],
    channel_offsets: Array3<f64>,
    period: f64,
    cosine: &[f64],
    sine: &[f64],
) -> Array3<f64> {
    let frame_count = centers_xy.nrows();
    let phase_channels = channel_sites.len();
    let mut output = Array3::<f64>::zeros((phase_channels, frame_count, 2));
    for frame in 0..frame_count {
        let inverse_offset = [
            cosine[frame] * ap_offset[0] + sine[frame] * ap_offset[1] - ap_offset[0],
            -sine[frame] * ap_offset[0] + cosine[frame] * ap_offset[1] - ap_offset[1],
        ];
        let green_center = [
            centers_xy[(frame, 0)] + inverse_offset[0],
            centers_xy[(frame, 1)] + inverse_offset[1],
        ];
        for channel in 0..phase_channels {
            let raw_center = [
                green_center[0] * channel_scales[channel] + channel_offsets[(channel, frame, 0)],
                green_center[1] * channel_scales[channel] + channel_offsets[(channel, frame, 1)],
            ];
            let displacement = [
                (channel_sites[channel][0] - raw_center[0] + period / 2.0).rem_euclid(period)
                    - period / 2.0,
                (channel_sites[channel][1] - raw_center[1] + period / 2.0).rem_euclid(period)
                    - period / 2.0,
            ];
            output[(channel, frame, 0)] = (cosine[frame] * displacement[0]
                - sine[frame] * displacement[1])
                .rem_euclid(period);
            output[(channel, frame, 1)] = (sine[frame] * displacement[0]
                + cosine[frame] * displacement[1])
                .rem_euclid(period);
        }
    }
    output
}

fn diverse_order(
    rank: &[usize],
    scores: &[f64],
    phases: ArrayView3<'_, f64>,
    n_keep: usize,
    bins: usize,
) -> Vec<usize> {
    if n_keep == 0 || rank.is_empty() {
        return Vec::new();
    }
    let cutoff = scores[rank[n_keep.min(rank.len()) - 1]];
    let minimum = if cutoff.is_finite() {
        cutoff - 0.10 * cutoff.abs()
    } else {
        cutoff
    };
    let pool = rank
        .iter()
        .copied()
        .filter(|index| scores[*index] >= minimum)
        .collect::<Vec<_>>();
    if pool.is_empty() {
        return rank.iter().copied().take(n_keep).collect();
    }
    let mut cells = vec![[0_usize; 2]; pool.len()];
    for (pool_index, frame_index) in pool.iter().copied().enumerate() {
        for channel in 0..2 {
            cells[pool_index][channel] =
                ((phases[(channel, frame_index, 0)] * bins as f64 / 2.0 + 0.5).floor() as isize)
                    .rem_euclid(bins as isize) as usize
                    + bins
                        * ((phases[(channel, frame_index, 1)] * bins as f64 / 2.0 + 0.5).floor()
                            as isize)
                            .rem_euclid(bins as isize) as usize;
        }
    }
    let mut seen_pairs = HashSet::new();
    let mut representatives = Vec::new();
    for (position, cell) in cells.iter().enumerate() {
        if seen_pairs.insert([cell[0], cell[1]]) {
            representatives.push(position);
        }
    }
    representatives.sort_unstable();
    let mut seen_red = vec![false; bins * bins];
    let mut seen_blue = vec![false; bins * bins];
    let mut chosen = Vec::new();
    for _ in 0..n_keep.min(representatives.len()) {
        let mut best = 0_usize;
        let mut best_gain = 0_u8;
        for (position, representative) in representatives.iter().copied().enumerate() {
            let gain = u8::from(!seen_red[cells[representative][0]])
                + u8::from(!seen_blue[cells[representative][1]]);
            if gain > best_gain {
                best_gain = gain;
                best = position;
            }
        }
        if best_gain == 0 {
            break;
        }
        let representative = representatives.remove(best);
        chosen.push(pool[representative]);
        seen_red[cells[representative][0]] = true;
        seen_blue[cells[representative][1]] = true;
    }
    let mut used = vec![false; rank.len()];
    for index in &chosen {
        if let Some(position) = rank.iter().position(|value| value == index) {
            used[position] = true;
        }
    }
    for (position, index) in rank.iter().copied().enumerate() {
        if chosen.len() >= n_keep {
            break;
        }
        if !used[position] {
            chosen.push(index);
        }
    }
    chosen
}

pub fn build_lunar_sampling_plan(
    dataset: &ExtractedDataset,
    alignment: &AlignmentResult,
    eligible_indices: &[usize],
    is_color: bool,
    bayer_pattern: BayerPattern,
    scale: f64,
    options: &LunarSamplingOptions,
) -> CoreResult<LunarSamplingPlan> {
    let lunar = alignment
        .lunar_ap
        .as_ref()
        .ok_or_else(|| CoreError::invalid_data("需要月面 AP 配准结果"))?;
    let mut eligible = eligible_indices
        .iter()
        .copied()
        .filter(|index| dataset.included[*index])
        .collect::<Vec<_>>();
    eligible.sort_unstable();
    eligible.dedup();
    let fraction = options.keep_frac.unwrap_or(1.0).clamp(0.01, 1.0);
    let included_timestamps = dataset
        .timestamps_sec
        .iter()
        .zip(&dataset.included)
        .filter_map(|(time, included)| included.then_some(*time))
        .collect::<Vec<_>>();
    let timestamp_midpoint = if included_timestamps.is_empty() {
        0.0
    } else {
        included_timestamps
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            + included_timestamps
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
    } / 2.0;
    let angles = dataset
        .timestamps_sec
        .iter()
        .map(|time| {
            options.epoch_offset_deg
                - (options.derot_rate_deg_per_min / 60.0) * (time - timestamp_midpoint)
        })
        .collect::<Vec<_>>();
    let has_rotation = eligible.iter().any(|index| angles[*index].abs() > 1e-4);
    let radians = if has_rotation {
        angles
            .iter()
            .map(|angle| angle.to_radians())
            .collect::<Vec<_>>()
    } else {
        vec![0.0; angles.len()]
    };
    let cosine = radians.iter().map(|value| value.cos()).collect::<Vec<_>>();
    let sine = radians.iter().map(|value| value.sin()).collect::<Vec<_>>();
    let crop_size = [dataset.crop_w as f64, dataset.crop_h as f64];
    let global_shift = alignment
        .shifts_xy
        .iter()
        .zip(&dataset.origins)
        .map(|(shift, origin)| {
            [
                shift[0] - f64::from(origin[0]) - crop_size[0] / 2.0,
                shift[1] - f64::from(origin[1]) - crop_size[1] / 2.0,
            ]
        })
        .collect::<Vec<_>>();
    let slices = bayer_channel_slices(bayer_pattern);
    let channel_sites = if is_color {
        vec![
            [slices.red.1 as f64, slices.red.0 as f64],
            [slices.blue.1 as f64, slices.blue.0 as f64],
        ]
    } else {
        vec![[0.0, 0.0]]
    };
    let channels = if is_color { 3 } else { 1 };
    let phase_channels = if is_color {
        vec![0_usize, 2]
    } else {
        vec![0_usize]
    };
    let mut channel_scales = vec![1.0; channels];
    let mut channel_offsets = Array3::<f64>::zeros((channels, dataset.len(), 2));
    if is_color && options.use_rgb_align {
        for (position, channel) in phase_channels.iter().copied().enumerate() {
            channel_scales[channel] = alignment.rgb_scales[channel];
            let sensor_center = [
                dataset.sensor_width as f64 * 0.5,
                dataset.sensor_height as f64 * 0.5,
            ];
            let shift = [
                alignment.rgb_offsets_2x[channel][0] * 0.5,
                alignment.rgb_offsets_2x[channel][1] * 0.5,
            ];
            for frame in 0..dataset.len() {
                for axis in 0..2 {
                    channel_offsets[(channel, frame, axis)] = shift[axis]
                        + (channel_scales[channel] - 1.0)
                            * match axis {
                                0 => dataset.origins[frame][0] as f64 - sensor_center[0],
                                _ => dataset.origins[frame][1] as f64 - sensor_center[1],
                            };
                }
            }
            let _ = position;
        }
    }
    let phase_scales = phase_channels
        .iter()
        .map(|channel| channel_scales[*channel])
        .collect::<Vec<_>>();
    let period = if is_color { 2.0 } else { 1.0 };
    let bins = (2 * scale.ceil() as usize).clamp(2, 8);
    let mut selections = Vec::with_capacity(lunar.ap_centers.len());
    for (ap_index, center) in lunar.ap_centers.iter().copied().enumerate() {
        if options.cancel_flag.as_ref().is_some_and(|cancel| cancel()) {
            return Err(CoreError::Interrupted);
        }
        let mut candidates = eligible
            .iter()
            .copied()
            .filter(|index| lunar.ap_valid[(ap_index, *index)])
            .collect::<Vec<_>>();
        let mut centers = candidates
            .iter()
            .map(|index| {
                [
                    center[0] + global_shift[*index][0] + lunar.ap_shifts[(ap_index, *index, 0)],
                    center[1] + global_shift[*index][1] + lunar.ap_shifts[(ap_index, *index, 1)],
                ]
            })
            .collect::<Vec<_>>();
        let upper_left = centers
            .iter()
            .map(|value| {
                [
                    round_ties_even((value[0] - (lunar.ap_size / 2) as f64) / 2.0) * 2.0,
                    round_ties_even((value[1] - (lunar.ap_size / 2) as f64) / 2.0) * 2.0,
                ]
            })
            .collect::<Vec<_>>();
        let visible = upper_left
            .iter()
            .map(|origin| {
                origin[0] < crop_size[0]
                    && origin[0] + lunar.ap_size as f64 > 0.0
                    && origin[1] < crop_size[1]
                    && origin[1] + lunar.ap_size as f64 > 0.0
            })
            .collect::<Vec<_>>();
        let old_candidates = candidates;
        candidates = old_candidates
            .iter()
            .zip(&visible)
            .filter_map(|(candidate, visible)| visible.then_some(*candidate))
            .collect();
        centers = centers
            .into_iter()
            .zip(&visible)
            .filter_map(|(center, visible)| visible.then_some(center))
            .collect();
        let origins = upper_left
            .into_iter()
            .zip(&visible)
            .filter_map(|(origin, visible)| visible.then_some(origin))
            .collect::<Vec<_>>();
        let centers_array = Array2::from_shape_vec((centers.len(), 2), centers.concat())
            .map_err(|error| CoreError::invalid_data(error.to_string()))?;
        let phase_offsets = Array3::from_shape_fn(
            (phase_channels.len(), candidates.len(), 2),
            |(channel, local_frame, axis)| {
                channel_offsets[(phase_channels[channel], candidates[local_frame], axis)]
            },
        );
        let phases = local_phases(
            centers_array.clone(),
            [
                center[0] - crop_size[0] / 2.0,
                center[1] - crop_size[1] / 2.0,
            ],
            &channel_sites,
            &phase_scales,
            phase_offsets,
            period,
            &candidates
                .iter()
                .map(|index| cosine[*index])
                .collect::<Vec<_>>(),
            &candidates
                .iter()
                .map(|index| sine[*index])
                .collect::<Vec<_>>(),
        );
        let scores = candidates
            .iter()
            .map(|index| {
                let value = lunar.ap_quality[(ap_index, *index)];
                if value.is_finite() {
                    value
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect::<Vec<_>>();
        let n_keep = (candidates.len() as f64 * fraction)
            .round_ties_even()
            .max(1.0) as usize;
        let n_keep = n_keep.min(candidates.len());
        let is_sky = lunar.is_sky.as_ref().is_some_and(|sky| sky[ap_index]);
        let touches_edge = is_color
            && origins.iter().any(|origin| {
                origin[0] <= 0.0
                    || origin[1] <= 0.0
                    || origin[0] + lunar.ap_size as f64 >= dataset.crop_w as f64
                    || origin[1] + lunar.ap_size as f64 >= dataset.crop_h as f64
            });
        let mut positions = if is_sky && n_keep > 0 && !touches_edge {
            let n_sky = n_keep.min((3.0 * scale).round_ties_even().max(4.0) as usize);
            let mut positions = linspace_indices(candidates.len(), n_sky);
            if is_color && n_sky < n_keep && phase_channels.len() >= 2 {
                let rank = (0..candidates.len()).collect::<Vec<_>>();
                let diverse = diverse_order(
                    &rank,
                    &vec![1.0; candidates.len()],
                    phases.view(),
                    n_sky,
                    bins,
                );
                let mut choices = positions.clone();
                choices.extend(min_max_indices(&centers_array));
                choices.extend(diverse);
                let mut seen = HashSet::new();
                choices.retain(|value| seen.insert(*value));
                positions = choices.into_iter().take(n_keep).collect();
            }
            positions
        } else if n_keep < candidates.len() {
            let mut rank = (0..candidates.len()).collect::<Vec<_>>();
            rank.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then_with(|| a.cmp(b)));
            if is_color && n_keep > 1 && phase_channels.len() >= 2 {
                diverse_order(&rank, &scores, phases.view(), n_keep, bins)
            } else {
                rank.into_iter().take(n_keep).collect()
            }
        } else {
            (0..candidates.len()).collect()
        };
        positions.sort_unstable();
        let mut weights = vec![1.0; positions.len()];
        let kept_scores = positions
            .iter()
            .map(|index| scores[*index])
            .collect::<Vec<_>>();
        if options.use_quality_weights
            && !kept_scores.is_empty()
            && kept_scores.iter().all(|value| value.is_finite())
        {
            let q25 = percentile(&kept_scores, 0.25);
            let median = median(&kept_scores);
            let q75 = percentile(&kept_scores, 0.75);
            for (weight, score) in weights.iter_mut().zip(&kept_scores) {
                *weight = (1.0 + 0.35 * (score - median) / (q75 - q25).max(1e-6)).clamp(0.4, 1.8);
            }
        }
        let selected_indices = positions
            .iter()
            .map(|position| candidates[*position])
            .collect::<Vec<_>>();
        let selected_phases = Array3::from_shape_fn(
            (phase_channels.len(), positions.len(), 2),
            |(channel, frame, axis)| phases[(channel, positions[frame], axis)],
        );
        let selected_centers = Array2::from_shape_fn((positions.len(), 2), |(frame, axis)| {
            centers_array[(positions[frame], axis)]
        });
        let selected_origins = Array2::from_shape_fn((positions.len(), 2), |(frame, axis)| {
            origins[positions[frame]][axis] as i32
        });
        selections.push(LunarAPSelection {
            indices: selected_indices,
            weights,
            phases_xy: selected_phases,
            is_sky,
            offset_xy: [
                center[0] - crop_size[0] / 2.0,
                center[1] - crop_size[1] / 2.0,
            ],
            centers_xy: selected_centers,
            origins_xy: selected_origins,
        });
    }
    Ok(LunarSamplingPlan {
        aps: selections,
        angles_deg: angles,
        has_rotation,
        scale,
        is_color,
        bayer_pattern,
        channel_scales,
        channel_offsets_xy: channel_offsets,
        crop_hw: [dataset.crop_h, dataset.crop_w],
        ap_size: lunar.ap_size,
        key: lunar_sampling_key(
            dataset,
            alignment,
            &eligible,
            is_color,
            bayer_pattern,
            scale,
            options,
        ),
    })
}

fn min_max_indices(values: &Array2<f64>) -> Vec<usize> {
    let mut minima = [0_usize; 2];
    let mut maxima = [0_usize; 2];
    for axis in 0..2 {
        for index in 1..values.nrows() {
            if values[(index, axis)] < values[(minima[axis], axis)] {
                minima[axis] = index;
            }
            if values[(index, axis)] > values[(maxima[axis], axis)] {
                maxima[axis] = index;
            }
        }
    }
    vec![minima[0], minima[1], maxima[0], maxima[1]]
}

fn round_ties_even(value: f64) -> f64 {
    value.round_ties_even()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use ndarray::Array3;

    use super::{LunarSamplingOptions, build_lunar_sampling_plan};
    use crate::{
        AlignmentResult, BayerPattern, ExtractedDataset, LunarAPData, MonoStack, TargetMode,
        Tensor3,
    };

    fn phase_fixture() -> (ExtractedDataset, AlignmentResult) {
        let frames = 32;
        let crops = Tensor3::<f32>::zeros(frames, 128, 224).expect("crops");
        let mut centroids = vec![[112.0, 64.0]; frames];
        let offsets = [-1.0, -0.5, 0.0, 0.5];
        for frame in 0..16 {
            centroids[frame][0] += offsets[frame % 4];
            centroids[frame][1] += offsets[frame / 4];
        }
        let dataset = ExtractedDataset {
            source_path: "synthetic".into(),
            mode: TargetMode::Lunar,
            is_color: true,
            bayer_pattern: BayerPattern::Rggb,
            crop_size: 224,
            raw_max: 1.0,
            frame_names: (0..frames).map(|value| value.to_string()).collect(),
            crops: MonoStack::F32(crops),
            rgb_crops: None,
            origins: vec![[0, 0]; frames],
            centroids: centroids.clone(),
            timestamps_sec: (0..frames).map(|index| index as f64 / 30.0).collect(),
            fluxes: vec![1.0; frames],
            peaks: vec![1.0; frames],
            sharp_raw: vec![1.0; frames],
            sharp_norm: vec![1.0; frames],
            lap_norm: vec![1.0; frames],
            included: vec![true; frames],
            exclude_reasons: vec![String::new(); frames],
            bg_vals: vec![vec![0.0; 4]; frames],
            static_masks: None,
            static_centers: Vec::new(),
            sensor_width: 224,
            sensor_height: 128,
            crop_h: 128,
            crop_w: 224,
            rgb_bg_vals: None,
        };
        let lower = vec![0.95; 16];
        let higher = vec![1.0; 16];
        let first_quality = [higher.clone(), lower.clone()].concat();
        let second_quality = [lower.clone(), higher.clone()].concat();
        let lunar_ap = LunarAPData {
            ap_centers: vec![[48.0, 64.0], [176.0, 64.0]],
            ap_size: 48,
            ap_shifts: Array3::zeros((2, frames, 2)),
            ap_quality: ndarray::stack(
                ndarray::Axis(0),
                &[
                    ndarray::Array1::from(first_quality).view(),
                    ndarray::Array1::from(second_quality).view(),
                ],
            )
            .expect("quality"),
            ap_valid: ndarray::Array2::from_elem((2, frames), true),
            ref_frame_idx: 0,
            has_texture: vec![true, true],
            is_sky: None,
        };
        let alignment = AlignmentResult {
            shifts_xy: centroids,
            alphas: vec![1.0; frames],
            q_sharp: vec![1.0; frames],
            nrmse: vec![0.0; frames],
            quality_score: (0..frames)
                .map(|index| -2.0 + 4.0 * index as f64 / (frames - 1) as f64)
                .collect(),
            rgb_offsets_2x: [[0.0; 2]; 3],
            reference_model: Array3::zeros((1, 1, 1)),
            lunar_ap: Some(lunar_ap),
            rgb_scales: [1.0; 3],
        };
        (dataset, alignment)
    }

    #[test]
    fn complementary_phases_are_selected_at_the_same_keep_count() {
        let (dataset, alignment) = phase_fixture();
        let eligible = (0..dataset.len()).collect::<Vec<_>>();
        let plan = build_lunar_sampling_plan(
            &dataset,
            &alignment,
            &eligible,
            true,
            BayerPattern::Rggb,
            2.0,
            &LunarSamplingOptions {
                keep_frac: Some(0.5),
                ..Default::default()
            },
        )
        .expect("plan");
        assert_eq!(plan.aps.len(), 2);
        for ap in plan.aps {
            assert_eq!(ap.indices.len(), 16);
            for channel in 0..2 {
                let unique = (0..ap.phases_xy.shape()[1])
                    .map(|frame| {
                        (
                            ap.phases_xy[(channel, frame, 0)].to_bits(),
                            ap.phases_xy[(channel, frame, 1)].to_bits(),
                        )
                    })
                    .collect::<HashSet<_>>();
                assert_eq!(unique.len(), 16);
            }
        }
    }
}
