"""Shared frame selection and local CFA sampling for lunar Drizzle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .extractor import ExtractedDataset
from .io_formats import bayer_channel_slices
from .registration import AlignmentResult


@dataclass(frozen=True)
class LunarAPSelection:
    indices: np.ndarray
    weights: np.ndarray
    phases_xy: np.ndarray  # (R/B or Mono, selected frames, xy), in raw pixels
    is_sky: bool
    offset_xy: np.ndarray  # reference AP center relative to the crop center
    centers_xy: np.ndarray  # mapped raw center of each selected AP window
    origins_xy: np.ndarray  # even raw origin before sensor clipping


@dataclass(frozen=True)
class LunarSamplingPlan:
    aps: tuple[LunarAPSelection, ...]
    angles_deg: np.ndarray
    has_rotation: bool
    scale: float
    is_color: bool
    bayer_pattern: str
    channel_scales: np.ndarray      # forward chromatic magnification, relative to G
    channel_offsets_xy: np.ndarray  # (channel, frame, xy), forward translation in crop coordinates
    crop_hw: tuple[int, int]
    ap_size: int
    key: tuple

    @property
    def requires_coverage_check(self) -> bool:
        return self.has_rotation or bool(np.any(self.channel_scales != 1.0))


def lunar_sampling_key(
    dataset: ExtractedDataset,
    alignment: AlignmentResult,
    eligible_indices: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    scale: float,
    keep_frac: Optional[float],
    *,
    use_quality_weights: bool,
    use_rgb_align: bool,
    derot_rate_deg_per_min: float,
    epoch_offset_deg: float,
) -> tuple:
    """Identify the inputs that affect the shared AP selection and projection geometry."""
    is_color = is_color and dataset.rgb_crops is None
    included = dataset.included.tobytes()
    eligible = np.intersect1d(eligible_indices, np.flatnonzero(dataset.included)).tobytes()
    fraction = 1.0 if keep_frac is None else float(np.clip(keep_frac, 0.01, 1.0))
    timestamps = dataset.timestamps_sec.tobytes() if derot_rate_deg_per_min else b""
    chromatic = ()
    if is_color and use_rgb_align:
        chromatic = tuple(tuple(alignment.rgb_offsets_2x[c]) for c in (0, 2)) + tuple(alignment.rgb_scales)
    return (
        id(dataset), id(alignment), dataset.crop_h, dataset.crop_w, included, eligible, timestamps,
        is_color, bayer_pattern.upper(), scale, fraction, use_quality_weights, use_rgb_align,
        derot_rate_deg_per_min, epoch_offset_deg, chromatic,
    )


def _local_phases(
    centers_xy: np.ndarray,
    ap_offset: np.ndarray,
    channel_sites: np.ndarray,
    channel_scales: np.ndarray,
    channel_offsets: np.ndarray,
    period: float,
    cosine: np.ndarray,
    sine: np.ndarray,
) -> np.ndarray:
    """Locate the nearest CFA sample to the AP center after its actual transform."""
    ox, oy = ap_offset
    inverse_offset = np.column_stack((cosine * ox + sine * oy - ox, -sine * ox + cosine * oy - oy))
    green_center = centers_xy + inverse_offset
    raw_center = green_center[None, :, :] * channel_scales[:, None, None] + channel_offsets
    # Keep phases in units of the individual CFA lattice. Isotropic magnification
    # commutes with rotation and is handled separately in the footprint.
    displacement = (channel_sites[:, None, :] - raw_center + period / 2) % period - period / 2
    x, y = displacement[:, :, 0], displacement[:, :, 1]
    return np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1) % period


def _diverse_order(
    rank: np.ndarray, scores: np.ndarray, phases: np.ndarray, n_keep: int, bins: int
) -> np.ndarray:
    """Fill unrepresented R/B phase cells with the sharpest comparable frames."""
    cutoff = scores[rank[n_keep - 1]]
    # The keep slider still sets the count. A phase gain can trade at most 10% of
    # the original cutoff score, so severely blurred frames cannot fill a gap.
    minimum = cutoff - 0.10 * abs(cutoff) if math.isfinite(cutoff) else cutoff
    pool = rank[scores[rank] >= minimum]
    cells_xy = np.floor(phases[:, pool] * (bins / 2.0) + 0.5).astype(np.intp) % bins
    cells = cells_xy[:, :, 0] + bins * cells_xy[:, :, 1]
    # Frames with the same pair of cells offer the same coverage gain.
    _, first = np.unique(cells[0] * bins**2 + cells[1], return_index=True)
    reps = np.sort(first)
    red, blue = cells[:, reps]
    seen_r = np.zeros(bins**2, dtype=bool)
    seen_b = np.zeros_like(seen_r)
    chosen = []
    for _ in range(min(n_keep, len(reps))):
        gain = (~seen_r[red]).astype(np.int8) + (~seen_b[blue])
        best = int(np.argmax(gain))
        if gain[best] == 0:
            break
        # Representatives are still in local-sharpness order for equal gains.
        chosen.append(pool[reps[best]])
        seen_r[red[best]] = True
        seen_b[blue[best]] = True
    selected = np.asarray(chosen, dtype=np.intp)
    used = np.zeros(len(rank), dtype=bool)
    used[selected] = True
    return np.concatenate((selected, rank[~used[rank]][:n_keep - len(selected)]))


def build_lunar_sampling_plan(
    dataset: ExtractedDataset,
    alignment: AlignmentResult,
    eligible_indices: np.ndarray,
    is_color: bool,
    bayer_pattern: str,
    scale: float,
    keep_frac: Optional[float] = None,
    *,
    use_quality_weights: bool = False,
    use_rgb_align: bool = True,
    derot_rate_deg_per_min: float = 0.0,
    epoch_offset_deg: float = 0.0,
    cancel_flag: Optional[Callable[[], bool]] = None,
) -> LunarSamplingPlan:
    """Pick the actual per-AP frames once for both projection and kernel estimation."""
    is_color = is_color and dataset.rgb_crops is None
    lunar = alignment.lunar_ap
    if lunar is None:
        raise ValueError("需要月面 AP 配准结果")

    eligible = np.intersect1d(eligible_indices, np.flatnonzero(dataset.included))
    fraction = 1.0 if keep_frac is None else float(np.clip(keep_frac, 0.01, 1.0))
    timestamps = dataset.timestamps_sec[dataset.included]
    t_mid = (float(timestamps.min()) + float(timestamps.max())) / 2 if timestamps.size else 0.0
    angles = epoch_offset_deg - (derot_rate_deg_per_min / 60.0) * (dataset.timestamps_sec - t_mid)
    has_rotation = bool(np.any(np.abs(angles[eligible]) > 1e-4))
    radians = np.deg2rad(angles) if has_rotation else np.zeros_like(angles)
    cosine, sine = np.cos(radians), np.sin(radians)

    crop_size = np.array([dataset.crop_w, dataset.crop_h])
    global_shift = alignment.shifts_xy - dataset.origins - crop_size / 2
    if is_color:
        sites = bayer_channel_slices(bayer_pattern)
        channel_sites = np.array([sites["R"][::-1], sites["B"][::-1]])
    else:
        channel_sites = np.zeros((1, 2))
    channels = 3 if is_color else 1
    phase_channels = [0, 2] if is_color else [0]
    channel_scales = np.ones(channels)
    channel_offsets = np.zeros((channels, len(dataset.crops), 2))
    if is_color and use_rgb_align:
        channel_scales[phase_channels] = np.asarray(alignment.rgb_scales)[phase_channels]
        sensor_center = 0.5 * np.array([dataset.sensor_width, dataset.sensor_height])
        # q_global - center = magnification * (p_global - center) + shift.
        # Conjugate by the moving crop origin to express the same transform in its pixels.
        shift = 0.5 * np.array([alignment.rgb_offsets_2x[c] for c in phase_channels])
        channel_offsets[phase_channels] = (
            shift[:, None, :] + (channel_scales[phase_channels, None, None] - 1.0) * (dataset.origins - sensor_center)
        )
    phase_scales = channel_scales[phase_channels]
    phase_offsets = channel_offsets[phase_channels]
    period = 2.0 if is_color else 1.0
    bins = max(2, min(8, 2 * math.ceil(scale)))

    aps = []
    for m, center in enumerate(lunar.ap_centers):
        if cancel_flag and cancel_flag():
            raise InterruptedError("已取消")
        cand = eligible[lunar.ap_valid[m, eligible]]
        centers = center + global_shift[cand] + lunar.ap_shifts[m, cand]
        # Use the same even window and bounds as reconstruction, including partial APs.
        upper_left = 2 * np.rint((centers - lunar.ap_size // 2) / 2)
        visible = np.all((upper_left < crop_size) & (upper_left + lunar.ap_size > 0), axis=1)
        cand, centers = cand[visible], centers[visible]
        origins = upper_left[visible].astype(np.intp)
        is_sky = bool(lunar.is_sky is not None and lunar.is_sky[m])
        phases = _local_phases(
            centers, center - crop_size / 2, channel_sites,
            phase_scales, phase_offsets[:, cand], period, cosine[cand], sine[cand],
        )
        scores = np.where(np.isfinite(lunar.ap_quality[m, cand]), lunar.ap_quality[m, cand], -np.inf)
        n_keep = min(len(cand), max(1, int(round(len(cand) * fraction))))
        # A clipped Bayer window needs the full frame budget at the sensor edge:
        # some output-border pixels can only be reached by a few CFA samples.
        touches_edge = is_color and np.any((origins <= 0) | (origins + lunar.ap_size >= crop_size))
        if is_sky and n_keep and not touches_edge:
            n_sky = min(n_keep, max(4, int(round(3.0 * scale))))
            positions = np.linspace(0, len(cand) - 1, n_sky, dtype=int)
            if is_color and n_sky < n_keep:
                # Sky does not set the lunar kernel width. Keep complementary
                # Bayer phases in this smaller selection for the chosen width.
                rank = np.arange(len(cand))
                diverse = _diverse_order(rank, np.ones(len(cand)), phases, n_sky, bins)
                choices = np.r_[positions, centers.argmin(axis=0), centers.argmax(axis=0), diverse]
                _, first = np.unique(choices, return_index=True)
                positions = np.sort(choices[np.sort(first)[:n_keep]])
        elif n_keep < len(cand):
            rank = np.argsort(-scores, kind="stable")
            if is_color and n_keep > 1:
                positions = _diverse_order(rank, scores, phases, n_keep, bins)
            else:
                positions = rank[:n_keep]
            positions.sort()
        else:
            positions = np.arange(len(cand))

        weights = np.ones(len(positions))
        kept_scores = scores[positions]
        if use_quality_weights and len(weights) and np.isfinite(kept_scores).all():
            q25, median, q75 = np.percentile(kept_scores, [25, 50, 75])
            weights = np.clip(1.0 + 0.35 * (kept_scores - median) / max(float(q75 - q25), 1e-6), 0.4, 1.8)
        aps.append(LunarAPSelection(
            cand[positions], weights, phases[:, positions], is_sky, center - crop_size / 2,
            centers[positions], origins[positions],
        ))
    key = lunar_sampling_key(
        dataset, alignment, eligible, is_color, bayer_pattern, scale, keep_frac,
        use_quality_weights=use_quality_weights, use_rgb_align=use_rgb_align,
        derot_rate_deg_per_min=derot_rate_deg_per_min, epoch_offset_deg=epoch_offset_deg,
    )
    return LunarSamplingPlan(
        tuple(aps), angles, has_rotation, scale, is_color, bayer_pattern.upper(), channel_scales, channel_offsets,
        (dataset.crop_h, dataset.crop_w), lunar.ap_size, key,
    )
