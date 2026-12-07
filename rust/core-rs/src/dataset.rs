use std::fs::File;
use std::path::PathBuf;

use bytemuck::{Pod, Zeroable, try_cast_slice, try_cast_slice_mut};
use memmap2::MmapMut;
use ndarray::{Array2, ArrayView2, ShapeError};

use crate::{BayerPattern, CoreError, CoreResult, TargetMode};

const MEMORY_MAP_THRESHOLD_BYTES: usize = 1_200_000_000;

enum StorageInner<T> {
    Owned(Vec<T>),
    Mapped {
        mapping: MmapMut,
        _file: File,
        sample_count: usize,
    },
}

pub struct Storage<T> {
    inner: StorageInner<T>,
}

impl<T: Pod + Zeroable> Storage<T> {
    pub fn zeroed(sample_count: usize) -> CoreResult<Self> {
        let byte_count = sample_count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| CoreError::invalid_data("array byte size overflows usize"))?;
        if byte_count <= MEMORY_MAP_THRESHOLD_BYTES {
            return Ok(Self {
                inner: StorageInner::Owned(vec![T::zeroed(); sample_count]),
            });
        }

        let file = tempfile::tempfile()?;
        file.set_len(byte_count as u64)?;
        // SAFETY: the file is a newly created anonymous temporary file, its length
        // is set before mapping, and this process exclusively owns the handle.
        let mut mapping = unsafe { memmap2::MmapOptions::new().map_mut(&file)? };
        let bytes = mapping
            .as_mut()
            .get_mut(..byte_count)
            .ok_or_else(|| CoreError::invalid_data("mapped array length mismatch"))?;
        try_cast_slice_mut::<u8, T>(bytes)
            .map_err(|error| CoreError::invalid_data(error.to_string()))?;
        Ok(Self {
            inner: StorageInner::Mapped {
                mapping,
                _file: file,
                sample_count,
            },
        })
    }

    pub fn as_slice(&self) -> &[T] {
        match &self.inner {
            StorageInner::Owned(values) => values,
            StorageInner::Mapped {
                mapping,
                sample_count,
                ..
            } => {
                let bytes = &mapping.as_ref()[..*sample_count * std::mem::size_of::<T>()];
                try_cast_slice::<u8, T>(bytes).expect("mapping alignment checked at allocation")
            }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.inner {
            StorageInner::Owned(values) => values,
            StorageInner::Mapped {
                mapping,
                sample_count,
                ..
            } => {
                let bytes = &mut mapping.as_mut()[..*sample_count * std::mem::size_of::<T>()];
                try_cast_slice_mut::<u8, T>(bytes).expect("mapping alignment checked at allocation")
            }
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            StorageInner::Owned(values) => values.len(),
            StorageInner::Mapped { sample_count, .. } => *sample_count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self.inner, StorageInner::Mapped { .. })
    }
}

pub struct Tensor3<T> {
    shape: [usize; 3],
    data: Storage<T>,
}

impl<T: Pod + Zeroable + ConvertSample> Tensor3<T> {
    pub fn zeros(frames: usize, height: usize, width: usize) -> CoreResult<Self> {
        let sample_count = frames
            .checked_mul(height)
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| CoreError::invalid_data("tensor dimensions overflow usize"))?;
        Ok(Self {
            shape: [frames, height, width],
            data: Storage::zeroed(sample_count)?,
        })
    }

    pub const fn shape(&self) -> [usize; 3] {
        self.shape
    }

    pub const fn frames(&self) -> usize {
        self.shape[0]
    }

    pub const fn height(&self) -> usize {
        self.shape[1]
    }

    pub const fn width(&self) -> usize {
        self.shape[2]
    }

    pub fn frame(&self, index: usize) -> CoreResult<ArrayView2<'_, T>> {
        if index >= self.frames() {
            return Err(CoreError::invalid_data(format!(
                "frame index {index} is outside tensor frame count {}",
                self.frames()
            )));
        }
        let start = index * self.height() * self.width();
        let end = start + self.height() * self.width();
        ArrayView2::from_shape(
            (self.height(), self.width()),
            &self.data.as_slice()[start..end],
        )
        .map_err(shape_error)
    }

    pub fn frame_mut(&mut self, index: usize) -> CoreResult<ndarray::ArrayViewMut2<'_, T>> {
        if index >= self.frames() {
            return Err(CoreError::invalid_data(format!(
                "frame index {index} is outside tensor frame count {}",
                self.frames()
            )));
        }
        let height = self.height();
        let width = self.width();
        let start = index * height * width;
        let end = start + height * width;
        ndarray::ArrayViewMut2::from_shape(
            (height, width),
            &mut self.data.as_mut_slice()[start..end],
        )
        .map_err(shape_error)
    }

    pub fn set_plane_f64(&mut self, index: usize, values: &[f64]) -> CoreResult<()> {
        let expected = self.height() * self.width();
        if values.len() != expected {
            return Err(CoreError::invalid_data(format!(
                "plane has {} samples, expected {expected}",
                values.len()
            )));
        }
        let mut target = self.frame_mut(index)?;
        for (target, value) in target.iter_mut().zip(values) {
            *target = T::from_f64(*value);
        }
        Ok(())
    }
}

pub struct Tensor4<T> {
    shape: [usize; 4],
    data: Storage<T>,
}

impl<T: Pod + Zeroable + ConvertSample> Tensor4<T> {
    pub fn zeros(frames: usize, channels: usize, height: usize, width: usize) -> CoreResult<Self> {
        let sample_count = frames
            .checked_mul(channels)
            .and_then(|value| value.checked_mul(height))
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| CoreError::invalid_data("tensor dimensions overflow usize"))?;
        Ok(Self {
            shape: [frames, channels, height, width],
            data: Storage::zeroed(sample_count)?,
        })
    }

    pub const fn shape(&self) -> [usize; 4] {
        self.shape
    }

    pub fn set_channel_f64(
        &mut self,
        frame: usize,
        channel: usize,
        values: &[f64],
    ) -> CoreResult<()> {
        let [frames, channels, height, width] = self.shape;
        if frame >= frames || channel >= channels {
            return Err(CoreError::invalid_data("tensor index is outside shape"));
        }
        let expected = height * width;
        if values.len() != expected {
            return Err(CoreError::invalid_data(format!(
                "channel has {} samples, expected {expected}",
                values.len()
            )));
        }
        let plane_bytes = expected;
        let start = ((frame * channels + channel) * height) * width;
        let target = &mut self.data.as_mut_slice()[start..start + plane_bytes];
        for (target, value) in target.iter_mut().zip(values) {
            *target = T::from_f64(*value);
        }
        Ok(())
    }

    pub fn channel_view(&self, frame: usize, channel: usize) -> CoreResult<ArrayView2<'_, T>> {
        let [frames, channels, height, width] = self.shape;
        if frame >= frames || channel >= channels {
            return Err(CoreError::invalid_data("tensor index is outside shape"));
        }
        let start = ((frame * channels + channel) * height) * width;
        let end = start + height * width;
        ArrayView2::from_shape((height, width), &self.data.as_slice()[start..end])
            .map_err(shape_error)
    }
}

#[doc(hidden)]
pub trait ConvertSample {
    fn from_f64(value: f64) -> Self;
}

impl ConvertSample for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl ConvertSample for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}

impl ConvertSample for u8 {
    fn from_f64(value: f64) -> Self {
        value.clamp(0.0, 255.0) as u8
    }
}

impl ConvertSample for u16 {
    fn from_f64(value: f64) -> Self {
        value.clamp(0.0, 65535.0) as u16
    }
}

fn shape_error(error: ShapeError) -> CoreError {
    CoreError::invalid_data(error.to_string())
}

pub enum MonoStack {
    F32(Tensor3<f32>),
}

pub struct ExtractedDataset {
    pub source_path: PathBuf,
    pub mode: TargetMode,
    pub is_color: bool,
    pub bayer_pattern: BayerPattern,
    pub crop_size: usize,
    pub raw_max: f64,
    pub frame_names: Vec<String>,
    pub crops: MonoStack,
    pub rgb_crops: Option<Tensor4<f32>>,
    pub origins: Vec<[i32; 2]>,
    pub centroids: Vec<[f64; 2]>,
    pub timestamps_sec: Vec<f64>,
    pub fluxes: Vec<f64>,
    pub peaks: Vec<f64>,
    pub sharp_raw: Vec<f64>,
    pub sharp_norm: Vec<f64>,
    pub lap_norm: Vec<f64>,
    pub included: Vec<bool>,
    pub exclude_reasons: Vec<String>,
    pub bg_vals: Vec<Vec<f64>>,
    pub static_masks: Option<Tensor3<u8>>,
    pub static_centers: Vec<[f64; 2]>,
    pub sensor_width: usize,
    pub sensor_height: usize,
    pub crop_h: usize,
    pub crop_w: usize,
    pub rgb_bg_vals: Option<Vec<[f64; 3]>>,
}

impl ExtractedDataset {
    pub fn len(&self) -> usize {
        self.origins.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn frame_plane_f64(&self, index: usize) -> CoreResult<Array2<f64>> {
        match &self.crops {
            MonoStack::F32(tensor) => {
                let frame = tensor.frame(index)?;
                Ok(frame.mapv(f64::from))
            }
        }
    }

    pub fn rgb_channel_f64(&self, index: usize, channel: usize) -> CoreResult<Array2<f64>> {
        let tensor = self.rgb_crops.as_ref().ok_or_else(|| {
            CoreError::invalid_data("RGB channel requested from a non-RGB dataset")
        })?;
        let channel = tensor.channel_view(index, channel)?;
        Ok(channel.mapv(f64::from))
    }
}
