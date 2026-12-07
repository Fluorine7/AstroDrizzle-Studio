use serde::{Deserialize, Serialize};

use crate::BayerPattern;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BayerMasks {
    pub red: Vec<bool>,
    pub green: Vec<bool>,
    pub blue: Vec<bool>,
}

/// Full-file Bayer channel offsets in a top-down 2x2 CFA cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BayerChannelSlices {
    pub red: (usize, usize),
    pub green1: (usize, usize),
    pub green2: (usize, usize),
    pub blue: (usize, usize),
}

pub fn bayer_masks(height: usize, width: usize, pattern: BayerPattern) -> BayerMasks {
    let pixel_count = height.saturating_mul(width);
    let mut red = vec![false; pixel_count];
    let mut green = vec![false; pixel_count];
    let mut blue = vec![false; pixel_count];

    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            match pattern.channel_at(y, x) {
                0 => red[index] = true,
                1 => green[index] = true,
                2 => blue[index] = true,
                _ => unreachable!("Bayer channel is always in 0..=2"),
            }
        }
    }

    BayerMasks { red, green, blue }
}

pub fn bayer_channel_slices(pattern: BayerPattern) -> BayerChannelSlices {
    let mut red = (0, 0);
    let mut blue = (0, 0);
    let mut greens = Vec::with_capacity(2);
    for dy in 0..2 {
        for dx in 0..2 {
            match pattern.channel_at(dy, dx) {
                0 => red = (dy, dx),
                1 => greens.push((dy, dx)),
                2 => blue = (dy, dx),
                _ => unreachable!("Bayer channel is always in 0..=2"),
            }
        }
    }
    debug_assert_eq!(greens.len(), 2);
    BayerChannelSlices {
        red,
        green1: greens[0],
        green2: greens[1],
        blue,
    }
}

#[cfg(test)]
mod tests {
    use super::{bayer_channel_slices, bayer_masks};
    use crate::BayerPattern;

    #[test]
    fn masks_match_top_down_pattern() {
        let masks = bayer_masks(2, 2, BayerPattern::Grbg);
        assert_eq!(masks.red, vec![false, true, false, false]);
        assert_eq!(masks.green, vec![true, false, false, true]);
        assert_eq!(masks.blue, vec![false, false, true, false]);
    }

    #[test]
    fn channel_slices_match_all_patterns() {
        assert_eq!(
            bayer_channel_slices(BayerPattern::Rggb),
            super::BayerChannelSlices {
                red: (0, 0),
                green1: (0, 1),
                green2: (1, 0),
                blue: (1, 1),
            }
        );
        assert_eq!(bayer_channel_slices(BayerPattern::Bggr).red, (1, 1));
        assert_eq!(bayer_channel_slices(BayerPattern::Bggr).blue, (0, 0));
    }
}
