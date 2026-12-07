use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Processing workflow selected for a frame sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TargetMode {
    Planet,
    Lunar,
    Transit,
}

impl TargetMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Planet => "planet",
            Self::Lunar => "lunar",
            Self::Transit => "transit",
        }
    }
}

impl fmt::Display for TargetMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for TargetMode {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "planet" => Ok(Self::Planet),
            "lunar" => Ok(Self::Lunar),
            "transit" => Ok(Self::Transit),
            _ => Err(CoreError::unsupported(format!(
                "unsupported target mode: {value}"
            ))),
        }
    }
}

/// Top-left 2x2 color-filter-array arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BayerPattern {
    #[serde(rename = "RGGB")]
    Rggb,
    #[serde(rename = "GRBG")]
    Grbg,
    #[serde(rename = "GBRG")]
    Gbrg,
    #[serde(rename = "BGGR")]
    Bggr,
}

impl BayerPattern {
    pub const ALL: [Self; 4] = [Self::Rggb, Self::Grbg, Self::Gbrg, Self::Bggr];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rggb => "RGGB",
            Self::Grbg => "GRBG",
            Self::Gbrg => "GBRG",
            Self::Bggr => "BGGR",
        }
    }

    /// Return the channel at a top-down `(dy, dx)` position in the 2x2 cell.
    ///
    /// Channels use the original core convention: 0 = R, 1 = G, 2 = B.
    pub const fn channel_at(self, dy: usize, dx: usize) -> u8 {
        let row = dy & 1;
        let column = dx & 1;
        match self {
            Self::Rggb => [[0, 1], [1, 2]][row][column],
            Self::Grbg => [[1, 0], [2, 1]][row][column],
            Self::Gbrg => [[1, 2], [0, 1]][row][column],
            Self::Bggr => [[2, 1], [1, 0]][row][column],
        }
    }
}

impl fmt::Display for BayerPattern {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for BayerPattern {
    type Err = CoreError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_uppercase().as_str() {
            "RGGB" => Ok(Self::Rggb),
            "GRBG" => Ok(Self::Grbg),
            "GBRG" => Ok(Self::Gbrg),
            "BGGR" => Ok(Self::Bggr),
            _ => Err(CoreError::unsupported(format!(
                "unsupported Bayer pattern: {value}"
            ))),
        }
    }
}

/// Version metadata that remains stable across the Python and Rust applications.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version {
    pub core: &'static str,
}

pub const CURRENT: Version = Version {
    core: crate::VERSION,
};

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::{BayerPattern, TargetMode};

    #[test]
    fn bayer_patterns_round_trip() {
        for pattern in BayerPattern::ALL {
            assert_eq!(
                BayerPattern::from_str(pattern.as_str()).expect("valid pattern"),
                pattern
            );
        }
        assert_eq!(BayerPattern::Rggb.channel_at(0, 0), 0);
        assert_eq!(BayerPattern::Rggb.channel_at(0, 1), 1);
        assert_eq!(BayerPattern::Rggb.channel_at(1, 0), 1);
        assert_eq!(BayerPattern::Rggb.channel_at(1, 1), 2);
    }

    #[test]
    fn target_modes_round_trip() {
        for (text, mode) in [
            ("planet", TargetMode::Planet),
            ("lunar", TargetMode::Lunar),
            ("transit", TargetMode::Transit),
        ] {
            assert_eq!(TargetMode::from_str(text).expect("valid mode"), mode);
            assert_eq!(mode.as_str(), text);
        }
    }
}
