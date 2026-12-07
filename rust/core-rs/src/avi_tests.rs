use std::io::Write;
use std::path::Path;

use super::*;

const WIDTH: usize = 66;
const HEIGHT: usize = 48;
const COUNT: usize = 4;

fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].into_iter().all(|program| {
        command(Path::new(program))
            .arg("-version")
            .output()
            .is_ok_and(|output| output.status.success())
    })
}

fn require_ffmpeg() -> bool {
    if ffmpeg_available() {
        return true;
    }
    assert!(
        std::env::var_os("ASTRODRIZZLE_REQUIRE_FFMPEG_TESTS").is_none(),
        "put ffmpeg and ffprobe on PATH"
    );
    eprintln!("skipping AVI fixture test: ffmpeg or ffprobe unavailable");
    false
}

fn encode(path: &Path, width: usize, input_format: &str, output_args: &[&str], bytes: Vec<u8>) {
    let mut child = command(Path::new("ffmpeg"))
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            input_format,
            "-video_size",
            &format!("{width}x{HEIGHT}"),
            "-framerate",
            "24",
            "-i",
            "pipe:0",
        ])
        .args(output_args)
        .args(["-threads:v", "1", "-f", "avi"])
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start FFmpeg fixture encoder");
    let write = child.stdin.take().expect("encoder input").write_all(&bytes);
    let output = child.wait_with_output().expect("finish fixture encoder");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    write.expect("write fixture frames");
}

fn ramp8(width: usize) -> Vec<u8> {
    (0..COUNT)
        .flat_map(|frame| (0..width * HEIGHT).map(move |i| (i * 83 + frame * 137) as u8))
        .collect()
}

fn ramp16(width: usize, bits: u8) -> Vec<u16> {
    (0..COUNT)
        .flat_map(|frame| (0..width * HEIGHT).map(move |i| (i * 83 + frame * 137) as u16))
        .map(|value| ((1_u32 << bits) - 1) as u16 & value)
        .collect()
}

fn verify_reads(reader: &AviReader, expected: &[RawImage]) {
    let timestamps = reader.timestamps().expect("timestamps");
    assert_eq!(reader.len(), expected.len());
    assert!(!reader.is_empty());
    assert_eq!(reader.info().fps, 24.0);
    for (index, rows) in [
        (0, None),
        (3, None),
        (1, Some(1..7)),
        (1, Some(2..2)),
        (2, Some(7..HEIGHT)),
        (0, None),
    ] {
        let frame = reader.read_frame(index, rows.clone()).expect("AVI read");
        let expected = rows.map_or_else(
            || expected[index].clone(),
            |rows| expected[index].row_band(rows).expect("expected band"),
        );
        assert_eq!(frame.image, expected, "frame {index}");
        let time = index as f64 / 24.0;
        assert!((frame.timestamp_sec.expect("time") - time).abs() < 1e-14);
        assert!((timestamps[index] - time).abs() < 1e-14);
    }
    assert!(reader.read_frame(expected.len(), None).is_err());
    assert!(reader.read_frame(0, Some(0..HEIGHT + 1)).is_err());
    reader.close().expect("close");
    assert_eq!(
        reader.read_frame(0, None).expect("reopen").image,
        expected[0]
    );
}

#[test]
fn reads_gray_and_preserves_sample_depth() {
    if !require_ffmpeg() {
        return;
    }
    let temp = tempfile::tempdir().expect("fixture folder");
    let mono8 = ramp8(WIDTH);
    let path = temp.path().join("月亮-灰度.Avi");
    encode(
        &path,
        WIDTH,
        "gray",
        &["-c:v", "rawvideo", "-vtag", "Y800"],
        mono8.clone(),
    );
    let expected = mono8
        .as_chunks::<{ WIDTH * HEIGHT }>()
        .0
        .iter()
        .map(|pixels| RawImage::mono8(WIDTH, HEIGHT, pixels.to_vec()).unwrap())
        .collect::<Vec<_>>();
    let reader = AviReader::open(&path).expect("open gray8");
    assert_eq!(reader.info().pixel_depth, 8);
    assert_eq!(reader.info().raw_max, 255);
    assert!(!reader.info().is_rgb);
    verify_reads(&reader, &expected);

    for (bits, format) in [(10, "gray10le"), (16, "gray16le")] {
        let path = temp.path().join(format!("{format}.avi"));
        let gray = ramp16(WIDTH, bits);
        encode(
            &path,
            WIDTH,
            format,
            &["-c:v", "ffv1", "-pix_fmt", format],
            gray.iter().flat_map(|value| value.to_le_bytes()).collect(),
        );
        let expected = gray
            .as_chunks::<{ WIDTH * HEIGHT }>()
            .0
            .iter()
            .map(|pixels| RawImage::mono16(WIDTH, HEIGHT, pixels.to_vec()).unwrap())
            .collect::<Vec<_>>();
        let reader = AviReader::open(&path).expect("open wide gray");
        assert_eq!(reader.info().pixel_depth, bits);
        assert_eq!(reader.info().raw_max, (1_u32 << bits) - 1);
        assert!(!reader.info().is_rgb);
        verify_reads(&reader, &expected);
    }
}

#[test]
fn reads_rgb_in_channel_order_and_preserves_timestamp_gaps() {
    if !require_ffmpeg() {
        return;
    }
    let temp = tempfile::tempdir().expect("fixture folder");
    let path = temp.path().join("RGB24.avi");
    let rgb = ramp8(WIDTH)
        .into_iter()
        .flat_map(|value| [value, value.wrapping_mul(3), 255 - value])
        .collect::<Vec<_>>();
    encode(
        &path,
        WIDTH,
        "rgb24",
        &["-c:v", "ffv1", "-pix_fmt", "bgr0"],
        rgb.clone(),
    );
    let expected = rgb
        .as_chunks::<{ WIDTH * HEIGHT * 3 }>()
        .0
        .iter()
        .map(|pixels| RawImage::rgb8(WIDTH, HEIGHT, pixels.to_vec()).unwrap())
        .collect::<Vec<_>>();
    let reader = AviReader::open(&path).expect("open RGB");
    assert!(reader.info().is_rgb);
    assert_eq!(reader.info().pixel_depth, 8);
    verify_reads(&reader, &expected);

    let path = temp.path().join("gaps.avi");
    encode(
        &path,
        WIDTH,
        "rgb24",
        &[
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            "-vf",
            "setpts=2*PTS",
            "-fps_mode",
            "passthrough",
        ],
        rgb,
    );
    let reader = AviReader::open(&path).expect("open timestamps with gaps");
    assert_eq!(
        reader.read_frame(1, None).expect("second frame").image,
        expected[1]
    );
    assert_eq!(
        reader
            .read_frame(1, None)
            .expect("second frame")
            .timestamp_sec,
        Some(2.0 / 24.0)
    );
}

#[test]
fn reads_bayer_fourccs_without_demosaicing() {
    if !require_ffmpeg() {
        return;
    }
    let temp = tempfile::tempdir().expect("fixture folder");
    // Bayer FourCCs are not written by the AVI muxer. Use same-size rawvideo
    // packets and change the stream handler and BITMAPINFOHEADER tag.
    let width = 64;
    let gray = ramp8(width);
    let template = temp.path().join("raw8.avi");
    encode(
        &template,
        width,
        "gray",
        &["-c:v", "rawvideo", "-vtag", "Y800"],
        gray.clone(),
    );
    let expected = gray
        .chunks_exact(width * HEIGHT)
        .map(|pixels| RawImage::mono8(width, HEIGHT, pixels.to_vec()).unwrap())
        .collect::<Vec<_>>();
    for (tag, pattern) in [
        ([0xba, b'R', b'G', 8], BayerPattern::Rggb),
        ([0xba, b'G', b'R', 8], BayerPattern::Grbg),
        ([0xba, b'G', b'B', 8], BayerPattern::Gbrg),
        ([0xba, b'B', b'G', 8], BayerPattern::Bggr),
    ] {
        let path = temp.path().join(format!("{pattern}.avi"));
        patch_fourcc(&template, &path, tag);
        let reader = AviReader::open(&path).expect("open Bayer8");
        assert_eq!(reader.info().detected_bayer, Some(pattern));
        assert!(!reader.info().is_rgb);
        assert_eq!(reader.info().pixel_depth, 8);
        verify_reads(&reader, &expected);
    }
    let gray = ramp16(width, 16);
    for (big_endian, tag) in [
        (false, [0xba, b'B', b'G', 16]),
        (true, [16, b'G', b'B', 0xba]),
    ] {
        let format = if big_endian { "gray16be" } else { "gray16le" };
        let template = temp.path().join(format!("{format}.avi"));
        let convert = if big_endian {
            u16::to_be_bytes
        } else {
            u16::to_le_bytes
        };
        encode(
            &template,
            width,
            format,
            &["-c:v", "rawvideo"],
            gray.iter().copied().flat_map(convert).collect(),
        );
        let path = temp.path().join(format!("bayer-{format}.avi"));
        patch_fourcc(&template, &path, tag);
        let reader = AviReader::open(&path).expect("open Bayer16");
        assert_eq!(reader.info().detected_bayer, Some(BayerPattern::Bggr));
        assert_eq!(reader.info().pixel_depth, 16);
        let expected = gray
            .chunks_exact(width * HEIGHT)
            .map(|pixels| RawImage::mono16(width, HEIGHT, pixels.to_vec()).unwrap())
            .collect::<Vec<_>>();
        verify_reads(&reader, &expected);
    }
}

fn patch_fourcc(template: &Path, path: &Path, tag: [u8; 4]) {
    let mut bytes = std::fs::read(template).expect("read AVI template");
    for (chunk, offset) in [(b"strh", 12), (b"strf", 24)] {
        let start = bytes
            .windows(4)
            .position(|window| window == chunk)
            .expect("AVI stream chunk")
            + offset;
        bytes[start..start + 4].copy_from_slice(&tag);
    }
    std::fs::write(path, bytes).expect("write patched AVI fixture");
}

#[test]
fn reads_palette_indices_and_rgb_colors() {
    if !require_ffmpeg() {
        return;
    }
    // Uncompressed indexed AVI uses four-byte alignment for each scanline.
    let width = 64;
    let temp = tempfile::tempdir().expect("fixture folder");
    let ramp = ramp8(width);
    for color in [false, true] {
        let path = temp
            .path()
            .join(if color { "color.avi" } else { "indexed.avi" });
        let palette = (0..=255_u8)
            .flat_map(|index| {
                let value = 255 - index;
                [value, if color { index / 2 } else { value }, value, 255]
            })
            .collect::<Vec<_>>();
        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for indices in ramp.chunks_exact(width * HEIGHT) {
            bytes.extend_from_slice(indices);
            bytes.extend_from_slice(&palette);
            expected.push(if color {
                let rgb = indices
                    .iter()
                    .flat_map(|&index| [255 - index, index / 2, 255 - index])
                    .collect();
                RawImage::rgb8(width, HEIGHT, rgb).expect("expected colors")
            } else {
                RawImage::mono8(width, HEIGHT, indices.to_vec()).expect("expected palette indices")
            });
        }
        encode(
            &path,
            width,
            "pal8",
            &["-c:v", "rawvideo", "-pix_fmt", "pal8"],
            bytes,
        );
        let reader = AviReader::open(&path).expect("open indexed AVI");
        assert_eq!(reader.info().is_rgb, color);
        assert_eq!(reader.info().detected_bayer, None);
        verify_reads(&reader, &expected);
    }
}

#[test]
fn reports_missing_runtime_and_invalid_input() {
    let temp = tempfile::tempdir().expect("fixture folder");
    let path = temp.path().join("invalid.avi");
    std::fs::write(&path, b"invalid file").expect("write invalid AVI");
    let missing_probe = temp.path().join("missing-ffprobe");
    assert!(matches!(
        AviReader::open_with_tools(&path, "ffmpeg", missing_probe),
        Err(CoreError::Unsupported(_))
    ));
    if require_ffmpeg() {
        assert!(matches!(
            AviReader::open(&path),
            Err(CoreError::InvalidData(_))
        ));
        let avi = temp.path().join("valid.avi");
        encode(
            &avi,
            WIDTH,
            "gray",
            &["-c:v", "rawvideo", "-vtag", "Y800"],
            ramp8(WIDTH),
        );
        let missing_decoder = temp.path().join("missing-ffmpeg");
        assert!(matches!(
            AviReader::open_with_tools(&avi, missing_decoder, "ffprobe"),
            Err(CoreError::Unsupported(_))
        ));
    }
}

#[test]
fn falls_back_when_avi_header_omits_the_frame_count() {
    if !require_ffmpeg() {
        return;
    }
    let temp = tempfile::tempdir().expect("fixture folder");
    let path = temp.path().join("missing-frame-count.avi");
    encode(
        &path,
        WIDTH,
        "gray",
        &["-c:v", "rawvideo", "-vtag", "Y800"],
        ramp8(WIDTH),
    );
    let mut bytes = std::fs::read(&path).expect("read AVI");
    for (chunk, offset) in [(b"avih", 24), (b"strh", 40)] {
        let start = bytes
            .windows(4)
            .position(|window| window == chunk)
            .expect("AVI chunk")
            + offset;
        bytes[start..start + 4].fill(0);
    }
    std::fs::write(&path, bytes).expect("write AVI");
    assert!(
        probe_video(Path::new("ffprobe"), &path)
            .expect("probe fixture")
            .nb_frames
            .is_none_or(|count| count == "0")
    );
    let reader = AviReader::open(&path).expect("open without header count");
    assert_eq!(reader.len(), COUNT);
    assert_eq!(reader.timestamps().expect("timestamps").len(), COUNT);
    assert_eq!(
        reader
            .read_frame(3, None)
            .expect("read last frame")
            .timestamp_sec,
        Some(3.0 / 24.0)
    );
}
