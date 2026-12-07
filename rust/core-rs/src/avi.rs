//! AVI decoding through FFmpeg executables. Supply both ffmpeg and ffprobe on
//! PATH, or use [AviReader::open_with_tools] with a packaged pair.

use std::io::{BufRead, BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Output, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use serde::Deserialize;

use crate::{BayerPattern, CoreError, CoreResult, FrameRead, RawImage};

#[derive(Debug, Clone, PartialEq)]
pub struct AviInfo {
    pub path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub pixel_depth: u8,
    pub pixel_format: String,
    pub detected_bayer: Option<BayerPattern>,
    pub is_rgb: bool,
    pub frame_count: usize,
    pub fps: f64,
    pub raw_max: u32,
}

#[derive(Debug)]
pub struct AviReader {
    info: AviInfo,
    input: Input,
    storage: Storage,
    start_time: f64,
    frame_bytes: usize,
    cache: Mutex<Cache>,
    timestamps: Mutex<Option<Arc<[f64]>>>,
}

#[derive(Debug, Default)]
struct Cache {
    decoder: Option<Decoder>,
    last: Option<(usize, FrameRead)>,
}

#[derive(Debug)]
struct Input {
    path: PathBuf,
    ffmpeg: PathBuf,
    force_rawvideo: bool,
}

#[derive(Debug, Clone, Copy)]
enum Storage {
    Mono { bits: u8, big_endian: bool },
    Indexed,
    Rgb { bits: u8 },
}

impl Storage {
    fn for_format(format: &str, components: &[PixelComponent]) -> CoreResult<Self> {
        if format == "pal8" {
            return Ok(Self::Indexed);
        }
        if let Some(bits) = gray_bits(format).or_else(|| bayer_format(format).map(|(_, bits)| bits))
        {
            return Ok(Self::Mono {
                bits,
                big_endian: format.ends_with("be"),
            });
        }
        let bits = components
            .iter()
            .map(|component| component.bit_depth)
            .max()
            .ok_or_else(|| CoreError::unsupported(format!("unknown AVI pixel format {format}")))?;
        Ok(Self::Rgb {
            bits: if bits > 8 { 16 } else { 8 },
        })
    }

    fn bits(self) -> u8 {
        match self {
            Self::Mono { bits, .. } | Self::Rgb { bits } => bits,
            Self::Indexed => 8,
        }
    }

    fn output_format(self, source: &str) -> String {
        match self {
            Self::Mono { .. } | Self::Indexed => format!("+{source}"),
            Self::Rgb { bits: 8 } => "rgb24".into(),
            Self::Rgb { .. } => "rgb48le".into(),
        }
    }

    fn bytes(self, width: usize, height: usize) -> CoreResult<usize> {
        let channels = if matches!(self, Self::Rgb { .. }) {
            3
        } else {
            1
        };
        let bytes_per_sample = if self.bits() > 8 { 2 } else { 1 };
        let palette_bytes = if matches!(self, Self::Indexed) {
            1024
        } else {
            0
        };
        width
            .checked_mul(height)
            .filter(|&pixels| pixels != 0)
            .and_then(|pixels| pixels.checked_mul(channels * bytes_per_sample))
            .and_then(|bytes| bytes.checked_add(palette_bytes))
            .ok_or_else(|| CoreError::invalid_data("invalid AVI frame size"))
    }

    fn image(self, mut bytes: Vec<u8>, info: &AviInfo) -> CoreResult<RawImage> {
        let (width, height) = (info.width, info.height);
        match self {
            Self::Mono { bits: 8, .. } => RawImage::mono8(width, height, bytes),
            Self::Mono { big_endian, .. } => {
                RawImage::mono16(width, height, words(&bytes, big_endian))
            }
            Self::Rgb { bits: 8 } => RawImage::rgb8(width, height, bytes),
            Self::Rgb { .. } => RawImage::rgb16(width, height, words(&bytes, false)),
            Self::Indexed => {
                let palette = bytes.split_off(width * height);
                if info.is_rgb {
                    let mut rgb = Vec::with_capacity(bytes.len() * 3);
                    for index in bytes {
                        let offset = usize::from(index) * 4;
                        let entry = &palette[offset..offset + 4];
                        rgb.extend([entry[2], entry[1], entry[0]]);
                    }
                    RawImage::rgb8(width, height, rgb)
                } else if gray_palette(&palette) {
                    // Camera AVI files can store sensor values in the palette indices.
                    RawImage::mono8(width, height, bytes)
                } else {
                    Err(CoreError::invalid_data(
                        "AVI changed from a grayscale to a color palette",
                    ))
                }
            }
        }
    }
}

impl AviReader {
    pub fn open(path: impl AsRef<Path>) -> CoreResult<Self> {
        Self::open_with_tools(path, "ffmpeg", "ffprobe")
    }

    /// Open an AVI using a specific pair of FFmpeg executables.
    pub fn open_with_tools(
        path: impl AsRef<Path>,
        ffmpeg: impl AsRef<Path>,
        ffprobe: impl AsRef<Path>,
    ) -> CoreResult<Self> {
        let path = path.as_ref();
        let input = Input {
            path: std::path::absolute(path)?,
            ffmpeg: ffmpeg.as_ref().into(),
            force_rawvideo: false,
        };
        if !input.path.metadata()?.is_file() {
            return Err(CoreError::invalid_data("AVI input must be a local file"));
        }
        let probe = probe_video(ffprobe.as_ref(), &input.path)?;
        let Stream {
            width,
            height,
            pix_fmt,
            codec_tag,
            codec_name,
            nb_frames,
            avg_frame_rate,
            r_frame_rate,
        } = probe;
        let explicit_bayer = match codec_name.as_deref() {
            None | Some("unknown" | "rawvideo") => codec_tag.as_deref().and_then(bayer_fourcc),
            _ => None,
        };
        let force_rawvideo = explicit_bayer.is_some() && codec_name.is_none_or(|n| n == "unknown");
        let pixel_format = explicit_bayer
            .map(str::to_owned)
            .or(pix_fmt.filter(|format| format != "unknown"))
            .ok_or_else(|| {
                CoreError::unsupported("FFprobe could not identify the AVI codec or pixel format")
            })?;
        let input = Input {
            force_rawvideo,
            ..input
        };
        let fps = [avg_frame_rate, r_frame_rate]
            .iter()
            .filter_map(|rate| ratio(rate.as_deref()?))
            .find(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(30.0);
        let components = if bayer_format(&pixel_format).is_some()
            || gray_bits(&pixel_format).is_some()
            || pixel_format == "pal8"
        {
            Vec::new()
        } else {
            pixel_components(ffprobe.as_ref(), &pixel_format)?
        };
        let storage = Storage::for_format(&pixel_format, &components)?;
        let frame_bytes = storage.bytes(width, height)?;
        let mut info = AviInfo {
            path: path.into(),
            width,
            height,
            pixel_depth: storage.bits(),
            detected_bayer: bayer_format(&pixel_format).map(|(pattern, _)| pattern),
            pixel_format,
            is_rgb: matches!(storage, Storage::Rgb { .. }),
            frame_count: nb_frames.and_then(|count| count.parse().ok()).unwrap_or(0),
            fps,
            raw_max: (1_u32 << storage.bits()) - 1,
        };

        let mut decoder = Decoder::start(&input, Some(&storage.output_format(&info.pixel_format)))?;
        let first = decoder
            .next_meta()?
            .ok_or_else(|| CoreError::invalid_data("AVI has no decodable video frames"))?;
        validate_format(&first, &info)?;
        let bytes = decoder.read_pixels(frame_bytes)?;
        if matches!(storage, Storage::Indexed) {
            info.is_rgb = !gray_palette(&bytes[width * height..]);
            if info.is_rgb && width * height > usize::MAX / 3 {
                return Err(CoreError::invalid_data("invalid AVI RGB frame size"));
            }
        }
        let start_time = first.time.unwrap_or(0.0);
        let first = FrameRead {
            image: storage.image(bytes, &info)?,
            timestamp_sec: Some(0.0),
        };
        let timestamps = if info.frame_count == 0 {
            let times = scan_timestamps(&input, fps, start_time, None)?;
            info.frame_count = times.len();
            Some(times)
        } else {
            None
        };
        Ok(Self {
            info,
            input,
            storage,
            start_time,
            frame_bytes,
            cache: Mutex::new(Cache {
                decoder: Some(decoder),
                last: Some((0, first)),
            }),
            timestamps: Mutex::new(timestamps),
        })
    }

    pub fn info(&self) -> &AviInfo {
        &self.info
    }

    pub fn len(&self) -> usize {
        self.info.frame_count
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read in presentation order. Backward reads restart decoding from frame 0.
    pub fn read_frame(
        &self,
        index: usize,
        top_down_rows: Option<Range<usize>>,
    ) -> CoreResult<FrameRead> {
        if index >= self.len() {
            return Err(CoreError::invalid_data(format!(
                "AVI frame index {index} is outside 0..{}",
                self.len()
            )));
        }
        if let Some(rows) = &top_down_rows
            && (rows.start > rows.end || rows.end > self.info.height)
        {
            return Err(CoreError::invalid_data(format!(
                "AVI row band {rows:?} is outside image height {}",
                self.info.height
            )));
        }
        let mut cache = self.cache.lock().map_err(|_| poisoned_lock())?;
        if let Some((last, frame)) = &cache.last
            && *last == index
        {
            return frame_band(frame, top_down_rows);
        }

        // Hold the working decoder locally. On failure it is dropped and the
        // cache is empty, so the next request can restart safely.
        let (mut decoder, start) = match (cache.decoder.take(), cache.last.take()) {
            (Some(decoder), Some((last, _))) if last < index => (decoder, last + 1),
            _ => (
                Decoder::start(
                    &self.input,
                    Some(&self.storage.output_format(&self.info.pixel_format)),
                )?,
                0,
            ),
        };
        for position in start..index {
            self.read_meta(&mut decoder, position)?;
            decoder.discard_pixels(self.frame_bytes)?;
        }
        let meta = self.read_meta(&mut decoder, index)?;
        let image = self
            .storage
            .image(decoder.read_pixels(self.frame_bytes)?, &self.info)?;
        let timestamp_sec = Some(frame_time(meta.time, index, self.info.fps, self.start_time));
        let frame = FrameRead {
            image,
            timestamp_sec,
        };
        let result = frame_band(&frame, top_down_rows);
        cache.last = Some((index, frame));
        if index + 1 < self.len() {
            cache.decoder = Some(decoder);
        }
        result
    }

    /// Return cached timestamps or scan the video without transporting decoded pixels.
    pub fn timestamps(&self) -> CoreResult<Arc<[f64]>> {
        let mut timestamps = self.timestamps.lock().map_err(|_| poisoned_lock())?;
        if let Some(times) = &*timestamps {
            return Ok(Arc::clone(times));
        }
        let times = scan_timestamps(
            &self.input,
            self.info.fps,
            self.start_time,
            Some(self.len()),
        )?;
        *timestamps = Some(Arc::clone(&times));
        Ok(times)
    }

    /// Release the active decoder and cached frame. A later read reopens it.
    pub fn close(&self) -> CoreResult<()> {
        *self.cache.lock().map_err(|_| poisoned_lock())? = Cache::default();
        Ok(())
    }

    fn read_meta(&self, decoder: &mut Decoder, index: usize) -> CoreResult<FrameMeta> {
        let meta = decoder
            .next_meta()?
            .ok_or_else(|| CoreError::invalid_data(format!("AVI ended before frame {index}")))?;
        validate_format(&meta, &self.info)?;
        Ok(meta)
    }
}

fn frame_band(frame: &FrameRead, rows: Option<Range<usize>>) -> CoreResult<FrameRead> {
    let image = match rows {
        Some(rows) => frame.image.row_band(rows)?,
        None => frame.image.clone(),
    };
    Ok(FrameRead {
        image,
        timestamp_sec: frame.timestamp_sec,
    })
}

fn validate_format(meta: &FrameMeta, info: &AviInfo) -> CoreResult<()> {
    if (meta.width, meta.height, meta.format.as_str())
        != (info.width, info.height, info.pixel_format.as_str())
    {
        return Err(CoreError::invalid_data(format!(
            "AVI frame format differs from {}x{} {}: {}x{} {}",
            info.width, info.height, info.pixel_format, meta.width, meta.height, meta.format
        )));
    }
    Ok(())
}

fn poisoned_lock() -> CoreError {
    CoreError::invalid_data("AVI reader lock is poisoned")
}

fn words(bytes: &[u8], big_endian: bool) -> Vec<u16> {
    let convert = if big_endian {
        u16::from_be_bytes
    } else {
        u16::from_le_bytes
    };
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(convert)
        .collect()
}

fn gray_palette(palette: &[u8]) -> bool {
    palette
        .as_chunks::<4>()
        .0
        .iter()
        .all(|entry| entry[0] == entry[1] && entry[1] == entry[2])
}

fn gray_bits(format: &str) -> Option<u8> {
    match format.strip_prefix("gray")? {
        "" | "8" => Some(8),
        suffix => {
            let bits = suffix
                .strip_suffix("le")
                .or_else(|| suffix.strip_suffix("be"))?;
            match bits {
                "9" | "10" | "12" | "14" | "16" => bits.parse().ok(),
                _ => None,
            }
        }
    }
}

fn bayer_format(format: &str) -> Option<(BayerPattern, u8)> {
    let suffix = format.strip_prefix("bayer_")?;
    let pattern = suffix.get(..4)?.parse().ok()?;
    let bits = match &suffix[4..] {
        "8" => 8,
        "16le" | "16be" => 16,
        _ => return None,
    };
    Some((pattern, bits))
}

fn bayer_fourcc(tag: &str) -> Option<&'static str> {
    let code = u32::from_str_radix(tag.strip_prefix("0x")?, 16)
        .ok()?
        .to_le_bytes();
    // FFmpeg rawvideo Bayer tags. AVI demuxing can leave their codec ID unset.
    match code {
        [0xba, b'R', b'G', 8] => Some("bayer_rggb8"),
        [0xba, b'G', b'R', 8] => Some("bayer_grbg8"),
        [0xba, b'G', b'B', 8] => Some("bayer_gbrg8"),
        [0xba, b'B', b'G', 8] => Some("bayer_bggr8"),
        [0xba, b'R', b'G', 16] => Some("bayer_rggb16le"),
        [0xba, b'G', b'R', 16] => Some("bayer_grbg16le"),
        [0xba, b'G', b'B', 16] => Some("bayer_gbrg16le"),
        [0xba, b'B', b'G', 16] => Some("bayer_bggr16le"),
        [16, b'G', b'R', 0xba] | [b'B', b'G', b'G', b'R'] => Some("bayer_rggb16be"),
        [16, b'R', b'G', 0xba] => Some("bayer_grbg16be"),
        [16, b'B', b'G', 0xba] => Some("bayer_gbrg16be"),
        [16, b'G', b'B', 0xba] => Some("bayer_bggr16be"),
        _ => None,
    }
}

#[derive(Deserialize)]
struct Probe {
    format: Container,
    #[serde(default)]
    streams: Vec<Stream>,
}

#[derive(Deserialize)]
struct Container {
    format_name: String,
}

#[derive(Deserialize)]
struct Stream {
    width: usize,
    height: usize,
    pix_fmt: Option<String>,
    codec_tag: Option<String>,
    codec_name: Option<String>,
    nb_frames: Option<String>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

fn probe_video(ffprobe: &Path, path: &Path) -> CoreResult<Stream> {
    let output = run_probe(command(ffprobe).args([
        "-v", "error", "-select_streams", "v:0", "-show_entries",
        "format=format_name:stream=width,height,pix_fmt,codec_tag,codec_name,nb_frames,avg_frame_rate,r_frame_rate",
        "-of", "json", "-i",
    ]).arg(path))?;
    let probe: Probe = parse_probe(&output.stdout)?;
    if probe.format.format_name != "avi" {
        return Err(CoreError::invalid_data("input is not an AVI container"));
    }
    probe
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| CoreError::invalid_data("AVI has no video stream"))
}

#[derive(Deserialize)]
struct PixelFormats {
    pixel_formats: Vec<PixelFormat>,
}

#[derive(Deserialize)]
struct PixelFormat {
    name: String,
    #[serde(default)]
    components: Vec<PixelComponent>,
}

#[derive(Deserialize)]
struct PixelComponent {
    bit_depth: u8,
}

fn pixel_components(ffprobe: &Path, name: &str) -> CoreResult<Vec<PixelComponent>> {
    let output =
        run_probe(command(ffprobe).args(["-v", "error", "-show_pixel_formats", "-of", "json"]))?;
    let probe: PixelFormats = parse_probe(&output.stdout)?;
    probe
        .pixel_formats
        .into_iter()
        .find(|format| format.name == name)
        .map(|format| format.components)
        .ok_or_else(|| CoreError::unsupported(format!("unknown FFmpeg pixel format {name}")))
}

fn parse_probe<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> CoreResult<T> {
    serde_json::from_slice(bytes)
        .map_err(|error| CoreError::invalid_data(format!("invalid FFprobe output: {error}")))
}

fn run_probe(command: &mut Command) -> CoreResult<Output> {
    let output = command
        .output()
        .map_err(|error| launch_error(command, error))?;
    if !output.status.success() {
        return Err(CoreError::invalid_data(format!(
            "FFprobe failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(output)
}

fn command(executable: &Path) -> Command {
    let mut command = Command::new(executable);
    command.env("AV_LOG_FORCE_NOCOLOR", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

fn launch_error(command: &Command, error: std::io::Error) -> CoreError {
    CoreError::unsupported(format!(
        "cannot start {}: {error}. Supply compatible ffmpeg and ffprobe executables",
        command.get_program().to_string_lossy()
    ))
}

fn ratio(text: &str) -> Option<f64> {
    let (numerator, denominator) = text.split_once('/')?;
    Some(numerator.parse::<f64>().ok()? / denominator.parse::<f64>().ok()?)
}

fn frame_time(time: Option<f64>, index: usize, fps: f64, start_time: f64) -> f64 {
    time.map_or_else(|| index as f64 / fps, |time| time - start_time)
}

fn scan_timestamps(
    input: &Input,
    fps: f64,
    start_time: f64,
    count: Option<usize>,
) -> CoreResult<Arc<[f64]>> {
    let mut decoder = Decoder::start(input, None)?;
    let mut times = Vec::new();
    while count.is_none_or(|count| times.len() < count) {
        let Some(meta) = decoder.next_meta()? else {
            break;
        };
        let index = times.len();
        times.push(if index == 0 {
            0.0
        } else {
            frame_time(meta.time, index, fps, start_time)
        });
    }
    if times.is_empty() || count.is_some_and(|expected| times.len() != expected) {
        return Err(CoreError::invalid_data(
            "AVI ended while reading timestamps",
        ));
    }
    Ok(times.into())
}

#[derive(Debug)]
struct FrameMeta {
    width: usize,
    height: usize,
    format: String,
    time: Option<f64>,
}

#[derive(Debug)]
struct Decoder {
    child: Child,
    stdout: Option<BufReader<ChildStdout>>,
    metadata: mpsc::Receiver<CoreResult<FrameMeta>>,
    log_reader: Option<JoinHandle<String>>,
}

impl Decoder {
    fn start(input: &Input, output_format: Option<&str>) -> CoreResult<Self> {
        let mut command = command(&input.ffmpeg);
        command.args([
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-xerror",
            "-copyts",
            "-noautorotate",
        ]);
        if input.force_rawvideo {
            command.args(["-c:v", "rawvideo"]);
        }
        command.arg("-i").arg(&input.path).args([
            "-map",
            "0:v:0",
            "-vf",
            "showinfo=checksum=0",
            "-fps_mode",
            "passthrough",
        ]);
        if let Some(format) = output_format {
            command
                .args([
                    "-c:v",
                    "rawvideo",
                    "-threads:v",
                    "1",
                    "-pix_fmt",
                    format,
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ])
                .stdout(Stdio::piped());
        } else {
            command.args(["-f", "null", "-"]).stdout(Stdio::null());
        }
        let mut child = command
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| launch_error(&command, error))?;
        let stdout = child.stdout.take().map(BufReader::new);
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| CoreError::invalid_data("missing FFmpeg stderr pipe"))?;
        let (sender, metadata) = mpsc::channel();
        // stderr must drain while stdout is read, since FFmpeg logs metadata
        // before writing the corresponding frame bytes.
        let log_reader = thread::spawn(move || read_metadata(stderr, sender));
        Ok(Self {
            child,
            stdout,
            metadata,
            log_reader: Some(log_reader),
        })
    }

    fn next_meta(&mut self) -> CoreResult<Option<FrameMeta>> {
        match self.metadata.recv() {
            Ok(meta) => meta.map(Some),
            Err(_) => {
                let status = self.child.wait()?;
                let log = self.take_log();
                if status.success() {
                    Ok(None)
                } else {
                    Err(CoreError::invalid_data(format!(
                        "FFmpeg decoding failed ({status}): {log}"
                    )))
                }
            }
        }
    }

    fn read_pixels(&mut self, count: usize) -> CoreResult<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(count)
            .map_err(|_| CoreError::invalid_data("cannot allocate AVI frame buffer"))?;
        bytes.resize(count, 0);
        let result = self.pixel_pipe()?.read_exact(&mut bytes);
        self.check_read(result)?;
        Ok(bytes)
    }

    fn discard_pixels(&mut self, count: usize) -> CoreResult<()> {
        let mut source = self.pixel_pipe()?.take(count as u64);
        let result = std::io::copy(&mut source, &mut std::io::sink()).and_then(|read| {
            if read == count as u64 {
                Ok(())
            } else {
                Err(std::io::ErrorKind::UnexpectedEof.into())
            }
        });
        self.check_read(result)
    }

    fn pixel_pipe(&mut self) -> CoreResult<&mut BufReader<ChildStdout>> {
        self.stdout
            .as_mut()
            .ok_or_else(|| CoreError::invalid_data("missing FFmpeg pixel pipe"))
    }

    fn check_read(&mut self, result: std::io::Result<()>) -> CoreResult<()> {
        match result {
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                let status = self.child.wait()?;
                let log = self.take_log();
                Err(CoreError::invalid_data(format!(
                    "incomplete FFmpeg video frame ({status}): {log}"
                )))
            }
            other => Ok(other?),
        }
    }

    fn take_log(&mut self) -> String {
        self.log_reader
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default()
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.take_log();
    }
}

fn read_metadata(stderr: impl Read, sender: mpsc::Sender<CoreResult<FrameMeta>>) -> String {
    use std::collections::VecDeque;

    let mut log = VecDeque::with_capacity(12);
    let mut time_base = None;
    for bytes in BufReader::new(stderr).split(b'\n') {
        let Ok(bytes) = bytes else { break };
        let line = String::from_utf8_lossy(&bytes);
        if line.starts_with("[Parsed_showinfo_")
            && let Some((_, message)) = line.split_once("] ")
        {
            let message = message.trim_start();
            if let Some(config) = message.strip_prefix("config in time_base: ") {
                time_base = config.split(',').next().and_then(ratio);
            } else if message.starts_with("n:")
                && sender.send(parse_frame(message, time_base)).is_err()
            {
                break;
            }
            continue;
        }
        if log.len() == 12 {
            log.pop_front();
        }
        log.push_back(line.trim().to_owned());
    }
    log.into_iter().collect::<Vec<_>>().join("\n")
}

fn parse_frame(message: &str, time_base: Option<f64>) -> CoreResult<FrameMeta> {
    fn field<'a>(message: &'a str, key: &str) -> Option<&'a str> {
        message.split_once(key)?.1.split_whitespace().next()
    }
    let malformed = || CoreError::invalid_data(format!("invalid FFmpeg frame metadata: {message}"));
    let (width, height) = field(message, " s:")
        .and_then(|size| size.split_once('x'))
        .ok_or_else(malformed)?;
    let time = field(message, " pts:")
        .and_then(|pts| pts.parse::<i64>().ok())
        .zip(time_base)
        .map(|(pts, base)| pts as f64 * base)
        .filter(|time| time.is_finite());
    Ok(FrameMeta {
        width: width.parse().map_err(|_| malformed())?,
        height: height.parse().map_err(|_| malformed())?,
        format: field(message, " fmt:").ok_or_else(malformed)?.into(),
        time,
    })
}

#[cfg(test)]
#[path = "avi_tests.rs"]
mod tests;
