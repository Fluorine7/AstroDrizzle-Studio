# UI and Video Research

## eframe and egui

`eframe` is the native application wrapper for `egui`. The current documentation
requires Rust 1.95 or newer and identifies `cc.egui_ctx` as the location for font
configuration. `egui` is immediate mode, so UI control state belongs to the
application model. Native image interaction is represented with allocated
rectangles and painter or texture operations.

Sources:

- <https://docs.rs/eframe/latest/eframe/>
- <https://docs.rs/egui/latest/egui/>
- <https://github.com/emilk/eframe_template/>

## Chinese Text and Fonts

The default `egui` font set does not include Chinese glyphs. The application must
load a system Chinese font, with a bundled fallback if a suitable system font is
not present. The Python UI currently uses Microsoft YaHei UI on Windows.

Source: <https://docs.rs/egui/latest/egui/#installing-additional-fonts>

## AVI and FFmpeg

The Python application uses PyAV, which exposes FFmpeg decoding. Rust options
include `video-rs` and `rsmpeg`; both use FFmpeg and therefore require compatible
native libraries at build time and runtime. The exact binding choice will be
validated with the repository AVI fixtures before the AVI unit is accepted.

Sources:

- <https://docs.rs/video-rs/latest/video_rs/>
- <https://docs.rs/rsmpeg/latest/rsmpeg/>
- <https://ffmpeg.org/documentation.html>

## Visual Baseline

The native PyQt6 screenshot at 1440x900 is stored in
`rust/baselines/atr585c-planet-2026-09-23/ui-baseline.png`. The Rust UI keeps the
same sidebar width proportion, dark panel hierarchy, gold section titles, blue
sliders, and top-to-bottom processing order.
