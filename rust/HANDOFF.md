# Rust Migration Handoff

## Current State

Waves 0 through 6 are complete. The processing core is implemented in
`rust/core-rs` and passes the supplied ATR585C numerical baseline. Wave 7 is
open.

## Completed Core

- SER, FITS directory, and AVI sequence readers.
- Bayer, mono, and already-demosaiced RGB handling.
- Planet, transit, and lunar extraction and registration.
- Compact, transit-detail, and lunar multi-AP Drizzle paths.
- Keep percentage, kernel, quality-weight, and field-rotation recommendations.
- PSF and empirical FWHM measurement.
- FITS, 16-bit TIFF, and PNG export with display stretch.
- Windows x64 release path with packaged OpenBLAS and explicit FFmpeg runtime
  errors.

## Acceptance Record

The full 1000-frame run passes ADR-004:

- Selected indices: exact match, 100 of 1000.
- Maximum shift error: `2.397e-8` px.
- Derotation rate error: `2e-15` deg/min.
- Final image maximum absolute error: `5.961e-8`.
- Weight map maximum relative error: `2.426e-7`.
- FWHM: `12.163994224972893` px on both implementations.

Release actions:

- Rust workspace tests: `75/75` pass in debug and release.
- Python reference tests: `51` tests and `32` subtests pass.
- Strict Clippy and Rustfmt checks pass.
- Warmed full release pipeline: `26.49` seconds versus `53.90` seconds for
  Python, a `2.03x` speedup.
- Post-alignment derotation, recommendation, selection, and projection:
  `0.491` seconds versus `3.332` seconds for Python, a `6.78x` speedup.

The machine-readable record is
`baselines/atr585c-planet-2026-09-23/wave1-6-results.json`.

## Runtime Dependencies

- `rust/runtime/openblas64.dll` preserves NumPy-compatible BLAS and LAPACK
  rounding in iterative registration.
- AVI decoding uses the Rust `AviReader` adapter with `ffmpeg.exe` and
  `ffprobe.exe`. Missing executables produce an explicit error or can be
  supplied through `AviReader::open_with_tools`.

## Next Unit

Wave 7 replaces the PyQt6 application shell with the `eframe` desktop UI. The
current `rust/app` crate provides the initial 1440x900 workstation layout.

## Known Risks

- OpenBLAS behavior depends on the packaged ILP64 build. Replacing that DLL can
  change one-ULP registration intermediates.
- AVI support currently requires the two FFmpeg executables at runtime.
- The native UI must still reproduce all processing, preview, transport,
  cancellation, and export interactions before the Wave 8 cutover.

## Read Next

1. `rust/MAP.md`
2. `rust/DECISIONS.md`
3. `rust/baselines/atr585c-planet-2026-09-23/wave1-6-results.json`
4. `rust/tools/README.md`
5. `rust/runtime/README.md`
