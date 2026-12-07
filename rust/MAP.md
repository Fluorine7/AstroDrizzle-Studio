# AstroDrizzle Studio Rust Migration Map

## Goal

Replace the Python `core` package and PyQt6 desktop UI with a native Rust desktop
application. The Rust application must preserve the current processing behavior,
workflow, exports, and dark workstation presentation on Windows x64. The Python
application remains available as the behavioral baseline until the final cutover.

## State Legend

- `open`: not started.
- `claimed by <session> <date>`: owned by one active session.
- `done`: implementation and acceptance checks passed.
- `blocked`: cannot proceed until a named blocker is resolved.

## Waves

| Wave | Unit | State | Depends on | Acceptance |
| --- | --- | --- | --- | --- |
| 0 | Workspace, core data model, SER loader, FITS utilities | done (2026-12-07) | Baseline manifest | Full ATR585C SER header, sampled frame bands, timestamps, Bayer masks, and FITS round trips match Python |
| 1 | FITS sequence and AVI decoding | done (2026-12-07) | Wave 0 | FITS directory and AVI fixtures match frame order, depth, RGB/Bayer detection, bands, and timestamps |
| 2 | Extraction and tracking | done (2026-12-07) | Wave 1 | Planet, lunar, and transit extraction tests match centroids, origins, masks, quality fields, timestamps, and frame inclusion |
| 3 | Compact, transit, and lunar registration | done (2026-12-07) | Wave 2 | Synthetic registration tests pass and full ATR585C shifts are within 0.02 px of Python |
| 4 | Drizzle projection, kernels, and RGB correction | done (2026-12-07) | Wave 3 | Synthetic reconstruction tests pass and full ATR585C image/weight outputs meet the ADR-004 tolerance |
| 5 | Keep and kernel recommendations, field derotation, PSF/FWHM | done (2026-12-07) | Wave 4 | Recommendations and derotation match the full-video baseline and the final Drizzle meets ADR-004 |
| 6 | Exports and display mapping | done (2026-12-07) | Wave 4 | FITS, TIFF, PNG, display stretch, filename, and filter behavior match the Python fixtures |
| 7 | Rust `eframe` desktop UI | open | Core waves 0-6 | 1440x900 reference workflow is functionally complete and visually close to `baselines/atr585c-planet-2026-09-23/ui-baseline.png` |
| 8 | Integration, packaging, and cutover | open | Wave 7 | Native Windows x64 executable passes full application workflow and replaces the default launcher |

## First Unit

Wave 0 is complete. It created:

- `rust/core-rs`: a pure Rust processing library with domain types and SER/FITS primitives.
- `rust/app`: the `eframe` application shell.
- A characterization harness that compares Python and Rust outputs.

The completed implementation checklist is:

1. Parse the ATR585C SER header.
2. Read full frames and row bands in little- and big-endian fixtures.
3. Read timestamps relative to frame 0.
4. Generate Bayer masks and channel slices for all four patterns.
5. Parse and write the FITS variants used by the application.
6. Run unit tests and report differences.

Verification:

- Rust workspace tests: 10 passed.
- Real SER sampled frames: 0, 250, 500, 750, and 999 matched Python exactly
  over the complete decoded frame SHA-256, sums, extrema, fixed row band,
  first samples, center samples, and timestamps.
- Python-to-Rust and Rust-to-Python float FITS round trips matched.
- Result record:
  `baselines/atr585c-planet-2026-09-23/wave0-comparison.json`.
- Warm in-process benchmark: Rust is 2.03x faster than Python for five sampled
  complete SER frames. Standalone process wall time is 6.60x faster. This covers
  only the Wave 0 data path.

## Waves 1-6 Result

The complete processing core passes the supplied ATR585C baseline:

- 1000 frames included and 100 selected frame indices match exactly.
- Maximum shift error is `2.397e-8` px.
- Derotation rate difference is `2e-15` degrees per minute.
- Maximum final-image absolute error is `5.961e-8`.
- Maximum weight-map relative error is `2.426e-7`.
- Python and Rust FWHM are both `12.163994224972893` px.
- Release tests pass `75/75`; Python tests pass `51` tests and `32` subtests.
- Strict workspace Clippy and Rustfmt checks pass.
- The warmed release pipeline takes `26.49` seconds versus `53.90` seconds for
  Python on the same run, a `2.03x` whole-pipeline speedup.
- The post-alignment stage takes `0.491` seconds versus `3.332` seconds for
  Python, a `6.78x` speedup. Drizzle projection is `8.76x` faster and automatic
  derotation is `5.67x` faster.

The machine-readable result is
`baselines/atr585c-planet-2026-09-23/wave1-6-results.json`. NumPy-compatible
BLAS and LAPACK results are provided by `runtime/openblas64.dll`.

## Baseline

- Source SER:
  `D:\素材\planetary\20260923\2026-09-23-2238_9-Pla-ATR585C.ser`
- SHA-256:
  `9B7B3A435CFF70014278E1DE269744DDAAB423FD362DC7E59A754799B3A97EF2`
- Capture: 1000 frames, 1736x1672, 16-bit RGGB SER, 36.517 s timestamp span.
- Acceptance pipeline: planet mode, 128x128 crop, RGGB, automatic alignment,
  automatic derotation, automatic keep recommendation, Gaussian Drizzle at 2.0x.
- Python result: 100 frames kept at 10%, sigma 0.55, 256x256 RGB.
- Baseline artifacts are in `rust/baselines/atr585c-planet-2026-09-23/`.

## Open Questions

None at the current decision frontier.

## Out of Scope Until Windows Cutover

- macOS and Linux release packaging.
- Store distribution and signing.
- Removal of the legacy Python implementation before full acceptance.
- Pixel-identical native widget rendering across operating systems.

## Pointers

- Decisions: `rust/DECISIONS.md`
- Domain names: `rust/GLOSSARY.md`
- Dependency research: `rust/research/`
- Baseline manifest: `rust/baselines/atr585c-planet-2026-09-23/README.md`
- Current handoff: `rust/HANDOFF.md`
