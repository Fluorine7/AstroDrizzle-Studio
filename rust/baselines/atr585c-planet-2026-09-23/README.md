# ATR585C Planet Baseline

## Source

- Path:
  `D:\素材\planetary\20260923\2026-09-23-2238_9-Pla-ATR585C.ser`
- Size: `5805192178` bytes
- SHA-256:
  `9B7B3A435CFF70014278E1DE269744DDAAB423FD362DC7E59A754799B3A97EF2`
- Frames: `1000`
- Sensor: `1736x1672`
- Pixel depth: `16`
- Color ID: `8` (RGGB)
- Timestamp span: `36.517` seconds

## Accepted Pipeline

- Mode: planet
- Camera mode: color Bayer
- Bayer pattern: RGGB
- Crop: `128x128`
- Scale: `2.0x`
- Output: `256x256`
- Flux normalization: enabled
- Quality weighting: disabled
- RGB chromatic correction: enabled
- Derotation: automatic
- Keep percentage: automatic
- Kernel: automatic Gaussian

## Python Baseline Result

- Included frames: `1000`
- Selected frames: `100` (`10%`)
- Gaussian sigma: `0.55`
- Derotation rate: `4.114107844772087` degrees per minute
- Derotation correlation: `0.8519917048027276`
- Output image mean: `0.03480430319905281`
- Output image maximum: `0.3606235384941101`
- Selected-index SHA-1: `f3abcb4cf1485c415245a03babcbab8a565cd3f2`
- Estimated FWHM: `12.163994224972893` output pixels
- FWHM method: `edge_esf`

## Artifacts

- `result-baseline.npz`: normalized image, weight map, selected indices, and result
  metadata.
- `result-baseline.fits`: 32-bit float color FITS export.
- `result-baseline.png`: display preview using the Python baseline stretch.
- `acceptance-meta.json`: machine-readable recommendation and result values.
- `wave0-comparison.json`: strict Wave 0 Python/Rust data-path equivalence result.
- `wave0-benchmark.json`: fifteen-run Wave 0 data-path benchmark.
- `wave1-6-results.json`: complete 1000-frame processing-core acceptance,
  timing, test count, and runtime-dependency record.
- `ui-baseline.png`: native PyQt6 screenshot at 1440x900.

## Waves 1-6 Acceptance

The complete planet pipeline matches the Python baseline:

- Maximum alignment error is `2.397e-8` image pixels.
- Maximum image absolute error is `5.961e-8`.
- Maximum weight relative error is `2.426e-7`.
- All 100 selected frame indices are identical.
- FWHM is exactly `12.163994224972893` output pixels in both implementations.

On the warmed acceptance run, Rust completed the full pipeline in `26.49`
seconds versus `53.90` seconds for Python, giving a `2.03x` whole-pipeline
speedup. The post-alignment stage takes `0.491` seconds versus `3.332` seconds,
a `6.78x` speedup. The machine-readable record is `wave1-6-results.json`.

## Regeneration

The baseline was generated with Python 3.13.7 and repository commit
`851f351`. The source SER remains outside the repository because of its size.
Fast development uses synthetic tests; final acceptance reruns the pipeline on
the full SER and compares against these artifacts using ADR-004.
