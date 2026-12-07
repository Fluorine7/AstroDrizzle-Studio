# Rust Migration Tools

## Wave 0 Comparison

Run from the repository root:

```powershell
python rust\tools\compare_wave0.py "D:\素材\planetary\20260923\2026-09-23-2238_9-Pla-ATR585C.ser"
```

The command samples frames `0`, `250`, `500`, `750`, and `999`. It compares the
complete decoded SHA-256, sums, and extrema of each sampled frame, then compares
rows `800..808`, sampled pixels, and timestamps against the Python core. It also
performs bidirectional float FITS round trips. Temporary FITS files are created
in a system temporary directory and removed automatically.

## Full-Pipeline Numerical Gate

Run the direct Python-to-Rust pipeline comparison with:

```powershell
python rust\tools\compare_pipeline.py `
  "D:\素材\planetary\20260923\2026-09-23-2238_9-Pla-ATR585C.ser" `
  --frames 1000
```

The command creates a temporary deterministic SER subset, runs both pipelines,
compares alignment, recommendation, image, weight, selected-index, and FWHM
outputs, prints per-stage Python/Rust timings and speedups, and removes the
temporary result folder. Use `--frames 120` for the development regression
subset.

After the Rust pipeline can produce a result archive with the same keys as the
baseline, run:

```powershell
python rust\tools\check_numeric_equivalence.py `
  --expected rust\baselines\atr585c-planet-2026-09-23\result-baseline.npz `
  --actual path\to\result-rust.npz
```

The command enforces ADR-004. A matching archive exits with code `0`. Any image,
weight, selected-index, metadata, parameter, or FWHM mismatch exits with code `1`.

## Wave 0 Benchmark

```powershell
python rust\tools\benchmark_wave0.py "D:\素材\planetary\20260923\2026-09-23-2238_9-Pla-ATR585C.ser"
```

The benchmark performs seven warm runs on the same five complete SER frames.
It reports in-process median time, cold-process time, and speedup. This number
applies only to the completed data layer and must not be presented as a
full-pipeline result.
