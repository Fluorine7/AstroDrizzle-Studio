# AstroDrizzle Studio Rust Decisions

## ADR-001: Replace the Processing Core and Desktop UI with Rust

Status: accepted (2026-12-07)

Context: The current application uses Python, NumPy, PyAV, Pillow, and PyQt6.
The requested replacement is a Rust core named `core-rs` and the user selected a
complete Rust desktop UI.

Decision: Build a pure Rust desktop application with `core-rs` as a reusable
library crate and an `eframe` application crate. Keep the Python implementation
as the behavioral reference until the Rust application passes the cutover gates.

Consequences: All processing and UI code moves to Rust. The Python implementation
is not part of the shipped Rust executable and remains in the repository only for
baseline generation and temporary shadow comparisons.

## ADR-002: Preserve the Complete Core Feature Set

Status: accepted (2026-12-07)

Context: The Python core supports SER, FITS directories, AVI, Bayer and mono
sensors, already demosaiced RGB, planet, lunar, and transit workflows, automatic
and manual derotation, multi-AP lunar registration, recommendations, PSF/FWHM
measurement, and FITS/TIFF/PNG export.

Decision: The Rust application preserves the complete user-visible feature set.
Code may be reorganized into idiomatic Rust modules, but supported inputs, modes,
options, outputs, and error behavior remain available.

Consequences: The migration is a full application port rather than a
single-workflow prototype. Synthetic tests are ported by behavior, and the real
SER is the end-to-end acceptance workload.

## ADR-003: Use eframe and Recreate the Existing Workstation Layout

Status: accepted (2026-12-07)

Context: The user selected `egui/eframe` and requested the interface to be as
close as practical to the current PyQt6 application, without requiring pixel-level
identity across different widget toolkits.

Decision: Use `eframe` for a native desktop application. Reproduce the existing
1440x900 information architecture, dark astronomy theme, left processing sidebar,
large central viewer, transport controls, and bottom tabs. Preserve colors,
spacing relationships, labels, status feedback, and the primary interaction order.

Consequences: Platform-driven font and control metrics may differ. Functional
equivalence and layout similarity take precedence over pixel identity.

## ADR-004: Numerical Equivalence Bars

Status: accepted (2026-12-07)

Context: Floating-point operation order and FFT implementations differ between
NumPy and Rust. The user accepted numerical equivalence with tight tolerances.

Decision:

- Final normalized RGB image: per-element absolute error at most `1e-5`.
- Weight map: relative error at most `1e-5` where the baseline magnitude is above
  `1e-12`; absolute error at most `1e-5` elsewhere.
- Selected frame indices: exact equality for the recorded acceptance pipeline.
- Output shape, color mode, kernel name, frame count, and keep percentage: exact.
- Alignment shifts: maximum absolute error at most `0.02` image pixels.
- Automatic field rotation rate: absolute error at most `0.02` degrees per minute.
- FWHM: absolute error at most `0.05` output pixels.
- Error types and success/failure behavior: equivalent.

Consequences: FITS bytes and compressed PNG bytes need not be identical. Pixel
arrays and contract metadata are compared directly. Any mismatch beyond these
bars is a port defect unless a new ADR supersedes this decision.

## ADR-005: Input, Image, and Video Dependencies

Status: accepted (2026-12-07)

Context: NumPy is the original array library. PyAV exposes FFmpeg decoding.
Pillow handles PNG previews. The Rust plan needs equivalent capabilities and must
ship on Windows x64.

Decision:

- Use `ndarray` for dense arrays and the packaged OpenBLAS/LAPACK runtime for
  the small registration products and solves that affect final equivalence.
- Use `rustfft` for FFT and phase-correlation work.
- Use a narrow custom FITS reader and writer so row-band reads and export cards
  preserve the application contract.
- Use `image` and a dedicated TIFF encoder for PNG and TIFF export.
- Use the Rust `AviReader` adapter with packaged `ffmpeg.exe` and `ffprobe.exe`
  for AVI. A missing executable produces an explicit user-facing error.
- Implement SER parsing directly because the format is small and the application
  requires precise pixel and timestamp endian handling.

Consequences: FFmpeg remains a native runtime dependency. Keyboard and pixel
semantics are verified with fixtures before the AVI unit is marked done.

## ADR-006: Processing Data Model and Numeric Precision

Status: accepted (2026-12-07)

Context: The Python pipeline stores raw crops, works in float64 for most
measurements, and uses float32 selectively for throughput. Memory mapping is used
when extracted arrays exceed 1.2 GB.

Decision: Use typed raw image buffers (`u8`, `u16`, and RGB variants) and explicit
float64 working buffers. Preserve NumPy operation order where it affects results.
Use memory-mapped temporary storage for large extraction arrays. Parallelize
independent frame work with Rayon while preserving deterministic output order.

Consequences: The core avoids one universal dynamic pixel type in hot loops.
Conversion boundaries are explicit and covered by tests.

## ADR-007: Windows x64 First and Phased Cutover

Status: accepted (2026-12-07)

Context: The existing release and CI target is Windows x64. The user selected a
phased cutover.

Decision: Complete and verify Windows x64 first. Keep Python and PyQt6 runnable
through every wave. Mark units done only after their core tests and baseline
checks pass. Switch the default packaged launcher to the Rust executable after
the complete pipeline and UI replay pass.

Consequences: Cross-platform packaging is deferred. Every wave remains
independently reviewable and reversible.

## ADR-008: Baseline Recording Method

Status: accepted (2026-12-07)

Context: The user supplied a 5.8 GB SER. Reading it for every inner-loop test is
slow, and the repository should not embed the source video.

Decision: Keep the full SER as the external end-to-end acceptance input. Store its
path, size, SHA-256, pipeline metadata, normalized result, weight map, selected
frame indices, and reference UI screenshot under
`rust/baselines/atr585c-planet-2026-09-23/`. Use deterministic small synthetic
fixtures for fast unit tests and a deterministic frame subset for development.

Consequences: CI can use synthetic fixtures. Full local acceptance requires access
to the supplied SER. Baseline output changes require a new ADR.

## ADR-009: Wave Checkpoints

Status: accepted (2026-12-07)

Context: The migration spans complete processing and desktop UI replacement.

Decision: Stop for review after Wave 0, after the processing core is complete
through Wave 6, and before final Windows packaging and cutover. Continue within a
wave without intermediate approval unless a blocker changes scope or acceptance.

Consequences: Early feedback validates the architecture and toolchain. The full
processing core gets one integrated review before UI-heavy work proceeds.

## ADR-010: Numerically Matched Dense Linear Algebra

Status: accepted (2026-12-07)

Context: Compact registration runs six iterative passes. A one-ULP difference in
the reference drizzle matrix is amplified into a visible final image and weight
map difference. NumPy delegates these products to a `scipy`-patched ILP64
OpenBLAS build.

Decision: Package the ILP64 OpenBLAS DLL used by the Python reference and invoke
its row-major CBLAS and LAPACKE paths through `libloading`. Preserve Python's
left-associative drizzle multiplication order and NumPy's pairwise summation
order. Release builds use this runtime for numerical acceptance. Debug builds
use `ndarray` as a fast regression fallback; release tests cover the production
path.

Consequences: The Windows distribution gains a 20 MiB runtime DLL. Replacing the
runtime with another BLAS implementation requires a new numerical acceptance
run and may change iterative registration at the ULP level.

## ADR-011: Deterministic Backstage Parallelism

Status: accepted (2026-12-07)

Context: Compact RGB Drizzle has three independent output-channel accumulators.
Parallelizing frames would change per-pixel floating-point addition order and
could alter the accepted image.

Decision: Parallelize the R, G, and B channel projections. Each channel processes
the selected frames in their original order and owns one accumulator. The
derotation angular search reuses coordinate and sample buffers while preserving
the sequential correlation-sum order.

Consequences: The 1000-frame ATR585C planet workflow retains exact selected
indices and stays within the image and weight gates. Compact Mono projection and
transit-detail paths that share ordered state continue using the sequential
projection loop.
