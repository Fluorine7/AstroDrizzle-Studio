# Numerics and Format Research

## Array and Python Boundary

The original core uses NumPy for array storage, reductions, FFT, percentile,
median, least-squares, and broadcasting. The Rust core uses `ndarray` for dense
buffers and `nalgebra` for small linear systems. NumPy-style broadcasting is
implemented explicitly where it affects behavior.

Source: <https://numpy.org/doc/stable/reference/arrays.html>

## FITS

`fitsrs` provides pure Rust FITS image parsing, ordered cards, random-access
readers, and a writer. It supports the standard image data types used by the
application. The current application also relies on its own header parser and
partial row-band reads, so those file-layout operations will be covered by direct
tests before relying on the library for them.

Sources:

- <https://docs.rs/fitsrs/latest/fitsrs/>
- <https://fits.gsfc.nasa.gov/fits_standard.html>

## FFT

`rustfft` is pure Rust, selects AVX/SSE/NEON implementations through its planner,
and leaves output normalization to the caller. The port must apply the inverse
scaling explicitly and verify frequency ordering and shift conventions against
NumPy fixtures.

Source: <https://docs.rs/rustfft/latest/rustfft/>

## Images

The `image` crate provides PNG encoding, typed image buffers, and common image
operations. TIFF encoding will be selected after the export unit tests define
the required uncompressed 16-bit layout. FITS export remains application-specific
because it includes custom cards and row orientation.

Source: <https://docs.rs/image/latest/image/>

## Numerical Traps

- NumPy integer division, floor, remainder, NaN, and infinity behavior must not be
  replaced by Rust panics in reachable paths.
- `np.percentile` and `np.median` interpolation behavior must be explicit.
- Forward and inverse FFT normalization differs.
- Array axis order in Rust is `[height, width]` and `[channel, height, width]`.
- NumPy's `argsort` tie behavior can affect selected frames. Sorting must preserve
  source-index order for equal scores.
- Least-squares solver tolerances can alter derotation and local AP estimates.
