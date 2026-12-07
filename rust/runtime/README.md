# Runtime Dependencies

## OpenBLAS

`openblas64.dll` is the `scipy`-patched ILP64 OpenBLAS library bundled with
NumPy 2.5.1. AstroDrizzle Studio loads it for the 3x3 LAPACK solve and the two
matrix products used during compact registration.

- Source package: NumPy 2.5.1 for CPython 3.13 on Windows x64
- File version source:
  `numpy.libs/libscipy_openblas64_-b788215d9d47792bcba3a2e2a7114320.dll`
- SHA-256:
  `B788215D9D47792BCBA3A2E2A71143205A57282828A483F1FB071CA2C159F616`
- License: BSD-3-Clause and bundled LAPACK terms in
  `THIRD_PARTY_LICENSES.txt`

The library is resolved from a sibling `runtime` directory, the executable
directory, `PATH`, `ASTRO_OPENBLAS_PATH`, or `OPENBLAS_DLL`. The ATR585C
numerical acceptance record requires this specific OpenBLAS build because the
six registration passes can amplify a one-ULP matrix-operation difference.
