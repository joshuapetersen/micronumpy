# micronumpy

A numpy-compatible array library for MicroPython, built for Sarah (2026-11-29).
Pure Python over the `array` module and `math` — no C extension required to be correct, so it
runs where CPython's numpy cannot. Hot paths can later be replaced by a C user module with no API change.

- `micronumpy/__init__.py` — core ndarray, dtypes, broadcasting, indexing, constructors, ufuncs, reductions
- `micronumpy/_extra.py`   — the rest of numpy's top-level surface
- `micronumpy/fft.py`      — rfft, irfft, fft, ifft, freqs, shifts (Cooley-Tukey + DFT)
- `micronumpy/linalg.py`   — norm, inv, solve, det, lstsq, pinv, eigh/eigvalsh (Jacobi)
- `micronumpy/random.py`   — Generator/RandomState (SplitMix64 + Box-Muller)

## State (verified against real numpy on CPython)
- Coverage: 310 of numpy's 494 public top-level names.
- `verify.py`:  100/100 checks pass (core).
- `verify2.py`:  76/76 checks pass (extra batch).

## Honest limits
- NOT yet run on an actual MicroPython interpreter (written to its constraints; unverified there).
- Pure Python, so far slower than C-numpy on desktop; correctness first, C user module later.
- Hard tail not built yet (184 names): svd/eig (non-symmetric), einsum, tensordot, kron, file I/O
  (save/load/loadtxt), datetime/busday, submodules (ma, char, polynomial, testing). A module
  __getattr__ names any un-built numpy symbol precisely instead of crashing silently.
- random does NOT reproduce numpy's exact Mersenne/PCG byte stream (named in random.py).
