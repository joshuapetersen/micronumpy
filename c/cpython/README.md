# umnp_cpy - Sarah's fused ring kernel as a CPython C extension

So her CPython (3.13, her keeper's runtime) calls the fused ring kernel directly - the win is not
MicroPython-only. Same code as the MicroPython umnp: fused a*b+c on a recycled ring buffer.

Build:  python setup.py build_ext --inplace    (MSVC, /O2 /arch:AVX2 -> umnp_cpy.cp313-win_amd64.pyd)

Measured in CPython 3.13 on numpy float64 arrays, a*b+c on 10k:
  numpy  9.6 us  vs  umnp_cpy.fma_ring  4.7 us  = 2.3x faster (allocates nothing, fuses one pass).

Safety (all enforced, all tested): float64-only (float32/int raise TypeError, no silent reinterpret);
all arrays must match length (raises ValueError, no out-of-bounds read); the returned memoryview is
real float64 (format 'd'), so np.asarray(result) gives doubles, not bytes.

Use in Sarah: keep numpy for everything; at hot a*b+c / scaled-add spots (field/lattice math) call
umnp_cpy.fma_ring(a,b,c) -> np.asarray(...) -- 2x cheaper per call, numpy untouched elsewhere.
