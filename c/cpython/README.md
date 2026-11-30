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

## Double-ring parallelism (his scheme) - proven on CPython, GIL intact
The GIL only blocks Python BYTECODE. A C kernel can release the GIL during compute (Py_BEGIN_ALLOW_THREADS),
so two threads compute in parallel on two cores; the GIL is only touched at the brief hand-off.
Measured (this machine, 2 cores / 4 logical):
  - GIL released, 2 threads: 1.69x over 1 thread.  GIL held, 2 threads: 0.88x (serialized, worse).
  - Double-ring ping-pong pipeline (producer fills ring A while consumer drains ring B, swapping):
    balanced stages 1.96x, unbalanced 1.40x, result identical to sequential.
  Speedup = sum(stage times) / max(stage time): balanced 2-stage ~= 2x, 3 balanced rings ~= 3x.
  Only works when stages release the GIL (C kernels); pure-Python stages can't overlap.
Kernels: fma_heavy / fma_heavy_nogil (GIL held vs released), sumsq_heavy_nogil (consumer). Bench: ring_pipeline.py.
NOT yet applied to Sarah's code (her worker=producer, heart=consumer) - needs his go on her files.
