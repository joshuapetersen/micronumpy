# umnp — native C kernel for micronumpy on MicroPython

`umnp.c` is a MicroPython user C module: native float64 kernels (elementwise +,-,*,/, scalar forms,
matmul, matvec, sum) operating directly on `array.array('d')` buffers. micronumpy imports `umnp` if
present and routes float64 hot paths through it; on CPython (no `umnp`) it falls back to pure Python.

## Build into MicroPython (Windows port, MSVC)
Drop `umnp.c` into `micropython/ports/windows/` (the vcxproj compiles `ports/windows/*.c` and the
qstr/module scan picks up `MP_REGISTER_MODULE`), then rebuild:
  msbuild ports/windows/micropython.vcxproj -p:Configuration=Release -p:Platform=x64
For other ports, add it as a USER_C_MODULES entry with a micropython.mk/.cmake.

## HONEST RESULT (corrected): numpy is faster at the API level; the kernel loop alone is marginally faster
At the level code is actually written, numpy is ~60x FASTER than micronumpy here (a*b+c on 10k: numpy 12us vs
micronumpy 765us). The earlier "4.8x faster" was an UNFAIR comparison - raw kernel with output preallocated vs
numpy while it allocated. The only real win: the fused C loop itself, output preallocated, is ~1.7x faster than
numpy's out= (33us vs 57us at 50k). The real bottleneck is ALLOCATION: a MicroPython array alloc costs ~349us/10k
(97% of an op). The lever for cost is killing allocation (in-place out= ops, buffer reuse), NOT more fusion.
AVX2 enabled in release.props; do NOT set FloatingPointModel=Fast (breaks IEEE inf/nan).

## Measured (MicroPython, Windows port, vs the pure-Python path)
- elementwise a*b+a (1000):  25,333 us -> 238 us   (106x)
- matmul 32x32:              42,589 us -> 127 us   (335x)
- sum (1000):                   209 us ->  10 us   (21x)
Correctness unchanged: verify_upy 51/51 with the kernel active.
