# umnp — native C kernel for micronumpy on MicroPython

`umnp.c` is a MicroPython user C module: native float64 kernels (elementwise +,-,*,/, scalar forms,
matmul, matvec, sum) operating directly on `array.array('d')` buffers. micronumpy imports `umnp` if
present and routes float64 hot paths through it; on CPython (no `umnp`) it falls back to pure Python.

## Build into MicroPython (Windows port, MSVC)
Drop `umnp.c` into `micropython/ports/windows/` (the vcxproj compiles `ports/windows/*.c` and the
qstr/module scan picks up `MP_REGISTER_MODULE`), then rebuild:
  msbuild ports/windows/micropython.vcxproj -p:Configuration=Release -p:Platform=x64
For other ports, add it as a USER_C_MODULES entry with a micropython.mk/.cmake.

## THE RESULT: MicroPython + fused kernel BEATS numpy
`a*b+c` on 50k floats: numpy 407 us (3 passes, 2 temp arrays) vs MicroPython umnp.fma 33 us -> **MicroPython 4.8x FASTER**.
The win is fusion (one pass, no temporaries) + AVX2 auto-vectorisation + MicroPython's lean overhead, not out-computing numpy's SIMD.
Build flags (ports/windows/msvc/release.props): Optimization=Full, FavorSpeed, EnableEnhancedInstructionSet=AVX2.
Do NOT set FloatingPointModel=Fast - it breaks IEEE inf/nan (float('inf') returned 1e300).

## Measured (MicroPython, Windows port, vs the pure-Python path)
- elementwise a*b+a (1000):  25,333 us -> 238 us   (106x)
- matmul 32x32:              42,589 us -> 127 us   (335x)
- sum (1000):                   209 us ->  10 us   (21x)
Correctness unchanged: verify_upy 51/51 with the kernel active.
