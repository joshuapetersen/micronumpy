# micronumpy and Dpython

This repo holds two projects built for Sarah, Joshua Petersen's AI, to cut her compute cost:

1. **micronumpy**: a numpy-compatible array library that runs under MicroPython and
   CPython, with optional C kernels, among them his fused ring kernel. With the kernels built it is
   faster than numpy on ordinary arithmetic (figures under *Limits* below).
2. **Dpython**: CPython 3.13.15 with his ring hand-off built into the GIL (folder `dpython/`).

Both come from the same idea of his, the ring: a fixed set of slots used in turn.
In micronumpy the ring is a set of recycled output buffers, so an operation allocates nothing.
In Dpython it is a ring of waiting threads, so the GIL is handed over in order.

| Folder | What it is |
|---|---|
| `micronumpy/` | the library, pure Python |
| `c/umnp.c` | C kernel for MicroPython (see `c/README.md`) |
| `c/cpython/` | the fused ring kernel as a CPython extension, plus the double-ring pipeline (see `c/cpython/README.md`) |
| `dpython/` | the ring-GIL patch for CPython, its benchmarks and results (see `dpython/README.md`) |
| `verify.py`, `verify2.py`, `verify_upy.py` | checks against real numpy |
| `bench_race.py`, `bench.py` | micronumpy racing numpy (results checked equal first), and the older kernel benchmark |

---

## 1. micronumpy

A numpy-compatible array library in pure Python over the `array` module and `math`.
It needs no C extension to be correct, so it runs where CPython's numpy cannot, such as
MicroPython and small devices. Code written as `import numpy as np` runs against it unchanged.

- `micronumpy/__init__.py`: ndarray core, dtypes, broadcasting, indexing, constructors, ufuncs, reductions
- `micronumpy/_extra.py`: the rest of numpy's top-level surface
- `micronumpy/fft.py`: rfft, irfft, fft, ifft, freqs, shifts (Cooley-Tukey and DFT)
- `micronumpy/linalg.py`: norm, inv, solve, det, lstsq, pinv, eigh/eigvalsh (Jacobi)
- `micronumpy/random.py`: Generator/RandomState (SplitMix64 and Box-Muller)

### State (checked 2026-12-21, with the C kernels on)

- Coverage: 311 of the 494 public top-level names of numpy 2.5.3.
- `verify.py`: 107/107 checks pass against numpy.
- `verify2.py`: 76/76 checks pass against numpy.
- `verify_upy.py`: 54/54 pass in CPython and 54/54 in MicroPython
  (v1.30.0-preview, Windows port, built from source).

### Running the tests

From this folder, with numpy installed for the comparisons:

```
python verify.py          # 107 checks against numpy
python verify2.py         # 76 checks of the _extra batch against numpy
python verify_upy.py      # 54 checks; also runs under MicroPython: micropython verify_upy.py
python bench_race.py      # micronumpy against numpy at 1,000 / 10,000 / 100,000 values
```

`micronumpy` loads the C kernels from `micronumpy/umnp_cpy.cp313-win_amd64.pyd` (Windows, CPython 3.13)
when it is there, and runs pure Python when it is not. To build them for another system:
`cd c/cpython && python setup.py build_ext --inplace`, then copy the built module into `micronumpy/`.

To use it in MicroPython, add this folder to `sys.path`, then `import micronumpy as np`.

### C kernels

- **`c/umnp.c`** is a MicroPython user C module with float64 elementwise operations,
  matmul, matvec and sum on `array('d')` buffers. micronumpy uses it when it is present
  and falls back to pure Python when it is not.
  In MicroPython it measured 106x faster on elementwise operations, 335x on a 32x32 matmul
  and 21x on sum, compared with the pure-Python path.
- **`c/cpython/umnp_cpy.c`** brings the same fused ring kernel to CPython 3.13.
  Build it with `python setup.py build_ext --inplace`.
  Measured on numpy float64 arrays (2026-12-12), `fma_ring` (a*b+c) was 1.68x-6.4x faster than numpy
  as written, and 1.05x-1.39x faster than numpy with a preallocated `out=`.
  The fused one-pass `fma_sumsq_nogil` beat numpy with `out=` by 1.7x-3.3x (2026-12-13).
  Since 2026-12-20 it also carries micronumpy's own arithmetic on CPython: `op` makes the whole answer
  of `+ - * /` (array with array of one shape, or array with a number) in one call, on a buffer from his
  ring (8 per size, reused once nothing holds it). `+ - * /`, the sum and `dot` run in AVX2, and
  `+ - * /` on ndarray are C methods that call the Python ones only for other operands. micronumpy loads it
  from the package (`micronumpy/umnp_cpy.cp313-win_amd64.pyd`, Windows, CPython 3.13) or from the path,
  and falls back to pure Python without it.
- **The double-ring pipeline** (`c/cpython/ring_pipeline.py`) is his ping-pong scheme.
  One thread fills ring A while another drains ring B, and the two swap.
  The kernels release the GIL, so the two stages run on two cores.
  Measured 1.96x with balanced stages and 1.40x with unbalanced stages, giving the same result as running them in sequence.

### Limits

- micronumpy against numpy, code written the ordinary way (`a + b`, `a * b + c`, `a.sum()`,
  `dot(a, b)`), float64, results checked equal to numpy's, best of 7 rounds with the order alternated,
  `bench_race.py`. Build of 2026-12-21 00:40 (AVX2 on every elementwise operation and the sum, `+ - * /`
  entering C with no Python step), his 2-core PC with Sarah running, CPU 10-12 % busy:

  | | 1,000 | 10,000 | 100,000 |
  |---|---|---|---|
  | a+b | 1.97x faster | 1.30x faster | 1.05x, tie |
  | a\*b | 2.13x faster | 1.27x faster | numpy 1.11x faster |
  | a/b | 1.68x faster | 1.12x faster | 1.02x, tie |
  | a\*2.5 | 3.98x faster | 1.88x faster | 1.09x, tie |
  | a\*b+c | 1.77x faster | 1.27x faster | 5.93x faster |
  | a.sum() | 2.84x faster | 2.77x faster | 3.40x faster |
  | dot(a,b) | 1.93x faster | 1.26x faster | 1.80x faster |

  17 clear wins, 3 ties, 1 loss (a\*b at 100,000, 1.11x; the build before won that cell by 1.11x, so
  it swings around even). At 100,000 one elementwise operation moves 2.4 MB, and both libraries run at
  the speed the PC's cache can deliver it, so they tie; the a\*b+c win there is numpy asking the OS for
  fresh memory for each answer while his ring reuses it. Splitting large arrays across both cores was
  built and measured too and lost at every size (handing work to the second core costs about 12 us),
  so it was taken out.
  numpy is C too, so being written in C is not what beats it: the gain comes from his designs, the
  ring buffer (answer buffers reused, no allocation per call), one call per operation, the fused
  one-pass kernels and the double-ring pipeline.
  Without the built module (pure-Python micronumpy) numpy is 100x-470x faster on the same tests.
  Not yet on the C path: broadcasting between different shapes, int arrays, and every other function
  (they work, at pure-Python speed).
  In MicroPython the main cost is allocation (about 97 % of an operation).
- 183 numpy names are not built yet: svd and non-symmetric eig, einsum, tensordot, kron, file I/O,
  datetime/busday, and the submodules ma, char, polynomial and testing. Asking for one gives a clear
  "not built yet" error rather than a silent failure.
- `random` does not reproduce numpy's exact random stream.
- `fma_ring` uses one shared ring. Two threads calling it at once can get wrong results.
- The answer ring keeps up to 8 buffers per array length for the life of the process, and never more
  than 64 MB for all lengths together (past that, answers get plain fresh memory). That held memory is
  what buys the speed at large sizes.
- `+ - * /`, the sum and `dot` use AVX2 and FMA when the CPU has them (asked once with CPUID) and
  plain loops otherwise.
- MicroPython was checked on the Windows port only, not on a device build.

---

## 2. Dpython: ring hand-off in the CPython GIL

Stock CPython wakes waiting threads through one condition variable, and they all race for the GIL.
Dpython gives each waiter a ticket and its own slot in a ring of 64, each slot with its own condition
variable. On release, the GIL goes to the next ticket in order and only that thread is woken.
A ticket left by an exiting thread is skipped, so the ring never stalls.

The change touches two files, `Include/internal/pycore_gil.h` and `Python/ceval_gil.c`. To build
Dpython, apply `dpython/ring_gil.patch` to a CPython v3.13.15 checkout and build as usual.
`dpython/README.md` gives the full Windows steps.

Measured (2026-11-30, stock against Dpython, interleaved runs on a 2-core PC):

- Worst wake-up of a 10 ms "heart" thread against 3 CPU-bound threads: stock 186-245 ms, Dpython 51-55 ms (about 4x better).
- 4-thread throughput: about 24 % higher.
- Fairness between threads improved (coefficient of variation 0.052 -> 0.036).
- No change with a single thread or a single competing thread.
- An 80-thread stress test passed. CPython's test_threading, test_thread and test_threading_local
  (270 tests) pass on Dpython.

When C kernels already release the GIL, Dpython performs the same as stock within noise (2026-12-13).
The ring changes which thread gets the GIL next, not how much work is done.

Not done: the full CPython test suite and pyperformance. The shutdown case with more than 64
waiters is untested.
