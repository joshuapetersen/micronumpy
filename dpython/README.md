# Dpython: ring hand-off in the CPython GIL

Dpython is CPython 3.13.15 with Joshua Petersen's ring hand-off built into the GIL.
Stock CPython signals one condition variable and lets every waiting thread race for the GIL.
Dpython instead gives each waiter a ticket and a slot of its own in a ring of 64, each slot
with its own condition variable. On release, the GIL goes to the next ticket in order and
only that slot is woken. A ticket abandoned by an exiting thread is marked skip so the
ring never stalls.

## Files

- `ring_gil.patch`: the change to `Include/internal/pycore_gil.h` and `Python/ceval_gil.c`
  (from commit a4396f6 on CPython tag v3.13.15).
- `apply_ring_gil.py`: the same change as a script; run it from a CPython 3.13.15 source tree.
- `gil_bench.py`: heart-vs-hogs wake-up, throughput and fairness benchmark.
- `gil_stress.py`: 80-thread stress test.
- `bench_vs.py`: micronumpy's C kernels vs numpy on stock and Dpython.
- `ab.jsonl`, `vs.jsonl`, `vs2.jsonl`, `vs3.jsonl`: raw results.

## Build (Windows, MSVC)

```
git clone --depth 1 --branch v3.13.15 https://github.com/python/cpython.git cpython_source
cd cpython_source
git apply ../ring_gil.patch          # or: python ../apply_ring_gil.py
```

Fetch the externals, one per tag (zlib-1.3.1, bzip2-1.0.8, xz-5.2.5, sqlite-3.50.4.0, mpdecimal-4.0.0):

```
git clone --depth 1 --branch <tag> https://github.com/python/cpython-source-deps externals/<tag>
```

Then:

```
msbuild PCbuild\pcbuild.proj /t:Build /m /p:Configuration=Release /p:Platform=x64 /p:IncludeExternals=true /p:IncludeCTypes=false /p:IncludeSSL=false /p:IncludeTkinter=false
```

About 5-7 minutes on 2 cores. (`build.bat -E` leaves out zlib and fails.)

## Measured (2026-11-30, stock = C, Dpython = D, interleaved runs)

- Worst wake-up of a 10 ms heart thread against 3 CPU hogs: C 186-245 ms, D 51-55 ms (about 4x better).
- 4-thread throughput: C 32.6-33.8M, D 38.7-42.9M (about +24 %).
- Fairness (coefficient of variation): 0.052 -> 0.036.
- Single thread and 1 hog: no difference.
- Correctness: 80-thread stress OK; test_threading, test_thread and test_threading_local
  (270 tests) pass on D.

2026-12-13: on throughput tests of C kernels that release the GIL, Dpython equals stock
within noise. The ring changes who gets the GIL next, not how much work is done.

## Not done

- Full CPython test suite and pyperformance not run.
- More than 64 simultaneous waiters share slots (correct, tested at 80); the abandoned-skip
  case with more than 64 waiters during interpreter shutdown is untested.
