# Benchmark micronumpy. Runs under CPython (also times real numpy) and MicroPython.
import sys, math
if 'C:/Users/drago/micronumpy' not in sys.path:
    sys.path.append('C:/Users/drago/micronumpy')

# timer abstraction
try:
    import time
    if hasattr(time, "perf_counter"):
        now = time.perf_counter           # CPython: seconds (float)
        def dt(a, b): return b - a
    else:
        now = lambda: time.ticks_us()     # MicroPython: microseconds (int)
        def dt(a, b): return time.ticks_diff(b, a) / 1e6
except Exception:
    now = lambda: 0
    def dt(a, b): return 0

def bench(fn, iters):
    fn()  # warm
    t0 = now()
    for _ in range(iters):
        fn()
    return dt(t0, now()) / iters * 1e6   # microseconds per call

def run(label, np, have_fft=True):
    import micronumpy  # noqa
    results = {}
    N = 1000
    a = np.array([float(i % 17) for i in range(N)])
    b = np.array([float((i * 3) % 13 + 1) for i in range(N)])
    results["elemwise a*b+a (1000)"] = bench(lambda: a * b + a, 200)
    results["sum (1000)"] = bench(lambda: np.sum(a), 200)
    results["mean (1000)"] = bench(lambda: np.mean(a), 200)
    results["sqrt (1000)"] = bench(lambda: np.sqrt(b), 200)
    results["exp (1000)"] = bench(lambda: np.exp(a), 200)
    results["array from list (1000)"] = bench(lambda: np.array([float(i) for i in range(N)]), 100)
    sig = np.array([math.sin(i / 7.0) for i in range(256)])
    results["rfft (256)"] = bench(lambda: np.fft.rfft(sig), 50)
    M = np.arange(32 * 32).reshape(32, 32).astype("float64")
    results["matmul 32x32"] = bench(lambda: np.dot(M, M), 20)
    print("---- " + label + " (microseconds per call) ----")
    for k in ["elemwise a*b+a (1000)", "sum (1000)", "mean (1000)", "sqrt (1000)",
              "exp (1000)", "array from list (1000)", "rfft (256)", "matmul 32x32"]:
        print("  %-26s %12.1f us" % (k, results[k]))
    return results

impl = sys.implementation.name
print("runtime:", impl)
import micronumpy as mnp
mr = run("micronumpy / " + impl, mnp)

# on CPython, also time real numpy and print the slowdown
if impl == "cpython":
    try:
        import numpy as realnp
        nr = run("real numpy (C) / cpython", realnp)
        print("---- slowdown: micronumpy vs real numpy ----")
        for k in mr:
            if nr.get(k, 0) > 0:
                print("  %-26s %8.0fx slower" % (k, mr[k] / nr[k]))
    except ImportError:
        pass
