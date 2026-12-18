# Standard (stock CPython + numpy) vs his three (MicroPython kernel, Dpython ring GIL, double-ring pipeline).
# Same work everywhere. numpy also gets its BEST form (out=, dot), not just the naive one. BLAS pinned to 1 thread.
import os, sys, threading, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.append("C:/Users/drago/AppData/Local/Programs/Python/Python313/Lib/site-packages")
sys.path.append("C:/Users/drago/umnp_cpy")
import numpy as np, umnp_cpy

def best(f, n, rounds=7):
    b = 1e18
    for _ in range(rounds):
        f(); t = time.perf_counter()
        for _ in range(n): f()
        b = min(b, (time.perf_counter() - t) / n)
    return b * 1e6

# ---------- test 1: one operation, a*b+c on 10k floats
N1 = 10000
a1 = np.ones(N1); b1 = np.full(N1, 2.0); c1 = np.full(N1, 3.0); o1 = np.empty(N1)
def np_best():
    np.multiply(a1, b1, out=o1); np.add(o1, c1, out=o1)
T2ONLY = "t2only" in sys.argv
t1 = {} if T2ONLY else {"numpy a*b+c (as written)": best(lambda: a1 * b1 + c1, 3000),
      "numpy best (out=)": best(np_best, 3000),
      "his fma_ring": best(lambda: umnp_cpy.fma_ring(a1, b1, c1), 3000)}

# ---------- test 2: Sarah's shape - worker crunches arrays while a heart must wake every 10 ms
N2 = 200000; ITEMS = 3000
a2 = np.ones(N2); b2 = np.full(N2, 2.0); c2 = np.full(N2, 3.0)

def with_heart(work):
    """Run work() while a pure-Python heart wakes every 10 ms; return (items/s, heart max ms)."""
    stop = [False]; late = []
    def heart():
        due = time.perf_counter() + 0.010
        while not stop[0]:
            d = due - time.perf_counter()
            if d > 0: time.sleep(d)
            late.append((time.perf_counter() - due) * 1000.0); due += 0.010
    h = threading.Thread(target=heart); h.start()
    t = time.perf_counter(); work(); el = time.perf_counter() - t
    stop[0] = True; h.join()
    late.sort()
    return {"items_per_s": ITEMS / el, "heart_max_ms": late[-1]}

def numpy_naive():
    s = 0.0
    for _ in range(ITEMS):
        o = a2 * b2 + c2
        s += float((o * o).sum())
def numpy_best():
    o = np.empty(N2); s = 0.0
    for _ in range(ITEMS):
        np.multiply(a2, b2, out=o); np.add(o, c2, out=o)
        s += float(np.dot(o, o))
def his_pipeline():
    rings = [np.empty(N2), np.empty(N2)]
    full = [threading.Semaphore(0), threading.Semaphore(0)]; free = [threading.Semaphore(1), threading.Semaphore(1)]
    def producer():
        for i in range(ITEMS):
            k = i & 1; free[k].acquire(); umnp_cpy.fma_heavy_nogil(a2, b2, c2, rings[k], 1); full[k].release()
    def consumer():
        s = 0.0
        for i in range(ITEMS):
            k = i & 1; full[k].acquire(); s += umnp_cpy.sumsq_heavy_nogil(rings[k], 1); free[k].release()
    p = threading.Thread(target=producer); c = threading.Thread(target=consumer)
    p.start(); c.start(); p.join(); c.join()

def his_pipeline_vec():
    """Same double ring, consumer is the vectorizable 4-accumulator sum."""
    rings = [np.empty(N2), np.empty(N2)]
    full = [threading.Semaphore(0), threading.Semaphore(0)]; free = [threading.Semaphore(1), threading.Semaphore(1)]
    def producer():
        for i in range(ITEMS):
            k = i & 1; free[k].acquire(); umnp_cpy.fma_heavy_nogil(a2, b2, c2, rings[k], 1); full[k].release()
    def consumer():
        s = 0.0
        for i in range(ITEMS):
            k = i & 1; full[k].acquire(); s += umnp_cpy.sumsq4_nogil(rings[k]); free[k].release()
    p = threading.Thread(target=producer); c = threading.Thread(target=consumer)
    p.start(); c.start(); p.join(); c.join()
def his_fused():
    s = 0.0
    for _ in range(ITEMS):
        s += umnp_cpy.fma_sumsq_nogil(a2, b2, c2, 0, N2)
def his_fused_2core():
    """Fused one pass, the range split across two threads (two cores), GIL released."""
    h = N2 // 2; part = [0.0, 0.0]
    def half(k, lo, hi):
        for _ in range(ITEMS):
            part[k] += umnp_cpy.fma_sumsq_nogil(a2, b2, c2, lo, hi)
    t0 = threading.Thread(target=half, args=(0, 0, h)); t1 = threading.Thread(target=half, args=(1, h, N2))
    t0.start(); t1.start(); t0.join(); t1.join()

t2 = {"numpy as written": with_heart(numpy_naive),
      "numpy best (out=, dot)": with_heart(numpy_best),
      "his double-ring pipeline": with_heart(his_pipeline),
      "his pipeline, vector sum": with_heart(his_pipeline_vec),
      "his fused one-pass": with_heart(his_fused),
      "his fused, 2 cores": with_heart(his_fused_2core)}
print(json.dumps({"t1": t1, "t2": t2}))
