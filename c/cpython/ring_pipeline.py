# His double-ring ping-pong pipeline, measured.
# Producer fills ring A (GIL released) while consumer processes ring B (GIL released); they swap.
# Both stages overlap on two cores -> throughput limited by the SLOWER stage, not produce+consume.
import numpy as np, threading, time, os, umnp_cpy

N = 20000
ITEMS = 64
# tune reps so the two stages take similar time (a balanced pipeline shows the win cleanly)
PROD_REPS = 240
CONS_REPS = 120

a = np.ones(N); b = np.full(N, 2.0); c = np.full(N, 3.0)

def stage_time():
    buf = np.empty(N)
    t = time.perf_counter()
    for _ in range(ITEMS): umnp_cpy.fma_heavy_nogil(a, b, c, buf, PROD_REPS)
    prod = (time.perf_counter() - t) / ITEMS
    t = time.perf_counter()
    for _ in range(ITEMS): umnp_cpy.sumsq_heavy_nogil(buf, CONS_REPS)
    cons = (time.perf_counter() - t) / ITEMS
    return prod, cons

def sequential():
    buf = np.empty(N)
    t = time.perf_counter()
    for _ in range(ITEMS):
        umnp_cpy.fma_heavy_nogil(a, b, c, buf, PROD_REPS)   # produce
        umnp_cpy.sumsq_heavy_nogil(buf, CONS_REPS)          # consume
    return time.perf_counter() - t

def pipelined():
    rings = [np.empty(N), np.empty(N)]                      # the two rings
    full = [threading.Semaphore(0), threading.Semaphore(0)] # ring k has data to consume
    free = [threading.Semaphore(1), threading.Semaphore(1)] # ring k is free to fill
    out = [0.0]
    def producer():
        for i in range(ITEMS):
            k = i & 1
            free[k].acquire()                               # wait until ring k is free
            umnp_cpy.fma_heavy_nogil(a, b, c, rings[k], PROD_REPS)   # deposit (GIL released)
            full[k].release()                               # ring k now full
    def consumer():
        acc = 0.0
        for i in range(ITEMS):
            k = i & 1
            full[k].acquire()                               # wait until ring k is full
            acc += umnp_cpy.sumsq_heavy_nogil(rings[k], CONS_REPS)   # take away (GIL released)
            free[k].release()                               # ring k free again
        out[0] = acc
    pt = threading.Thread(target=producer); ct = threading.Thread(target=consumer)
    t = time.perf_counter()
    pt.start(); ct.start(); pt.join(); ct.join()
    return time.perf_counter() - t, out[0]

print("cores:", os.cpu_count())
p, co = stage_time()
print("per item: produce %.3f ms, consume %.3f ms (sum %.3f ms)" % (p*1e3, co*1e3, (p+co)*1e3))

# correctness: pipelined total matches sequential total
seq_buf = np.empty(N); seq_acc = 0.0
for _ in range(ITEMS):
    umnp_cpy.fma_heavy_nogil(a, b, c, seq_buf, PROD_REPS)
    seq_acc += umnp_cpy.sumsq_heavy_nogil(seq_buf, CONS_REPS)

s = min(sequential() for _ in range(3))
res = [pipelined() for _ in range(3)]
pl = min(r[0] for r in res); pl_acc = res[0][1]
print()
print("sequential (1 thread, produce then consume): %.3f s" % s)
print("pipelined  (2 rings, producer+consumer):      %.3f s" % pl)
print("speedup: %.2fx" % (s/pl))
print("correct (pipeline result == sequential):", abs(pl_acc - seq_acc) < 1e-6 * abs(seq_acc))
