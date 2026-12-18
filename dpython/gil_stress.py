import threading, time, sys
N = 80; ITER = 20000
total = [0]; lock = threading.Lock()
def work(k):
    n = 0
    for i in range(ITER):
        n += i
        if i % 500 == 0: time.sleep(0)          # force GIL release/reacquire
    with lock: total[0] += n
t0 = time.perf_counter()
ts = [threading.Thread(target=work, args=(k,)) for k in range(N)]
for t in ts: t.start()
for t in ts: t.join()
expect = N * (ITER * (ITER - 1) // 2)
print("threads=%d ok=%s elapsed=%.2fs" % (N, total[0] == expect, time.perf_counter() - t0))
