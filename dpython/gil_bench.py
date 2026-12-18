# C/D A/B test of the GIL: stock CPython (C) vs ring hand-off (Dpython, D).
# Pure-Python threads, so every step needs the GIL - this is exactly what the GIL governs.
import sys, threading, time, statistics, json

def single_thread(secs=1.0):
    """Control: no contention. The ring must NOT make plain single-thread code slower."""
    n = 0; end = time.perf_counter() + secs
    while time.perf_counter() < end:
        n += 1
    return n

def fairness(threads=4, secs=3.0):
    """N CPU-bound threads compete for the GIL. Fair = equal counts; total = throughput."""
    counts = [0] * threads; stop = [False]
    def spin(k):
        n = 0
        while not stop[0]:
            n += 1
        counts[k] = n
    ts = [threading.Thread(target=spin, args=(k,)) for k in range(threads)]
    for t in ts: t.start()
    time.sleep(secs); stop[0] = True
    for t in ts: t.join()
    mean = statistics.mean(counts)
    return {"total": sum(counts), "cv": statistics.pstdev(counts) / mean if mean else 0.0,
            "min_over_max": min(counts) / max(counts) if max(counts) else 0.0}

def heart(hogs=3, secs=3.0, period=0.010):
    """Her pattern: a heart that must wake every 10 ms while worker threads hog the GIL.
    Lateness = how long past its due time the heart actually ran."""
    stop = [False]
    def hog():
        n = 0
        while not stop[0]:
            n += 1
    hs = [threading.Thread(target=hog) for _ in range(hogs)]
    for h in hs: h.start()
    late = []
    due = time.perf_counter() + period
    end = time.perf_counter() + secs
    while time.perf_counter() < end:
        d = due - time.perf_counter()
        if d > 0:
            time.sleep(d)
        late.append((time.perf_counter() - due) * 1000.0)
        due += period
    stop[0] = True
    for h in hs: h.join()
    late.sort()
    return {"p50_ms": late[len(late) // 2], "max_ms": late[-1], "beats": len(late)}

if __name__ == "__main__":
    r = {"python": sys.executable,
         "single": single_thread(),
         "fair4": fairness(4),
         "heart_3hogs": heart(3),
         "heart_1hog": heart(1)}   # control: one waiter, ordering can't matter
    print(json.dumps(r))
