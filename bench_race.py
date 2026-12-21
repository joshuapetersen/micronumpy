"""micronumpy itself (with his kernels under it) against numpy: same values, results checked equal, best of rounds, order alternated."""
import sys, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, micronumpy as mnp
print("micronumpy kernels:", getattr(mnp._umnp, "__name__", None))
def best(fn, reps, rounds=7):
    r = []
    for _ in range(rounds):
        t = time.perf_counter()
        for _ in range(reps): fn()
        r.append((time.perf_counter() - t) / reps * 1e6)
    return min(r)
def race(name, fn, gn, reps):
    a1 = best(fn, reps); m1 = best(gn, reps); m2 = best(gn, reps); a2 = best(fn, reps)
    a, m = min(a1, a2), min(m1, m2)
    print(f"  {name:<22} numpy {a:9.2f} us  micronumpy {m:9.2f} us  {'MICRONUMPY FASTER' if m < a else 'numpy faster'} {max(a,m)/min(a,m):.2f}x", flush=True)
rng = np.random.default_rng(1)
for n in (1_000, 10_000, 100_000):
    A, B, C = (rng.random(n) + 0.5 for _ in range(3))
    a, b, c = (mnp.array(x.tolist()) for x in (A, B, C))
    reps = max(5, 300_000 // n)
    for nm, f, g in (("a+b", lambda: A + B, lambda: a + b), ("a*b", lambda: A * B, lambda: a * b), ("a/b", lambda: A / B, lambda: a / b),
                     ("a*2.5", lambda: A * 2.5, lambda: a * 2.5), ("a*b+c", lambda: A * B + C, lambda: a * b + c),
                     ("sum(a)", lambda: A.sum(), lambda: a.sum()), ("dot(a,b)", lambda: np.dot(A, B), lambda: mnp.dot(a, b))):
        x, y = f(), g()
        assert np.allclose(np.asarray(x, dtype=float), np.array(y.tolist() if hasattr(y, "tolist") else y, dtype=float), rtol=1e-12), nm
    print(f"N = {n:,}")
    for nm, f, g in (("a+b", lambda: A + B, lambda: a + b), ("a*b", lambda: A * B, lambda: a * b), ("a/b", lambda: A / B, lambda: a / b),
                     ("a*2.5", lambda: A * 2.5, lambda: a * 2.5), ("a*b+c", lambda: A * B + C, lambda: a * b + c),
                     ("sum(a)", lambda: A.sum(), lambda: a.sum()), ("dot(a,b)", lambda: np.dot(A, B), lambda: mnp.dot(a, b))):
        race(nm, f, g, reps)
