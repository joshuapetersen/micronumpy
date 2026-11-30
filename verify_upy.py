# Runs under BOTH CPython and MicroPython. Checks micronumpy against known-correct values
# (the values were taken from real numpy via verify.py). Self-contained: no numpy import.
import sys
if 'C:/Users/drago/micronumpy' not in sys.path:
    sys.path.append('C:/Users/drago/micronumpy')
import micronumpy as np
import micronumpy.fft as fft
import micronumpy.linalg as la
import math

P = 0
F = 0
fails = []

def approx(a, b, tol=1e-6):
    if isinstance(a, np.ndarray):
        a = a.tolist()
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(approx(x, y, tol) for x, y in zip(a, b))
    try:
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol + tol * abs(b)
    except TypeError:
        return a == b

def ck(name, got, want, tol=1e-6):
    global P, F
    try:
        ok = approx(got, want, tol)
    except Exception as ex:
        ok = False
        got = "ERR:" + str(ex)
    if ok:
        P += 1
    else:
        F += 1
        fails.append((name, str(got)[:55], str(want)[:55]))

a = np.array([1.0, 2, 3, 4])
ck("mean", np.mean(a), 2.5)
ck("sum", np.sum(a), 10.0)
ck("std", np.std(a), 1.1180339887498949)
ck("sqrt", np.sqrt(a), [1.0, 1.4142135623730951, 1.7320508075688772, 2.0])
ck("exp", np.exp(np.array([0.0, 1.0])), [1.0, 2.718281828459045])
ck("log", np.log(np.array([1.0, math.e])), [0.0, 1.0])
ck("abs", np.abs(np.array([-3.0, 4.0])), [3.0, 4.0])
ck("clip", np.clip(np.arange(6), 1, 4), [1, 1, 2, 3, 4, 4])
ck("dot", np.dot(a, a), 30.0)
ck("div by zero op", (np.array([1.0, -2.0, 0.0]) / 0.0).tolist(), [float("inf"), float("-inf"), float("nan")])
ck("mod by zero op", (np.array([1.0, 2.0]) % 0.0).tolist(), [float("nan"), float("nan")])
ck("floordiv by zero op", (np.array([1.0, -2.0]) // 0.0).tolist(), [float("inf"), float("-inf")])
ck("int // 0 -> 0", (np.array([1, 2]) // 0).tolist(), [0, 0])
ck("int % 0 -> 0", (np.array([1, 2]) % 0).tolist(), [0, 0])
_mm_ok = 0
try:
    np.dot(np.array([[1.0, 2, 3], [4, 5, 6]]), np.array([[1.0, 2], [3, 4]]))
except ValueError:
    _mm_ok = 1
ck("mismatched dot raises (no OOB)", _mm_ok, 1)
ck("maximum", np.maximum(np.array([1, 5, 2]), np.array([3, 1, 2])), [3, 5, 2])
ck("where", np.where(a > 2, a, 0.0), [0.0, 0.0, 3.0, 4.0])
ck("arange step", np.arange(1, 10, 2), [1, 3, 5, 7, 9])
ck("linspace", np.linspace(0, 1, 5), [0.0, 0.25, 0.5, 0.75, 1.0])
m = np.arange(6).reshape(2, 3)
ck("reshape+sum0", np.sum(m, 0), [3, 5, 7])
ck("sum1", np.sum(m, 1), [3, 12])
ck("transpose", np.transpose(m), [[0, 3], [1, 4], [2, 5]])
ck("concatenate", np.concatenate([np.array([1, 2]), np.array([3, 4])]), [1, 2, 3, 4])
ck("stack", np.stack([np.array([1, 2]), np.array([3, 4])]), [[1, 2], [3, 4]])
ck("argmax", np.argmax(np.array([3, 1, 7, 2])), 2)
ck("argsort", np.argsort(np.array([3, 1, 2])), [1, 2, 0])
ck("sort", np.sort(np.array([3, 1, 2])), [1, 2, 3])
ck("unique", np.unique(np.array([3, 1, 2, 1, 3])), [1, 2, 3])
ck("median", np.median(np.array([5.0, 1, 3])), 3.0)
ck("percentile25", np.percentile(np.arange(5), 25), 1.0)
ck("cumsum", np.cumsum(np.array([1, 2, 3, 4])), [1, 3, 6, 10])
ck("diff", np.diff(np.array([1, 4, 9, 16])), [3, 5, 7])
ck("roll", np.roll(np.arange(5), 2), [3, 4, 0, 1, 2])
ck("bincount", np.bincount(np.array([0, 1, 1, 3, 3, 3])), [1, 2, 0, 3])
ck("interp", np.interp(np.array([1.5]), np.array([1, 2, 3]), np.array([10, 20, 30])), [15.0])
ck("convolve", np.convolve(np.array([1.0, 2, 3]), np.array([0, 1, 0.5])), [0.0, 1.0, 2.5, 4.0, 1.5])
ck("outer", np.outer(np.array([1, 2]), np.array([3, 4])), [[3, 4], [6, 8]])
# broadcasting + assignment
g = np.arange(10)
g[g > 5] = -1
ck("mask assign", g, [0, 1, 2, 3, 4, 5, -1, -1, -1, -1])
ck("broadcast 2d+1d", np.arange(6).reshape(2, 3) + np.array([10, 20, 30]), [[10, 21, 32], [13, 24, 35]])
# fft
sig = [math.sin(2 * math.pi * 3 * i / 32) for i in range(32)]
ck("rfft peak", np.argmax(np.abs(fft.rfft(np.array(sig)))), 3)
back = fft.irfft(fft.rfft(np.array(sig)), 32)
ck("irfft roundtrip", np.max(np.abs(back - np.array(sig))), 0.0, tol=1e-9)
# linalg
A = np.array([[4.0, 1, 2], [1, 5, 3], [2, 3, 6]])
ck("det", la.det(A), 70.0, tol=1e-6)
ck("norm", la.norm(a), 5.477225575051661)
ck("solve", la.solve(A, np.array([1.0, 2, 3])), [0.0, 0.14285714285714285, 0.42857142857142855], tol=1e-6)
ck("eigvalsh", la.eigvalsh(np.array([[2.0, 0], [0, 3]])), [2.0, 3.0], tol=1e-6)
# extra batch
ck("hamming", np.hamming(4), [0.08, 0.77, 0.77, 0.08], tol=1e-2)
ck("negative", np.negative(a), [-1, -2, -3, -4])
ck("tril", np.tril(np.arange(9).reshape(3, 3)), [[0, 0, 0], [3, 4, 0], [6, 7, 8]])
ck("union1d", np.union1d(np.array([1, 2, 3]), np.array([2, 3, 4])), [1, 2, 3, 4])
ck("flipud", np.flipud(np.arange(4)), [3, 2, 1, 0])
ck("polymul", np.polymul(np.array([1, 1]), np.array([1, 1])), [1, 2, 1])
ck("average_w", np.average(a, weights=np.array([1.0, 2, 3, 4])), 3.0)
ck("float32 dtype", np.zeros(3, np.float32).tolist(), [0.0, 0.0, 0.0])
ck("random reproducible", np.random.default_rng(5).random(3), np.random.default_rng(5).random(3))

print("")
print("micronumpy IN " + sys.implementation.name.upper() + ": PASS " + str(P) + "  FAIL " + str(F) + "  of " + str(P + F))
for name, g, w in fails:
    print("  FAIL " + name + "  got " + g + "  want " + w)
