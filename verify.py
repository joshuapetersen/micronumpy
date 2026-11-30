"""Verify micronumpy against real numpy on CPython. Same inputs through both, compare outputs."""
import sys, math
sys.path.insert(0, ".")
import numpy as np
import micronumpy as mnp

P = F = 0
fails = []

def close(a, b, tol=1e-6):
    a = np.asarray(a, dtype=object) if not isinstance(a, np.ndarray) else a
    try:
        an = np.asarray(a, dtype=float); bn = np.asarray(b, dtype=float)
    except Exception:
        return bool(np.all(np.asarray(a) == np.asarray(b)))
    if an.shape != bn.shape:
        return False
    if an.size == 0:
        return True
    return bool(np.allclose(an, bn, atol=tol, rtol=1e-5, equal_nan=True))

def to_np(x):
    if isinstance(x, mnp.ndarray):
        return np.array(x.tolist())
    if isinstance(x, tuple):
        return tuple(to_np(e) for e in x)
    return x

def check(name, got, want, tol=1e-6):
    global P, F
    try:
        g = to_np(got)
        if isinstance(want, tuple):
            ok = all(close(gi, wi, tol) for gi, wi in zip(g, want))
        else:
            ok = close(g, want, tol)
    except Exception as e:
        ok = False; g = "ERR:%s" % e
    if ok:
        P += 1
    else:
        F += 1; fails.append((name, str(g)[:70], str(want)[:70]))

# ---- construction & dtype
check("array 1d", mnp.array([1.0, 2, 3]), np.array([1.0, 2, 3]))
check("array 2d", mnp.array([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]]))
check("zeros", mnp.zeros((2, 3)), np.zeros((2, 3)))
check("ones", mnp.ones((3,)), np.ones((3,)))
check("full", mnp.full((2, 2), 7.0), np.full((2, 2), 7.0))
check("arange", mnp.arange(10), np.arange(10))
check("arange step", mnp.arange(1, 10, 2), np.arange(1, 10, 2))
check("arange float", mnp.arange(0, 1, 0.25), np.arange(0, 1, 0.25))
check("linspace", mnp.linspace(0, 1, 5), np.linspace(0, 1, 5))
check("eye", mnp.eye(3), np.eye(3))
check("diag from vec", mnp.diag(mnp.array([1, 2, 3])), np.diag(np.array([1, 2, 3])))
check("reshape", mnp.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3))
check("astype int", mnp.array([1.7, 2.9]).astype("int64"), np.array([1.7, 2.9]).astype("int64"))
check("transpose", mnp.arange(6).reshape(2, 3).T, np.arange(6).reshape(2, 3).T)

# ---- arithmetic & broadcasting
a = mnp.array([1.0, 2, 3]); na = np.array([1.0, 2, 3])
b = mnp.array([10.0, 20, 30]); nb = np.array([10.0, 20, 30])
check("add", a + b, na + nb)
check("sub", a - b, na - nb)
check("mul scalar", a * 2, na * 2)
check("div", b / a, nb / na)
import numpy as _np2
with _np2.errstate(divide="ignore", invalid="ignore"):
    check("div by zero (operator)", mnp.array([1.0, -2, 0]) / 0.0, np.array([1.0, -2, 0]) / 0.0)
    check("mod by zero (operator)", mnp.array([1.0, 2]) % 0.0, np.array([1.0, 2]) % 0.0)
    check("floordiv by zero (operator)", mnp.array([1.0, -2]) // 0.0, np.array([1.0, -2]) // 0.0)
    check("divide() fn by zero", mnp.divide(mnp.array([1.0, 0]), mnp.array([0.0, 0])), np.divide(np.array([1.0, 0]), np.array([0.0, 0])))
with _np2.errstate(divide="ignore", invalid="ignore"):
    check("int // 0 -> 0 (numpy)", mnp.array([1, 2]) // 0, np.array([1, 2]) // 0)
    check("int % 0 -> 0 (numpy)", mnp.array([1, 2]) % 0, np.array([1, 2]) % 0)
try:
    mnp.dot(mnp.array([[1.0, 2, 3], [4, 5, 6]]), mnp.array([[1.0, 2], [3, 4]])); _mm_ok = False
except ValueError:
    _mm_ok = True
check("mismatched dot raises ValueError (no OOB in C kernel)", _mm_ok, True)
check("pow", a ** 2, na ** 2)
check("neg", -a, -na)
check("broadcast 2d+1d", mnp.arange(6).reshape(2, 3) + mnp.array([10, 20, 30]), np.arange(6).reshape(2, 3) + np.array([10, 20, 30]))
check("rsub scalar", 10 - a, 10 - na)

# ---- ufuncs
check("exp", mnp.exp(a), np.exp(na))
check("sqrt", mnp.sqrt(b), np.sqrt(nb))
check("sin", mnp.sin(a), np.sin(na))
check("cos", mnp.cos(a), np.cos(na))
check("log", mnp.log(b), np.log(nb))
check("log2", mnp.log2(b), np.log2(nb))
check("abs", mnp.abs(mnp.array([-1.0, 2, -3])), np.abs(np.array([-1.0, 2, -3])))
check("clip", mnp.clip(mnp.arange(10), 2, 7), np.clip(np.arange(10), 2, 7))
check("maximum", mnp.maximum(a, mnp.array([2.0, 1, 5])), np.maximum(na, np.array([2.0, 1, 5])))
check("minimum", mnp.minimum(a, mnp.array([2.0, 1, 5])), np.minimum(na, np.array([2.0, 1, 5])))
check("sign", mnp.sign(mnp.array([-3.0, 0, 5])), np.sign(np.array([-3.0, 0, 5])))
check("floor", mnp.floor(mnp.array([1.7, -1.2])), np.floor(np.array([1.7, -1.2])))
check("rint", mnp.rint(mnp.array([1.4, 1.6, 2.5])), np.rint(np.array([1.4, 1.6, 2.5])))
check("arctan2", mnp.arctan2(a, b), np.arctan2(na, nb))
check("hypot", mnp.hypot(a, b), np.hypot(na, nb))

# ---- reductions
m = mnp.arange(12).reshape(3, 4); nm = np.arange(12).reshape(3, 4)
check("sum all", mnp.sum(m), np.sum(nm))
check("sum axis0", mnp.sum(m, 0), np.sum(nm, 0))
check("sum axis1", mnp.sum(m, 1), np.sum(nm, 1))
check("mean", mnp.mean(m), np.mean(nm))
check("mean axis1", mnp.mean(m, 1), np.mean(nm, 1))
check("max axis0", mnp.amax(m, 0), np.amax(nm, 0))
check("min", mnp.amin(m), np.amin(nm))
check("argmax", mnp.argmax(mnp.array([3, 1, 7, 2])), np.argmax(np.array([3, 1, 7, 2])))
check("argmin", mnp.argmin(mnp.array([3, 1, 7, 2])), np.argmin(np.array([3, 1, 7, 2])))
check("std", mnp.std(mnp.array([1.0, 2, 3, 4])), np.std(np.array([1.0, 2, 3, 4])))
check("var", mnp.var(mnp.array([1.0, 2, 3, 4])), np.var(np.array([1.0, 2, 3, 4])))
check("median odd", mnp.median(mnp.array([5.0, 1, 3])), np.median(np.array([5.0, 1, 3])))
check("median even", mnp.median(mnp.array([5.0, 1, 3, 9])), np.median(np.array([5.0, 1, 3, 9])))
check("percentile", mnp.percentile(mnp.arange(100), 25), np.percentile(np.arange(100), 25))
check("cumsum", mnp.cumsum(mnp.array([1.0, 2, 3, 4])), np.cumsum(np.array([1.0, 2, 3, 4])))
check("diff", mnp.diff(mnp.array([1, 4, 9, 16])), np.diff(np.array([1, 4, 9, 16])))
check("prod", mnp.prod(mnp.array([1, 2, 3, 4])), np.prod(np.array([1, 2, 3, 4])))

# ---- selection & shaping
check("where", mnp.where(mnp.array([1, 0, 1, 0]), mnp.array([1, 2, 3, 4]), mnp.array([10, 20, 30, 40])),
      np.where(np.array([1, 0, 1, 0]), np.array([1, 2, 3, 4]), np.array([10, 20, 30, 40])))
check("nonzero", mnp.flatnonzero(mnp.array([0, 3, 0, 7])), np.flatnonzero(np.array([0, 3, 0, 7])))
check("concatenate 1d", mnp.concatenate([mnp.array([1, 2]), mnp.array([3, 4])]), np.concatenate([np.array([1, 2]), np.array([3, 4])]))
check("concatenate 2d ax0", mnp.concatenate([mnp.arange(4).reshape(2, 2), mnp.arange(4).reshape(2, 2)], 0),
      np.concatenate([np.arange(4).reshape(2, 2), np.arange(4).reshape(2, 2)], 0))
check("stack", mnp.stack([mnp.array([1, 2]), mnp.array([3, 4])]), np.stack([np.array([1, 2]), np.array([3, 4])]))
check("vstack", mnp.vstack([mnp.array([1, 2]), mnp.array([3, 4])]), np.vstack([np.array([1, 2]), np.array([3, 4])]))
check("repeat", mnp.repeat(mnp.array([1, 2, 3]), 2), np.repeat(np.array([1, 2, 3]), 2))
check("roll", mnp.roll(mnp.arange(5), 2), np.roll(np.arange(5), 2))
check("pad", mnp.pad(mnp.array([1, 2, 3]), 2), np.pad(np.array([1, 2, 3]), 2))
check("sort", mnp.sort(mnp.array([3, 1, 2])), np.sort(np.array([3, 1, 2])))
check("argsort", mnp.argsort(mnp.array([3, 1, 2])), np.argsort(np.array([3, 1, 2])))
check("unique", mnp.unique(mnp.array([3, 1, 2, 1, 3])), np.unique(np.array([3, 1, 2, 1, 3])))
check("bincount", mnp.bincount(mnp.array([0, 1, 1, 3, 3, 3])), np.bincount(np.array([0, 1, 1, 3, 3, 3])))
check("searchsorted", mnp.searchsorted(mnp.array([1, 3, 5, 7]), 4), np.searchsorted(np.array([1, 3, 5, 7]), 4))
check("interp", mnp.interp(mnp.array([1.5, 2.5]), mnp.array([1, 2, 3]), mnp.array([10, 20, 30])),
      np.interp(np.array([1.5, 2.5]), np.array([1, 2, 3]), np.array([10, 20, 30])))
check("convolve full", mnp.convolve(mnp.array([1.0, 2, 3]), mnp.array([0, 1, 0.5])),
      np.convolve(np.array([1.0, 2, 3]), np.array([0, 1, 0.5])))
check("dot vec", mnp.dot(a, b), np.dot(na, nb))
check("dot matvec", mnp.dot(mnp.arange(6).reshape(2, 3), mnp.array([1, 2, 3])), np.dot(np.arange(6).reshape(2, 3), np.array([1, 2, 3])))
check("dot matmat", mnp.dot(mnp.arange(6).reshape(2, 3), mnp.arange(6).reshape(3, 2)),
      np.dot(np.arange(6).reshape(2, 3), np.arange(6).reshape(3, 2)))
check("outer", mnp.outer(mnp.array([1, 2]), mnp.array([3, 4])), np.outer(np.array([1, 2]), np.array([3, 4])))
check("polyfit line", mnp.polyfit(mnp.array([0.0, 1, 2, 3]), mnp.array([1.0, 3, 5, 7]), 1),
      np.polyfit(np.array([0.0, 1, 2, 3]), np.array([1.0, 3, 5, 7]), 1), tol=1e-4)
check("polyval", mnp.polyval(mnp.array([2.0, 1]), mnp.array([0.0, 1, 2])), np.polyval(np.array([2.0, 1]), np.array([0.0, 1, 2])))

# ---- indexing & assignment
g = mnp.arange(10); ng = np.arange(10)
check("slice", g[2:5], ng[2:5])
check("slice step", g[::2], ng[::2])
g2 = mnp.arange(10); ng2 = np.arange(10)
g2[3:6] = 0; ng2[3:6] = 0
check("slice assign", g2, ng2)
g3 = mnp.arange(10); ng3 = np.arange(10)
mask = g3 > 5; nmask = ng3 > 5
g3[mask] = -1; ng3[nmask] = -1
check("mask assign", g3, ng3)
check("mask get", mnp.arange(10)[mnp.arange(10) % 2 == 0], ng[ng % 2 == 0])
check("2d int index", mnp.arange(12).reshape(3, 4)[1, 2], np.arange(12).reshape(3, 4)[1, 2])
check("2d row", mnp.arange(12).reshape(3, 4)[1], np.arange(12).reshape(3, 4)[1])
check("2d col slice", mnp.arange(12).reshape(3, 4)[:, 1], np.arange(12).reshape(3, 4)[:, 1])

# ---- fft
sig = [math.sin(2 * math.pi * 3 * i / 64) + 0.5 * math.cos(2 * math.pi * 7 * i / 64) for i in range(64)]
check("rfft", mnp.fft.rfft(mnp.array(sig)), np.fft.rfft(np.array(sig)), tol=1e-6)
check("irfft roundtrip", mnp.fft.irfft(mnp.fft.rfft(mnp.array(sig)), 64), np.array(sig), tol=1e-6)
check("rfftfreq", mnp.fft.rfftfreq(64, 1.0 / 64), np.fft.rfftfreq(64, 1.0 / 64))
check("fft", mnp.fft.fft(mnp.array(sig[:8])), np.fft.fft(np.array(sig[:8])), tol=1e-6)
check("fft non-pow2", mnp.fft.fft(mnp.array(sig[:6])), np.fft.fft(np.array(sig[:6])), tol=1e-6)
check("fftshift", mnp.fft.fftshift(mnp.arange(8)), np.fft.fftshift(np.arange(8)))

# ---- linalg
A = mnp.array([[4.0, 1, 2], [1, 5, 3], [2, 3, 6]]); nA = np.array([[4.0, 1, 2], [1, 5, 3], [2, 3, 6]])
check("norm vec", mnp.linalg.norm(a), np.linalg.norm(na))
check("det", mnp.linalg.det(A), np.linalg.det(nA), tol=1e-5)
check("inv", mnp.linalg.inv(A), np.linalg.inv(nA), tol=1e-5)
check("solve", mnp.linalg.solve(A, mnp.array([1.0, 2, 3])), np.linalg.solve(nA, np.array([1.0, 2, 3])), tol=1e-5)
check("eigvalsh", mnp.linalg.eigvalsh(A), np.linalg.eigvalsh(nA), tol=1e-5)
w_m, v_m = mnp.linalg.eigh(A); w_n, v_n = np.linalg.eigh(nA)
check("eigh values", w_m, w_n, tol=1e-5)
check("lstsq", mnp.linalg.lstsq(mnp.array([[0.0, 1], [1, 1], [2, 1], [3, 1]]), mnp.array([1.0, 3, 5, 7]))[0],
      np.linalg.lstsq(np.array([[0.0, 1], [1, 1], [2, 1], [3, 1]]), np.array([1.0, 3, 5, 7]), rcond=None)[0], tol=1e-4)

# ---- random (shape & determinism, not exact numpy values)
rng = mnp.random.default_rng(42)
r1 = rng.random(100); rng2 = mnp.random.default_rng(42); r2 = rng2.random(100)
check("random reproducible", r1, r2)
check("random in [0,1)", mnp.array([1.0 if 0 <= v < 1 else 0.0 for v in r1.tolist()]), np.ones(100))
nrm = mnp.random.default_rng(1).standard_normal(5000).tolist()
check("normal mean~0", abs(sum(nrm) / len(nrm)) < 0.1, True)

print("\n==================== micronumpy vs numpy ====================")
print("PASS %d   FAIL %d   of %d checks" % (P, F, P + F))
if fails:
    print("\nFAILURES:")
    for name, g, w in fails:
        print("  [FAIL] %-22s got %s  want %s" % (name, g, w))
sys.exit(1 if F else 0)
