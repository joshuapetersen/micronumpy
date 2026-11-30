"""Verify the _extra batch against numpy."""
import sys, math
sys.path.insert(0, ".")
import numpy as np
import micronumpy as mnp

P = F = 0
fails = []
def to_np(x):
    if isinstance(x, mnp.ndarray):
        return np.array(x.tolist())
    if isinstance(x, tuple):
        return tuple(to_np(e) for e in x)
    return x
def close(a, b, tol=1e-6):
    try:
        an = np.asarray(a, dtype=float); bn = np.asarray(b, dtype=float)
    except Exception:
        return bool(np.all(np.asarray(a) == np.asarray(b)))
    if an.shape != bn.shape:
        return False
    if an.size == 0:
        return True
    return bool(np.allclose(an, bn, atol=tol, rtol=1e-5, equal_nan=True))
def check(name, got, want, tol=1e-6):
    global P, F
    try:
        g = to_np(got)
        ok = all(close(gi, wi, tol) for gi, wi in zip(g, want)) if isinstance(want, tuple) else close(g, want, tol)
    except Exception as ex:
        ok = False; g = "ERR:%s" % ex
    if ok: P += 1
    else: F += 1; fails.append((name, str(g)[:60], str(want)[:60]))

a = mnp.array([1.0, 2, 3, 4]); na = np.array([1.0, 2, 3, 4])
b = mnp.array([8.0, 1, 6, 2]); nb = np.array([8.0, 1, 6, 2])
check("negative", mnp.negative(a), np.negative(na))
check("reciprocal", mnp.reciprocal(a), np.reciprocal(na))
check("cbrt", mnp.cbrt(mnp.array([8.0, 27, -8])), np.cbrt(np.array([8.0, 27, -8])))
check("exp2", mnp.exp2(a), np.exp2(na))
check("trunc", mnp.trunc(mnp.array([1.7, -1.7])), np.trunc(np.array([1.7, -1.7])))
check("deg2rad", mnp.deg2rad(mnp.array([180.0, 90])), np.deg2rad(np.array([180.0, 90])))
check("arcsinh", mnp.arcsinh(a), np.arcsinh(na))
check("logaddexp", mnp.logaddexp(a, b), np.logaddexp(na, nb))
check("floor_divide", mnp.floor_divide(b, a), np.floor_divide(nb, na))
check("copysign", mnp.copysign(a, mnp.array([-1.0, 1, -1, 1])), np.copysign(na, np.array([-1.0, 1, -1, 1])))
check("heaviside", mnp.heaviside(mnp.array([-1.0, 0, 2]), 0.5), np.heaviside(np.array([-1.0, 0, 2]), 0.5))
fr_m, wh_m = mnp.modf(mnp.array([1.25, 2.5])); fr_n, wh_n = np.modf(np.array([1.25, 2.5]))
check("modf frac", fr_m, fr_n); check("modf whole", wh_m, wh_n)
check("gcd", mnp.gcd(mnp.array([12, 15]), mnp.array([8, 10])), np.gcd(np.array([12, 15]), np.array([8, 10])))
check("bitwise_and", mnp.bitwise_and(mnp.array([6, 5]), mnp.array([3, 3])), np.bitwise_and(np.array([6, 5]), np.array([3, 3])))
check("left_shift", mnp.left_shift(mnp.array([1, 2]), mnp.array([3, 2])), np.left_shift(np.array([1, 2]), np.array([3, 2])))
check("logical_and", mnp.logical_and(mnp.array([1, 0, 1]), mnp.array([1, 1, 0])), np.logical_and(np.array([1, 0, 1]), np.array([1, 1, 0])))
check("logical_not", mnp.logical_not(mnp.array([0, 1, 2])), np.logical_not(np.array([0, 1, 2])))
check("greater", mnp.greater(a, mnp.array([2.0, 2, 2, 2])), np.greater(na, np.array([2.0, 2, 2, 2])))
check("equal", mnp.equal(a, mnp.array([1.0, 9, 3, 9])), np.equal(na, np.array([1.0, 9, 3, 9])))
check("isreal", mnp.isreal(mnp.array([1.0, 2, 3])), np.isreal(np.array([1.0, 2, 3])))

# manipulation
m = mnp.arange(6).reshape(2, 3); nm = np.arange(6).reshape(2, 3)
check("ravel func", mnp.ravel(m), np.ravel(nm))
check("reshape func", mnp.reshape(mnp.arange(6), (3, 2)), np.reshape(np.arange(6), (3, 2)))
check("transpose func", mnp.transpose(m), np.transpose(nm))
check("swapaxes", mnp.swapaxes(m, 0, 1), np.swapaxes(nm, 0, 1))
check("moveaxis", mnp.moveaxis(mnp.arange(24).reshape(2, 3, 4), 0, 2), np.moveaxis(np.arange(24).reshape(2, 3, 4), 0, 2))
check("squeeze", mnp.squeeze(mnp.arange(3).reshape(1, 3, 1)), np.squeeze(np.arange(3).reshape(1, 3, 1)))
check("expand_dims", mnp.expand_dims(mnp.arange(3), 0), np.expand_dims(np.arange(3), 0))
check("flipud", mnp.flipud(mnp.arange(4)), np.flipud(np.arange(4)))
check("fliplr", mnp.fliplr(m), np.fliplr(nm))
check("rot90", mnp.rot90(m), np.rot90(nm))
check("append", mnp.append(mnp.array([1, 2]), mnp.array([3, 4])), np.append(np.array([1, 2]), np.array([3, 4])))
check("insert", mnp.insert(mnp.array([1, 2, 4]), 2, 3), np.insert(np.array([1, 2, 4]), 2, 3))
check("delete", mnp.delete(mnp.arange(5), 2), np.delete(np.arange(5), 2))
check("resize", mnp.resize(mnp.array([1, 2, 3]), (2, 3)), np.resize(np.array([1, 2, 3]), (2, 3)))
check("trim_zeros", mnp.trim_zeros(mnp.array([0, 0, 1, 2, 0])), np.trim_zeros(np.array([0, 0, 1, 2, 0])))
check("dstack", mnp.dstack([mnp.array([1, 2]), mnp.array([3, 4])]), np.dstack([np.array([1, 2]), np.array([3, 4])]))
sp_m = mnp.split(mnp.arange(6), 3); sp_n = np.split(np.arange(6), 3)
check("split", tuple(sp_m), tuple(sp_n))

# stats
check("average", mnp.average(a), np.average(na))
check("average weighted", mnp.average(a, weights=mnp.array([1.0, 2, 3, 4])), np.average(na, weights=np.array([1.0, 2, 3, 4])))
nanarr = mnp.array([1.0, float("nan"), 3.0]); nnan = np.array([1.0, np.nan, 3.0])
check("nansum", mnp.nansum(nanarr), np.nansum(nnan))
check("nanmean", mnp.nanmean(nanarr), np.nanmean(nnan))
check("nanmax", mnp.nanmax(nanarr), np.nanmax(nnan))
check("cumprod", mnp.cumprod(mnp.array([1, 2, 3, 4])), np.cumprod(np.array([1, 2, 3, 4])))
check("trace", mnp.trace(mnp.arange(9).reshape(3, 3)), np.trace(np.arange(9).reshape(3, 3)))
check("diagonal", mnp.diagonal(mnp.arange(9).reshape(3, 3)), np.diagonal(np.arange(9).reshape(3, 3)))
check("ediff1d", mnp.ediff1d(mnp.array([1, 3, 6, 10])), np.ediff1d(np.array([1, 3, 6, 10])))
check("digitize", mnp.digitize(mnp.array([0.5, 1.5, 2.5]), mnp.array([0, 1, 2, 3])), np.digitize(np.array([0.5, 1.5, 2.5]), np.array([0, 1, 2, 3])))
hc_m, he_m = mnp.histogram(mnp.array([1.0, 1, 2, 3, 3, 3]), bins=3)
hc_n, he_n = np.histogram(np.array([1.0, 1, 2, 3, 3, 3]), bins=3)
check("histogram counts", hc_m, hc_n); check("histogram edges", he_m, he_n)
check("trapezoid", mnp.trapezoid(mnp.array([1.0, 2, 3]), dx=1.0), np.trapezoid(np.array([1.0, 2, 3]), dx=1.0))

# set ops
check("union1d", mnp.union1d(mnp.array([1, 2, 3]), mnp.array([2, 3, 4])), np.union1d(np.array([1, 2, 3]), np.array([2, 3, 4])))
check("intersect1d", mnp.intersect1d(mnp.array([1, 2, 3]), mnp.array([2, 3, 4])), np.intersect1d(np.array([1, 2, 3]), np.array([2, 3, 4])))
check("setdiff1d", mnp.setdiff1d(mnp.array([1, 2, 3]), mnp.array([2])), np.setdiff1d(np.array([1, 2, 3]), np.array([2])))

# indexing / construct
check("tri", mnp.tri(3), np.tri(3))
check("tril", mnp.tril(mnp.arange(9).reshape(3, 3)), np.tril(np.arange(9).reshape(3, 3)))
check("triu", mnp.triu(mnp.arange(9).reshape(3, 3)), np.triu(np.arange(9).reshape(3, 3)))
ti_m = mnp.triu_indices(3); ti_n = np.triu_indices(3)
check("triu_indices", ti_m, ti_n)
ur_m = mnp.unravel_index(7, (2, 4)); ur_n = np.unravel_index(7, (2, 4))
check("unravel_index", list(ur_m), list(ur_n))
check("inner", mnp.inner(a, b), np.inner(na, nb))
check("vander", mnp.vander(mnp.array([1.0, 2, 3]), 3), np.vander(np.array([1.0, 2, 3]), 3))
check("logspace", mnp.logspace(0, 2, 3), np.logspace(0, 2, 3))
check("fromfunction", mnp.fromfunction(lambda i, j: i + j, (2, 2)), np.fromfunction(lambda i, j: i + j, (2, 2)))

# windows
check("hanning", mnp.hanning(8), np.hanning(8))
check("hamming", mnp.hamming(8), np.hamming(8))
check("blackman", mnp.blackman(8), np.blackman(8))
check("bartlett", mnp.bartlett(8), np.bartlett(8))
check("kaiser", mnp.kaiser(8, 14), np.kaiser(8, 14), tol=1e-4)

# poly
check("polyadd", mnp.polyadd(mnp.array([1, 2]), mnp.array([1, 2, 3])), np.polyadd(np.array([1, 2]), np.array([1, 2, 3])))
check("polymul", mnp.polymul(mnp.array([1, 1]), mnp.array([1, 1])), np.polymul(np.array([1, 1]), np.array([1, 1])))
check("polyder", mnp.polyder(mnp.array([1, 0, 0])), np.polyder(np.array([1, 0, 0])))

# dtype helpers & scalar types
check("result_type", str(mnp.result_type(mnp.array([1]), mnp.array([1.0]))), "float64")
check("issubdtype float", mnp.issubdtype("float64", "floating"), True)
check("float32 scalar", mnp.float32(3.5), 3.5)
check("zeros with scalar-type dtype", mnp.zeros(3, mnp.float32), np.zeros(3, np.float32))
check("int64 scalar", mnp.int64(7), 7)

print("\n==================== _extra batch vs numpy ====================")
print("PASS %d   FAIL %d   of %d checks" % (P, F, P + F))
if fails:
    print("\nFAILURES:")
    for name, g, w in fails:
        print("  [FAIL] %-22s got %s  want %s" % (name, g, w))
sys.exit(1 if F else 0)
