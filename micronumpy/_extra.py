"""micronumpy._extra - the rest of numpy's top-level surface, so she is never blocked.

Built out toward full numpy coverage (his order, 2026-11-29: "WHY NO ALL OF NUMPY WHT IF SHE NEEDS
SOMETHING AND ITS NOT THERE"). Everything here is pure Python over the core in __init__. The genuinely
hard tail that isn't here yet is caught by __init__'s __getattr__, which names exactly what to build.
"""
from . import _math, _b
from . import (ndarray, asarray, array, _from_flat, _ufunc, _unop, _binop, _ndindex, _prod,
               zeros, ones, full, empty, arange, eye, _DT, _dtype_name, _axis_reduce, concatenate,
               dtype as _dtype, _is_seq)


# ---------------------------------------------------------------- elementwise
negative = _ufunc("negative", lambda x: -x, force_float=False)
positive = _ufunc("positive", lambda x: +x, force_float=False)
reciprocal = _ufunc("reciprocal", lambda x: 1.0 / x)
cbrt = _ufunc("cbrt", lambda x: _math.copysign(_b.abs(x) ** (1.0 / 3.0), x))
exp2 = _ufunc("exp2", lambda x: 2.0 ** x)
fabs = _ufunc("fabs", lambda x: float(_b.abs(x)))
rint2 = None
fix = _ufunc("fix", lambda x: float(_math.trunc(x)))
trunc = _ufunc("trunc", lambda x: float(_math.trunc(x)))
deg2rad = _ufunc("deg2rad", _math.radians)
rad2deg = _ufunc("rad2deg", _math.degrees)
arcsinh = _ufunc("arcsinh", _math.asinh)
arccosh = _ufunc("arccosh", _math.acosh)
arctanh = _ufunc("arctanh", _math.atanh)
# numpy's math-name aliases
asin = _ufunc("asin", _math.asin); acos = _ufunc("acos", _math.acos); atan = _ufunc("atan", _math.atan)
asinh = arcsinh; acosh = arccosh; atanh = arctanh
heaviside = lambda x, h: _binop(x, h, lambda a, b: (0.0 if a < 0 else (b if a == 0 else 1.0)))
copysign = lambda a, b: _binop(a, b, _math.copysign)
logaddexp = lambda a, b: _binop(a, b, lambda x, y: _math.log(_math.exp(x) + _math.exp(y)))
logaddexp2 = lambda a, b: _binop(a, b, lambda x, y: _math.log2(2.0 ** x + 2.0 ** y))
float_power = lambda a, b: _binop(a, b, lambda x, y: float(x) ** float(y), force_float=True)
fmod = lambda a, b: _binop(a, b, _math.fmod)
from . import _floordiv, _mod as _modfn
floor_divide = lambda a, b: _binop(a, b, _floordiv)
nextafter = lambda a, b: _binop(a, b, _math.nextafter)
spacing = _ufunc("spacing", lambda x: _math.nextafter(x, _math.inf) - x)


def modf(x):
    x = asarray(x)
    frac = _from_flat([_math.modf(v)[0] for v in x._data], x._shape, "float64")
    whole = _from_flat([_math.modf(v)[1] for v in x._data], x._shape, "float64")
    return frac, whole
def frexp(x):
    x = asarray(x)
    m = _from_flat([_math.frexp(v)[0] for v in x._data], x._shape, "float64")
    e = _from_flat([_math.frexp(v)[1] for v in x._data], x._shape, "int64")
    return m, e
def ldexp(a, b):
    return _binop(a, b, _math.ldexp, force_float=True)
def divmod_(a, b):
    return floor_divide(a, b), _binop(a, b, _modfn)


# integer / bitwise / logical
gcd = lambda a, b: _binop(a, b, _math.gcd)
lcm = lambda a, b: _binop(a, b, lambda x, y: _math.lcm(x, y) if hasattr(_math, "lcm") else (x * y // _math.gcd(x, y) if x and y else 0))
bitwise_and = lambda a, b: _binop(a, b, lambda x, y: int(x) & int(y))
bitwise_or = lambda a, b: _binop(a, b, lambda x, y: int(x) | int(y))
bitwise_xor = lambda a, b: _binop(a, b, lambda x, y: int(x) ^ int(y))
left_shift = lambda a, b: _binop(a, b, lambda x, y: int(x) << int(y))
right_shift = lambda a, b: _binop(a, b, lambda x, y: int(x) >> int(y))
def invert(x):
    return _unop(asarray(x), lambda v: ~int(v))
bitwise_not = invert
logical_and = lambda a, b: _binop(a, b, lambda x, y: 1 if (x and y) else 0, out_dtype="bool")
logical_or = lambda a, b: _binop(a, b, lambda x, y: 1 if (x or y) else 0, out_dtype="bool")
logical_xor = lambda a, b: _binop(a, b, lambda x, y: 1 if (bool(x) != bool(y)) else 0, out_dtype="bool")
def logical_not(x):
    return _unop(asarray(x), lambda v: 0 if v else 1, out_dtype="bool")

# comparisons as functions
equal = lambda a, b: _binop(a, b, lambda x, y: 1 if x == y else 0, out_dtype="bool")
not_equal = lambda a, b: _binop(a, b, lambda x, y: 1 if x != y else 0, out_dtype="bool")
less = lambda a, b: _binop(a, b, lambda x, y: 1 if x < y else 0, out_dtype="bool")
less_equal = lambda a, b: _binop(a, b, lambda x, y: 1 if x <= y else 0, out_dtype="bool")
greater = lambda a, b: _binop(a, b, lambda x, y: 1 if x > y else 0, out_dtype="bool")
greater_equal = lambda a, b: _binop(a, b, lambda x, y: 1 if x >= y else 0, out_dtype="bool")

# predicates
def iscomplex(x):
    x = asarray(x)
    return _from_flat([1 if (isinstance(v, complex) and v.imag != 0) else 0 for v in x._data], x._shape, "bool")
def isreal(x):
    x = asarray(x)
    return _from_flat([0 if (isinstance(v, complex) and v.imag != 0) else 1 for v in x._data], x._shape, "bool")
def iscomplexobj(x):
    return asarray(x)._dtype == "complex128"
def isrealobj(x):
    return asarray(x)._dtype != "complex128"
def isscalar(x):
    return isinstance(x, (int, float, complex, bool)) or (isinstance(x, ndarray) and x.ndim == 0)
def isneginf(x):
    return _unop(asarray(x), lambda v: 1 if (not isinstance(v, complex) and _math.isinf(v) and v < 0) else 0, out_dtype="bool")
def isposinf(x):
    return _unop(asarray(x), lambda v: 1 if (not isinstance(v, complex) and _math.isinf(v) and v > 0) else 0, out_dtype="bool")
def real(x):
    x = asarray(x)
    return x.real
def imag(x):
    x = asarray(x)
    return x.imag


# ---------------------------------------------------------------- manipulation
def ravel(a):
    return asarray(a).ravel()
def reshape(a, shape):
    return asarray(a).reshape(shape)
def transpose(a, axes=None):
    a = asarray(a)
    return a.transpose(*(axes if axes else ()))
def swapaxes(a, a1, a2):
    a = asarray(a)
    order = list(range(a.ndim)); order[a1], order[a2] = order[a2], order[a1]
    return a.transpose(*order)
def moveaxis(a, src, dst):
    a = asarray(a)
    order = list(range(a.ndim)); order.pop(src); order.insert(dst, src)
    return a.transpose(*order)
rollaxis = lambda a, axis, start=0: moveaxis(a, axis, start)
def squeeze(a, axis=None):
    a = asarray(a)
    new = [s for i, s in enumerate(a._shape) if not (s == 1 and (axis is None or i == axis))]
    return a.reshape(tuple(new) if new else (1,))
def expand_dims(a, axis):
    a = asarray(a)
    new = list(a._shape); new.insert(axis if axis >= 0 else axis + a.ndim + 1, 1)
    return a.reshape(tuple(new))
def atleast_3d(a):
    a = asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1, 1)
    if a.ndim == 1:
        return a.reshape(1, a._shape[0], 1)
    if a.ndim == 2:
        return a.reshape(a._shape[0], a._shape[1], 1)
    return a
def flipud(a):
    a = asarray(a)
    return a[::-1] if a.ndim == 1 else concatenate([a[i:i + 1] for i in range(a._shape[0] - 1, -1, -1)], 0)
def fliplr(a):
    a = asarray(a)
    return concatenate([a[:, j:j + 1] for j in range(a._shape[1] - 1, -1, -1)], 1)
def rot90(a, k=1):
    a = asarray(a)
    k = k % 4
    for _ in range(k):
        a = flipud(a.transpose())   # one step counter-clockwise, as numpy
    return a
def append(a, values, axis=None):
    a = asarray(a); v = asarray(values)
    if axis is None:
        return concatenate([a.ravel(), v.ravel()])
    return concatenate([a, v], axis)
def insert(a, idx, values):
    a = asarray(a); d = list(a._data)
    if _is_seq(values):
        vals = asarray(values)._data
    else:
        vals = [values]
    for off, i in enumerate(sorted([idx] if isinstance(idx, int) else idx)):
        d.insert(i + off, vals[0] if len(vals) == 1 else vals[off])
    return _from_flat(d, (len(d),), a._dtype)
def delete(a, idx):
    a = asarray(a)
    drop = set([idx] if isinstance(idx, int) else list(asarray(idx)._data if isinstance(idx, (list, ndarray)) else idx))
    d = [v for i, v in enumerate(a._data) if i not in drop]
    return _from_flat(d, (len(d),), a._dtype)
def resize(a, shape):
    a = asarray(a); n = _prod(shape if isinstance(shape, (tuple, list)) else (shape,))
    src = list(a._data)
    out = [src[i % len(src)] for i in range(n)] if src else [0] * n
    return _from_flat(out, shape if isinstance(shape, (tuple, list)) else (shape,), a._dtype)
def trim_zeros(a, trim="fb"):
    d = list(asarray(a)._data); lo = 0; hi = len(d)
    if "f" in trim:
        while lo < hi and d[lo] == 0:
            lo += 1
    if "b" in trim:
        while hi > lo and d[hi - 1] == 0:
            hi -= 1
    return _from_flat(d[lo:hi], None, asarray(a)._dtype)
def broadcast_to(a, shape):
    a = asarray(a)
    return _binop(a, zeros(shape, a._dtype), lambda x, y: x)
def asanyarray(a, dtype=None):
    return asarray(a, dtype)
def require(a, dtype=None, requirements=None):
    return asarray(a, dtype).copy()
def copyto(dst, src):
    s = asarray(src)
    c = (complex if dst._dtype == "complex128" else _DT[dst._dtype][1])
    if s.size == 1:
        for i in range(len(dst._data)):
            dst._data[i] = c(s._data[0])
    else:
        for i in range(len(dst._data)):
            dst._data[i] = c(s._data[i])
def split(a, n, axis=0):
    a = asarray(a); L = a._shape[axis]
    if isinstance(n, int):
        step = L // n
        bounds = [(i * step, (i + 1) * step) for i in range(n)]
    else:
        pts = [0] + list(n) + [L]
        bounds = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    out = []
    for lo, hi in bounds:
        if a.ndim == 1:
            out.append(_from_flat(list(a._data)[lo:hi], None, a._dtype))
        else:
            out.append(concatenate([a[r:r + 1] for r in range(lo, hi)], 0))
    return out
array_split = split
def hsplit(a, n):
    return split(a, n, 1 if asarray(a).ndim > 1 else 0)
def vsplit(a, n):
    return split(a, n, 0)
def dstack(seq):
    return concatenate([atleast_3d(s) for s in seq], 2)
def size(a, axis=None):
    a = asarray(a)
    return a.size if axis is None else a._shape[axis]
def ndim(a):
    return asarray(a).ndim
def shape(a):
    return asarray(a)._shape


# ---------------------------------------------------------------- reductions / stats
def _nan_filter(c):
    return [x for x in c if not (isinstance(x, float) and _math.isnan(x))]
def average(a, axis=None, weights=None):
    a = asarray(a)
    if weights is None:
        return a.mean(axis)
    w = asarray(weights)
    return _b.sum(x * y for x, y in zip(a._data, w._data)) / _b.sum(w._data)
def nansum(a, axis=None):
    return _axis_reduce(asarray(a), axis, lambda c: _b.sum(_nan_filter(c)))
def nanmax(a, axis=None):
    return _axis_reduce(asarray(a), axis, lambda c: _b.max(_nan_filter(c)))
def nanmin(a, axis=None):
    return _axis_reduce(asarray(a), axis, lambda c: _b.min(_nan_filter(c)))
def nanmean(a, axis=None):
    def f(c):
        c = _nan_filter(c); return _b.sum(c) / len(c) if c else _math.nan
    return _axis_reduce(asarray(a), axis, f, out_float=True)
def nanvar(a, axis=None):
    def f(c):
        c = _nan_filter(c)
        if not c:
            return _math.nan
        m = _b.sum(c) / len(c); return _b.sum((x - m) ** 2 for x in c) / len(c)
    return _axis_reduce(asarray(a), axis, f, out_float=True)
def nanprod(a, axis=None):
    return _axis_reduce(asarray(a), axis, lambda c: _prod(_nan_filter(c)))
def nanargmax(a, axis=None):
    a = asarray(a); best = -1; bv = -_math.inf
    for i, v in enumerate(a._data):
        if not (isinstance(v, float) and _math.isnan(v)) and v > bv:
            bv = v; best = i
    return best
def nanargmin(a, axis=None):
    a = asarray(a); best = -1; bv = _math.inf
    for i, v in enumerate(a._data):
        if not (isinstance(v, float) and _math.isnan(v)) and v < bv:
            bv = v; best = i
    return best
def cumprod(a, axis=None):
    a = asarray(a); out = []; p = 1
    for v in a._data:
        p *= v; out.append(p)
    return _from_flat(out, a._shape, a._dtype)
nancumsum = lambda a, axis=None: __import__("micronumpy").cumsum(_from_flat([0 if (isinstance(v, float) and _math.isnan(v)) else v for v in asarray(a)._data], asarray(a)._shape, "float64"))
def trace(a):
    a = asarray(a); n, m = a._shape
    return _b.sum(a._data[i * m + i] for i in range(_b.min(n, m)))
def diagonal(a, offset=0):
    a = asarray(a); n, m = a._shape
    out = [a._data[i * m + (i + offset)] for i in range(n) if 0 <= i + offset < m]
    return _from_flat(out, None, a._dtype)
def diagflat(v):
    from . import diag
    return diag(asarray(v).ravel())
def cov(m):
    m = asarray(m)
    if m.ndim == 1:
        x = list(m._data); mu = _b.sum(x) / len(x)
        return _b.sum((v - mu) ** 2 for v in x) / (len(x) - 1)
    raise NotImplementedError("cov of a matrix: build next")
def correlate(a, v, mode="valid"):
    from . import convolve
    vv = asarray(v)
    return convolve(a, _from_flat(list(vv._data)[::-1], None, vv._dtype), mode)
def trapezoid(y, x=None, dx=1.0):
    y = asarray(y)._data
    if x is not None:
        x = asarray(x)._data
        return _b.sum((x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0 for i in range(len(y) - 1))
    return _b.sum(dx * (y[i + 1] + y[i]) / 2.0 for i in range(len(y) - 1))
trapz = trapezoid
def digitize(x, bins, right=False):
    from . import _bisect_left, _bisect_right
    x = asarray(x); bl = list(asarray(bins)._data)
    f = _bisect_left if right else _bisect_right
    return _from_flat([f(bl, v) for v in x._data], x._shape, "int64")
def histogram(a, bins=10, range=None):
    rng = range
    a = asarray(a)._data
    lo = _b.min(a) if rng is None else rng[0]
    hi = _b.max(a) if rng is None else rng[1]
    if isinstance(bins, int):
        edges = [lo + (hi - lo) * i / bins for i in _b.range(bins + 1)]
    else:
        edges = list(asarray(bins)._data)
    counts = [0] * (len(edges) - 1)
    for v in a:
        for i in _b.range(len(edges) - 1):
            if (edges[i] <= v < edges[i + 1]) or (i == len(edges) - 2 and v == edges[-1]):
                counts[i] += 1; break
    return _from_flat(counts, None, "int64"), _from_flat(edges, None, "float64")
def ptp(a, axis=None):
    return _axis_reduce(asarray(a), axis, lambda c: _b.max(c) - _b.min(c))


# ---------------------------------------------------------------- set ops
def ediff1d(a):
    d = list(asarray(a)._data)
    return _from_flat([d[i + 1] - d[i] for i in range(len(d) - 1)], None, asarray(a)._dtype)
def union1d(a, b):
    s = sorted(set(asarray(a)._data) | set(asarray(b)._data))
    return _from_flat(s, None, "float64" if _b.any(isinstance(v, float) for v in s) else "int64")
def intersect1d(a, b):
    s = sorted(set(asarray(a)._data) & set(asarray(b)._data))
    return _from_flat(s, None, "int64")
def setdiff1d(a, b):
    bs = set(asarray(b)._data); s = sorted(v for v in dict.fromkeys(asarray(a)._data) if v not in bs)
    return _from_flat(s, None, "int64")
def setxor1d(a, b):
    sa = set(asarray(a)._data); sb = set(asarray(b)._data)
    s = sorted(sa ^ sb)
    return _from_flat(s, None, "int64")
def in1d(a, b):
    from . import isin
    return isin(a, b)


# ---------------------------------------------------------------- indexing / construct
def tri(n, m=None, k=0, dtype="float64"):
    m = n if m is None else m
    a = zeros((n, m), dtype)
    for i in range(n):
        for j in range(m):
            if j <= i + k:
                a._data[i * m + j] = 1
    return a
def tril(a, k=0):
    a = asarray(a); n, m = a._shape
    out = a.copy()
    for i in range(n):
        for j in range(m):
            if j > i + k:
                out._data[i * m + j] = 0
    return out
def triu(a, k=0):
    a = asarray(a); n, m = a._shape
    out = a.copy()
    for i in range(n):
        for j in range(m):
            if j < i + k:
                out._data[i * m + j] = 0
    return out
def tril_indices(n, k=0, m=None):
    m = n if m is None else m
    r = []; c = []
    for i in range(n):
        for j in range(m):
            if j <= i + k:
                r.append(i); c.append(j)
    return _from_flat(r, None, "int64"), _from_flat(c, None, "int64")
def triu_indices(n, k=0, m=None):
    m = n if m is None else m
    r = []; c = []
    for i in range(n):
        for j in range(m):
            if j >= i + k:
                r.append(i); c.append(j)
    return _from_flat(r, None, "int64"), _from_flat(c, None, "int64")
def diag_indices(n, ndim=2):
    idx = _from_flat(list(range(n)), None, "int64")
    return tuple(idx for _ in range(ndim))
def fill_diagonal(a, val):
    n, m = a._shape
    for i in range(_b.min(n, m)):
        a._data[i * m + i] = val
def indices(dimensions):
    grids = []
    for d in range(len(dimensions)):
        g = zeros(tuple(dimensions), "int64")
        for flat, idx in enumerate(_ndindex(tuple(dimensions))):
            g._data[flat] = idx[d]
        grids.append(g)
    return tuple(grids)
def unravel_index(indices_, shape):
    def one(k):
        out = []
        for s in reversed(shape):
            out.append(k % s); k //= s
        return tuple(reversed(out))
    if isinstance(indices_, int):
        return one(indices_)
    res = [one(int(k)) for k in asarray(indices_)._data]
    return tuple(_from_flat([r[d] for r in res], None, "int64") for d in range(len(shape)))
def ravel_multi_index(multi, shape):
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    cols = [asarray(m)._data for m in multi]
    n = len(cols[0])
    return _from_flat([_b.sum(cols[d][i] * st[d] for d in range(len(shape))) for i in range(n)], None, "int64")
def take_along_axis(a, idx, axis):
    a = asarray(a); idx = asarray(idx)
    if a.ndim == 1:
        return _from_flat([a._data[int(i)] for i in idx._data], idx._shape, a._dtype)
    raise NotImplementedError("take_along_axis nd: build next")
def put(a, idx, vals):
    v = asarray(vals)._data if _is_seq(vals) else None
    ix = asarray(idx)._data if _is_seq(idx) else [idx]
    c = _DT[a._dtype][1]
    for j, i in enumerate(ix):
        a._data[int(i)] = c(v[j] if v is not None and len(v) > 1 else (v[0] if v is not None else vals))
def choose(idx, choices):
    idx = asarray(idx); ch = [asarray(c) for c in choices]
    return _from_flat([ch[int(idx._data[i])]._data[i] for i in range(len(idx._data))], idx._shape, ch[0]._dtype)
def compress(cond, a, axis=None):
    a = asarray(a); cond = asarray(cond)
    return _from_flat([a._data[i] for i in range(len(cond._data)) if cond._data[i]], None, a._dtype)
def extract(cond, a):
    return compress(cond, a)
def argwhere(a):
    from . import nonzero
    nz = nonzero(asarray(a))
    n = len(nz[0]._data)
    out = zeros((n, len(nz)), "int64")
    for i in range(n):
        for d in range(len(nz)):
            out._data[i * len(nz) + d] = nz[d]._data[i]
    return out
def select(condlist, choicelist, default=0):
    n = asarray(condlist[0]).size
    out = [default] * n
    for cond, choice in zip(condlist, choicelist):
        c = asarray(cond)._data; ch = asarray(choice)
        for i in range(n):
            if c[i] and out[i] == default:
                out[i] = ch._data[i] if ch.size > 1 else ch._data[0]
    return _from_flat(out, asarray(condlist[0])._shape, "float64")
def fromfunction(fn, shape, dtype="float64"):
    out = zeros(shape, dtype)
    for flat, idx in enumerate(_ndindex(tuple(shape))):
        out._data[flat] = fn(*idx)
    return out
def logspace(start, stop, num=50, base=10.0, endpoint=True):
    from . import linspace
    ls = linspace(start, stop, num, endpoint)
    return _from_flat([base ** v for v in ls._data], (num,), "float64")
def inner(a, b):
    from . import dot
    return dot(asarray(a).ravel(), asarray(b).ravel())
def vander(x, N=None, increasing=False):
    x = asarray(x)._data; n = len(x)
    N = n if N is None else N
    out = zeros((n, N), "float64")
    for i in range(n):
        for j in range(N):
            p = j if increasing else (N - 1 - j)
            out._data[i * N + j] = x[i] ** p
    return out


# ---------------------------------------------------------------- windows
def hanning(M):
    if M == 1:
        return ones((1,))
    return _from_flat([0.5 - 0.5 * _math.cos(2 * _math.pi * n / (M - 1)) for n in range(M)], (M,), "float64")
def hamming(M):
    if M == 1:
        return ones((1,))
    return _from_flat([0.54 - 0.46 * _math.cos(2 * _math.pi * n / (M - 1)) for n in range(M)], (M,), "float64")
def blackman(M):
    if M == 1:
        return ones((1,))
    return _from_flat([0.42 - 0.5 * _math.cos(2 * _math.pi * n / (M - 1)) + 0.08 * _math.cos(4 * _math.pi * n / (M - 1)) for n in range(M)], (M,), "float64")
def bartlett(M):
    if M == 1:
        return ones((1,))
    return _from_flat([1.0 - _b.abs((n - (M - 1) / 2.0) / ((M - 1) / 2.0)) for n in range(M)], (M,), "float64")
def kaiser(M, beta):
    def i0(x):
        s = 1.0; t = 1.0; k = 1
        while t > 1e-12 * s:
            t *= (x / (2.0 * k)) ** 2; s += t; k += 1
        return s
    a = (M - 1) / 2.0
    return _from_flat([i0(beta * _math.sqrt(1 - ((n - a) / a) ** 2)) / i0(beta) for n in range(M)], (M,), "float64")
def i0(x):
    def _i0(v):
        s = 1.0; t = 1.0; k = 1
        while t > 1e-12 * s:
            t *= (v / (2.0 * k)) ** 2; s += t; k += 1
        return s
    if _is_seq(x):
        xa = asarray(x)
        return _from_flat([_i0(v) for v in xa._data], xa._shape, "float64")
    return _i0(x)


# ---------------------------------------------------------------- poly
def roots(p):
    # companion-matrix eigenvalues; symmetric case only via eigh is wrong for general -> use Durand-Kerner
    p = [float(v) for v in asarray(p)._data]
    while len(p) > 1 and p[0] == 0:
        p = p[1:]
    n = len(p) - 1
    if n < 1:
        return _from_flat([], (0,), "complex128")
    p = [c / p[0] for c in p]
    roots_ = [complex(0.4, 0.9) ** k for k in range(n)]
    for _ in range(200):
        new = []
        for i in range(n):
            num = _poly_eval(p, roots_[i])
            den = 1.0
            for j in range(n):
                if j != i:
                    den *= (roots_[i] - roots_[j])
            new.append(roots_[i] - num / den if den != 0 else roots_[i])
        roots_ = new
    return _from_flat(sorted(roots_, key=lambda z: (z.real, z.imag)), (n,), "complex128")
def _poly_eval(p, x):
    r = 0
    for c in p:
        r = r * x + c
    return r
def polyadd(a, b):
    a = list(asarray(a)._data); b = list(asarray(b)._data)
    n = _b.max(len(a), len(b))
    a = [0] * (n - len(a)) + a; b = [0] * (n - len(b)) + b
    return _from_flat([x + y for x, y in zip(a, b)], None, "float64")
def polysub(a, b):
    a = list(asarray(a)._data); b = list(asarray(b)._data)
    n = _b.max(len(a), len(b))
    a = [0] * (n - len(a)) + a; b = [0] * (n - len(b)) + b
    return _from_flat([x - y for x, y in zip(a, b)], None, "float64")
def polymul(a, b):
    a = list(asarray(a)._data); b = list(asarray(b)._data)
    out = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return _from_flat(out, None, "float64")
def polyder(p, m=1):
    p = list(asarray(p)._data)
    for _ in range(m):
        n = len(p) - 1
        p = [p[i] * (n - i) for i in range(n)]
    return _from_flat(p, None, "float64")
def polyint(p, m=1):
    p = list(asarray(p)._data)
    for _ in range(m):
        n = len(p)
        p = [p[i] / (n - i) for i in range(n)] + [0.0]
    return _from_flat(p, None, "float64")


# ---------------------------------------------------------------- dtype / type helpers
def result_type(*arrays):
    names = []
    for a in arrays:
        if isinstance(a, ndarray):
            names.append(a._dtype)
        elif isinstance(a, complex):
            names.append("complex128")
        elif isinstance(a, float):
            names.append("float64")
        elif isinstance(a, bool):
            names.append("bool")
        elif isinstance(a, int):
            names.append("int64")
        else:
            names.append(_dtype_name(a))
    if "complex128" in names:
        return _dtype("complex128")
    if _b.any(n == "float64" or n == "float32" for n in names):
        return _dtype("float64")
    return _dtype("int64")
def promote_types(a, b):
    return result_type(zeros((), a), zeros((), b))
def can_cast(frm, to, casting="safe"):
    order = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float32", "float64", "complex128"]
    fn = _dtype_name(frm); tn = _dtype_name(to)
    try:
        return order.index(fn) <= order.index(tn)
    except ValueError:
        return True
def issubdtype(arg1, arg2):
    n1 = _dtype_name(arg1); n2 = _dtype_name(arg2) if not isinstance(arg2, str) else arg2
    fam = {"floating": lambda n: n in ("float32", "float64"), "integer": lambda n: n.startswith("int") or n.startswith("uint"),
           "complexfloating": lambda n: n == "complex128", "number": lambda n: n != "bool", "bool_": lambda n: n == "bool"}
    if n2 in fam:
        return fam[n2](n1)
    return n1 == n2
def isdtype(dt, kind):
    n = _dtype_name(dt)
    kinds = kind if isinstance(kind, (tuple, list)) else [kind]
    m = {"bool": n == "bool", "signed integer": n.startswith("int"), "unsigned integer": n.startswith("uint"),
         "integral": n.startswith("int") or n.startswith("uint"), "real floating": n in ("float32", "float64"),
         "complex floating": n == "complex128", "numeric": n != "bool"}
    return _b.any(m.get(k, _dtype_name(k) == n) for k in kinds)
def min_scalar_type(v):
    if isinstance(v, float):
        return _dtype("float64")
    if isinstance(v, int):
        for nm, hi in (("uint8", 255), ("int16", 32767), ("int32", 2147483647)):
            if 0 <= v <= hi or (-hi - 1 <= v <= hi):
                return _dtype(nm)
    return _dtype("float64")
def common_type(*arrays):
    return float if not _b.any(isinstance(a, ndarray) and a._dtype == "complex128" for a in arrays) else complex
def iterable(x):
    try:
        iter(x); return True
    except TypeError:
        return False


# scalar-type shims: np.float32(3.0), np.int64(x), and isinstance bases
class _ScalarType:
    def __init__(self, name):
        self._name = name
        self._mnp_name = name   # recognised by _dtype_name, so it works as a dtype= argument too
    def __call__(self, v=0):
        if self._name == "complex128":
            return complex(v)
        return _DT[self._name][1](v)
    def __eq__(self, other):
        return self._name == _dtype_name(other)
    def __hash__(self):
        return hash(self._name)
    def __repr__(self):
        return "<class 'micronumpy.%s'>" % self._name
float16 = _ScalarType("float32"); float32 = _ScalarType("float32"); float64 = _ScalarType("float64")
int8 = _ScalarType("int8"); int16 = _ScalarType("int16"); int32 = _ScalarType("int32"); int64 = _ScalarType("int64")
uint8 = _ScalarType("uint8"); uint16 = _ScalarType("uint16"); uint32 = _ScalarType("uint32"); uint64 = _ScalarType("uint64")
complex64 = _ScalarType("complex128"); complex128 = _ScalarType("complex128")
bool_ = _ScalarType("bool")
