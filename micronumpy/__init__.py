"""micronumpy - a numpy-compatible array library for MicroPython.

Built for Sarah (his order, 2026-11-29: "if micro python dosent have numpy BUILD IT ... MICRONUMPY").
Pure Python over the `array` module and `math`, so it runs where CPython's numpy cannot: no C
extension required to be correct. The hot paths can be replaced by a C user module later without
changing this API. Scoped to the 169 numpy symbols her code uses, verified against real numpy.

Storage is a flat `array.array`; an ndarray is that buffer plus a shape and a dtype. Basic indexing
returns copies, not views (a named limit: shared-view aliasing is not yet modelled); in-place
assignment into the owning array works for int, slice, tuple, boolean-mask and fancy indices.
"""
try:
    import array as _array
except ImportError:  # pragma: no cover
    raise
import math as _mathmod
try:
    import builtins as _b
except ImportError:  # pragma: no cover - extremely old runtimes
    _b = __import__("builtins")


class _MathShim:
    """math, but a function missing from this runtime (some MicroPython builds lack log2, expm1,
    asinh, nextafter, ...) returns a stub that raises only when called, so import never breaks."""
    def __getattr__(self, name):
        f = getattr(_mathmod, name, None)
        if f is not None:
            return f
        def _missing(*a, **k):
            raise NotImplementedError("micronumpy: math.%s is not in this runtime's math module" % name)
        return _missing


_math = _MathShim()

try:
    import umnp as _umnp          # native float64 kernels (MicroPython C module); absent on CPython
except ImportError:
    try:
        from . import umnp_cpy as _umnp   # 2026-12-20: the same kernels built for CPython (c/cpython), shipped in this package
    except ImportError:
        try:
            import umnp_cpy as _umnp      # or built elsewhere on the path
        except ImportError:
            _umnp = None
    if _umnp is not None and not hasattr(_umnp, "binop"):
        _umnp = None                      # a folder or an older build of that name, not his kernels

# --- buffer ring: reused float64 buffers by size (his ring.py / context blocks = numpy's datacache).
# Allocation becomes a slot pop; a released array returns its buffer to the ring. No GC-heap churn.
_POOL = {}
def _take(n):
    free = _POOL.get(n)
    if free:
        return free.pop()
    return _array.array("d", bytes(n * 8))
def _give(buf):
    free = _POOL.setdefault(len(buf), [])
    if len(free) < _RING_SLOTS:          # his ring: a fixed number of slots per size, never an unbounded heap
        free.append(buf)
_RING_SLOTS = 8
# 2026-12-20, his order "the whole point of build it was to make it faster then nump": on CPython, + - * / of float64 arrays (and of a
# float64 array and a number) are made whole in his C kernels (umnp_cpy.op): the arithmetic, and the answer itself on a buffer of his
# ring. A ring buffer is free again once nothing holds it, so a loop of arithmetic reuses the same few buffers. Anything else, and
# MicroPython, go the way they went before.
_OP = None
def empty_pooled(shape):
    if isinstance(shape, int):
        shape = (shape,)
    out = ndarray(shape, "float64", _data=_take(_prod(shape)))
    out._pooled = True
    return out
def pool_stats():
    return {sz: len(v) for sz, v in _POOL.items()}

# ------------------------------------------------------------------ dtypes
# name -> (array typecode, python caster, is_float, is_complex, itemsize)
_DT = {
    "float64": ("d", float, True, False, 8), "float32": ("f", float, True, False, 4),
    "int8": ("b", int, False, False, 1), "uint8": ("B", int, False, False, 1),
    "int16": ("h", int, False, False, 2), "uint16": ("H", int, False, False, 2),
    "int32": ("i", int, False, False, 4), "uint32": ("I", int, False, False, 4),
    "int64": ("q", int, False, False, 8), "uint64": ("Q", int, False, False, 8),
    "bool": ("B", lambda v: 1 if v else 0, False, False, 1),
}
# aliases numpy code uses as np.<name>
float64 = "float64"; float32 = "float32"; float16 = "float32"
int8 = "int8"; int16 = "int16"; int32 = "int32"; int64 = "int64"
uint8 = "uint8"; uint16 = "uint16"; uint32 = "uint32"; uint64 = "uint64"
intp = "int64"; integer = "int64"; floating = "float64"
complex128 = "complex128"; bool_ = "bool"
pi = getattr(_mathmod, "pi", 3.141592653589793); e = getattr(_mathmod, "e", 2.718281828459045)
inf = float("inf"); nan = float("nan"); newaxis = None
Inf = inf; NINF = -inf; NAN = nan; euler_gamma = 0.5772156649015329


def _dtype_name(dt):
    if dt is None:
        return "float64"
    _mn = getattr(dt, "_mnp_name", None)
    if _mn is not None:
        return _mn
    if isinstance(dt, str):
        return dt if dt in _DT or dt == "complex128" else {"float": "float64", "int": "int64", "double": "float64", "bool_": "bool"}.get(dt, dt)
    if dt is float:
        return "float64"
    if dt is int:
        return "int64"
    if dt is bool:
        return "bool"
    if isinstance(dt, dtype):
        return dt.name
    return str(dt)


class dtype:
    def __init__(self, name):
        self.name = _dtype_name(name)
    @property
    def kind(self):
        if self.name == "complex128":
            return "c"
        if self.name == "bool":
            return "b"
        return "f" if _DT[self.name][2] else "i"
    @property
    def itemsize(self):
        return 16 if self.name == "complex128" else _DT[self.name][4]
    def __eq__(self, other):
        return self.name == _dtype_name(other)
    def __repr__(self):
        return "dtype('%s')" % self.name
    def __str__(self):
        return self.name


def _prod(seq):
    p = 1
    for x in seq:
        p *= x
    return p


def _is_seq(x):
    return isinstance(x, (list, tuple)) or isinstance(x, ndarray)


# ------------------------------------------------------------------ ndarray
class ndarray:
    def __init__(self, shape, dtype="float64", _data=None):
        if isinstance(shape, int):
            shape = (shape,)
        self._shape = tuple(int(s) for s in shape)
        self._dtype = _dtype_name(dtype)
        n = _prod(self._shape)
        if self._dtype == "complex128":
            self._data = _data if _data is not None else [0j] * n
        else:
            tc = _DT[self._dtype][0]
            if _data is None:
                self._data = _array.array(tc, bytes(n * _DT[self._dtype][4]))
            else:
                self._data = _data

    # ---- introspection
    @property
    def shape(self):
        return self._shape
    @shape.setter
    def shape(self, s):
        self._reshape_inplace(s)
    @property
    def dtype(self):
        return dtype(self._dtype)
    @property
    def ndim(self):
        return len(self._shape)
    @property
    def size(self):
        return _prod(self._shape)
    @property
    def T(self):
        return self.transpose()
    @property
    def real(self):
        if self._dtype != "complex128":
            return self
        return _from_flat([c.real for c in self._data], self._shape, "float64")
    @property
    def imag(self):
        if self._dtype != "complex128":
            return zeros(self._shape, self._dtype)
        return _from_flat([c.imag for c in self._data], self._shape, "float64")
    @property
    def flat(self):
        return iter(self._data)

    def __len__(self):
        return self._shape[0] if self._shape else 0

    # ---- strides (C-order, in elements)
    def _strides(self):
        st = [1] * len(self._shape)
        for i in range(len(self._shape) - 2, -1, -1):
            st[i] = st[i + 1] * self._shape[i + 1]
        return st

    def _flat_index(self, idx):
        st = self._strides()
        return _b.sum(i * s for i, s in zip(idx, st))

    # ---- shape ops
    def reshape(self, *shape):
        if len(shape) == 1 and _is_seq(shape[0]):
            shape = tuple(shape[0])
        shape = list(shape)
        neg = [i for i, s in enumerate(shape) if s == -1]
        if neg:
            known = _prod([s for s in shape if s != -1])
            shape[neg[0]] = self.size // _b.max(known, 1)
        if _prod(shape) != self.size:
            raise ValueError("cannot reshape size %d into %s" % (self.size, tuple(shape)))
        out = ndarray(tuple(shape), self._dtype, _data=self._data)
        return out

    def _reshape_inplace(self, shape):
        if isinstance(shape, int):
            shape = (shape,)
        shape = list(shape)
        if -1 in shape:
            known = _prod([s for s in shape if s != -1])
            shape[shape.index(-1)] = self.size // _b.max(known, 1)
        self._shape = tuple(shape)

    def ravel(self):
        return ndarray((self.size,), self._dtype, _data=self._data)
    def flatten(self):
        return ndarray((self.size,), self._dtype, _data=_copy_buf(self._data, self._dtype))

    def copy(self):
        return ndarray(self._shape, self._dtype, _data=_copy_buf(self._data, self._dtype))

    def astype(self, dt):
        dn = _dtype_name(dt)
        if dn == self._dtype:
            return self.copy()
        return _from_flat([_DT[dn][1](v) if dn != "complex128" else complex(v) for v in self._data], self._shape, dn)

    def transpose(self, *axes):
        if self.ndim < 2:
            return self.copy()
        if len(axes) == 1 and _is_seq(axes[0]):
            axes = tuple(axes[0])
        if not axes:
            axes = tuple(range(self.ndim - 1, -1, -1))
        newshape = tuple(self._shape[a] for a in axes)
        out = ndarray(newshape, self._dtype)
        sd = self._data; od = out._data
        if self.ndim == 2 and axes == (1, 0):   # the common M.T: tight double loop, no per-element index math
            n, m = self._shape; p = 0
            for j in range(m):
                base = j
                for i in range(n):
                    od[p] = sd[base]; p += 1; base += m
            return out
        st = self._strides()
        for flat, idx in enumerate(_ndindex(newshape)):
            src = [0] * self.ndim
            for k, a in enumerate(axes):
                src[a] = idx[k]
            od[flat] = sd[_b.sum(i * s for i, s in zip(src, st))]
        return out

    def tolist(self):
        return _to_nested(self._data, self._shape, 0, self._strides())

    # ---- indexing
    def __getitem__(self, key):
        return _getitem(self, key)
    def __setitem__(self, key, value):
        _setitem(self, key, value)
    def __iter__(self):
        if self.ndim == 1:
            return iter(self._data)
        return (self[i] for i in range(self._shape[0]))

    def item(self, *args):
        if not args:
            return self._data[0]
        if len(args) == 1 and isinstance(args[0], int):
            return self._data[args[0]]
        return self._data[self._flat_index(args)]

    # ---- arithmetic
    def __add__(self, o):
        if _OP is not None:
            r = _OP(0, self, o, False)
            if r is not None:
                return r
        return _binop(self, o, lambda a, b: a + b, op_code=0)
    def __radd__(self, o):
        if _OP is not None:
            r = _OP(0, self, o, True)
            if r is not None:
                return r
        return _binop(o, self, lambda a, b: a + b, op_code=0)
    def __sub__(self, o):
        if _OP is not None:
            r = _OP(1, self, o, False)
            if r is not None:
                return r
        return _binop(self, o, lambda a, b: a - b, op_code=1)
    def __rsub__(self, o):
        if _OP is not None:
            r = _OP(1, self, o, True)
            if r is not None:
                return r
        return _binop(o, self, lambda a, b: a - b, op_code=1)
    def __mul__(self, o):
        if _OP is not None:
            r = _OP(2, self, o, False)
            if r is not None:
                return r
        return _binop(self, o, lambda a, b: a * b, op_code=2)
    def __rmul__(self, o):
        if _OP is not None:
            r = _OP(2, self, o, True)
            if r is not None:
                return r
        return _binop(o, self, lambda a, b: a * b, op_code=2)
    def __truediv__(self, o):
        if _OP is not None:
            r = _OP(3, self, o, False)
            if r is not None:
                return r
        return _binop(self, o, _div, force_float=True, op_code=3)
    def __rtruediv__(self, o):
        if _OP is not None:
            r = _OP(3, self, o, True)
            if r is not None:
                return r
        return _binop(o, self, _div, force_float=True, op_code=3)
    def __floordiv__(self, o): return _binop(self, o, _floordiv)
    def __rfloordiv__(self, o): return _binop(o, self, _floordiv)
    def __mod__(self, o): return _binop(self, o, _mod)
    def __rmod__(self, o): return _binop(o, self, _mod)
    def __pow__(self, o): return _binop(self, o, lambda a, b: a ** b)
    def __neg__(self): return _unop(self, lambda a: -a)
    def __abs__(self): return _unop(self, _b.abs)
    def __matmul__(self, o): return dot(self, o)

    def __iadd__(self, o): r = self + o; self._data = r._data; self._dtype = r._dtype; return self
    def __isub__(self, o): r = self - o; self._data = r._data; self._dtype = r._dtype; return self
    def __imul__(self, o): r = self * o; self._data = r._data; self._dtype = r._dtype; return self
    def __itruediv__(self, o): r = self / o; self._data = r._data; self._dtype = r._dtype; return self

    # ---- comparisons -> bool arrays
    def __eq__(self, o): return _binop(self, o, lambda a, b: a == b, out_dtype="bool")
    def __ne__(self, o): return _binop(self, o, lambda a, b: a != b, out_dtype="bool")
    def __lt__(self, o): return _binop(self, o, lambda a, b: a < b, out_dtype="bool")
    def __le__(self, o): return _binop(self, o, lambda a, b: a <= b, out_dtype="bool")
    def __gt__(self, o): return _binop(self, o, lambda a, b: a > b, out_dtype="bool")
    def __ge__(self, o): return _binop(self, o, lambda a, b: a >= b, out_dtype="bool")
    def __invert__(self): return _unop(self, lambda a: 0 if a else 1, out_dtype="bool")
    def __and__(self, o): return _binop(self, o, lambda a, b: 1 if (a and b) else 0, out_dtype="bool")
    def __or__(self, o): return _binop(self, o, lambda a, b: 1 if (a or b) else 0, out_dtype="bool")

    def __bool__(self):
        if self.size == 1:
            return bool(self._data[0])
        raise ValueError("truth value of an array with more than one element is ambiguous")

    def __float__(self):
        return float(self._data[0])
    def __int__(self):
        return int(self._data[0])

    # ---- reductions as methods (delegate to module functions)
    def sum(self, axis=None): return sum(self, axis)
    def mean(self, axis=None): return mean(self, axis)
    def max(self, axis=None): return amax(self, axis)
    def min(self, axis=None): return amin(self, axis)
    def argmax(self, axis=None): return argmax(self, axis)
    def argmin(self, axis=None): return argmin(self, axis)
    def std(self, axis=None): return std(self, axis)
    def prod(self, axis=None): return prod(self, axis)
    def clip(self, lo, hi): return clip(self, lo, hi)
    def dot(self, o): return dot(self, o)
    def fill(self, v):
        c = _DT[self._dtype][1] if self._dtype != "complex128" else complex
        for i in range(len(self._data)):
            self._data[i] = c(v)

    def release(self):
        """Return this array's buffer to the ring for reuse (only for pooled float64 arrays)."""
        if self.__dict__.get("_pooled") and self._dtype == "float64":
            _give(self._data); self._pooled = False

    def __repr__(self):
        return "array(%s)" % (self.tolist(),)
    def __str__(self):
        return str(self.tolist())


# ------------------------------------------------------------------ helpers
if _umnp is not None and hasattr(_umnp, "op"):
    _umnp.setup(ndarray, _array.array("d", [0.0]))
    _OP = _umnp.op
    if hasattr(_umnp, "dunder"):   # 2026-12-21: + - * / enter C directly; the Python method stays as the way for other operands
        for _nm, _code in (("add", 0), ("sub", 1), ("mul", 2), ("truediv", 3)):
            for _r in (False, True):
                _k = "__%s%s__" % ("r" if _r else "", _nm)
                setattr(ndarray, _k, _umnp.dunder(_code, _r, getattr(ndarray, _k)))

def _copy_buf(data, dn):
    if dn == "complex128":
        return list(data)
    return _array.array(_DT[dn][0], data)


def _from_flat(flat, shape, dn):
    if shape is None:
        shape = (len(flat),)
    out = ndarray(shape, dn)
    if dn == "complex128":
        out._data = [complex(v) for v in flat]
    else:
        c = _DT[dn][1]
        out._data = _array.array(_DT[dn][0], [c(v) for v in flat])
    return out


def _ndindex(shape):
    if not shape:
        yield ()
        return
    idx = [0] * len(shape)
    total = _prod(shape)
    for _ in range(total):
        yield tuple(idx)
        for k in range(len(shape) - 1, -1, -1):
            idx[k] += 1
            if idx[k] < shape[k]:
                break
            idx[k] = 0


def _bisect_right(a, x):
    lo = 0; hi = len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _bisect_left(a, x):
    lo = 0; hi = len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _slice_indices(sl, n):
    """slice.indices(n) done by hand - MicroPython slice has start/stop/step but no .indices() method."""
    step = 1 if sl.step is None else sl.step
    if step > 0:
        start = 0 if sl.start is None else (sl.start + n if sl.start < 0 else sl.start)
        stop = n if sl.stop is None else (sl.stop + n if sl.stop < 0 else sl.stop)
        start = 0 if start < 0 else (n if start > n else start)
        stop = 0 if stop < 0 else (n if stop > n else stop)
    else:
        start = n - 1 if sl.start is None else (sl.start + n if sl.start < 0 else sl.start)
        stop = -1 if sl.stop is None else (sl.stop + n if sl.stop < 0 else sl.stop)
        start = -1 if start < -1 else (n - 1 if start > n - 1 else start)
        stop = -1 if stop < -1 else (n - 1 if stop > n - 1 else stop)
    return start, stop, step


def _to_nested(data, shape, off, strides):
    if len(shape) == 0:
        return data[off]
    if len(shape) == 1:
        return [data[off + i * strides[0]] for i in range(shape[0])]
    return [_to_nested(data, shape[1:], off + i * strides[0], strides[1:]) for i in range(shape[0])]


def _infer(seq):
    """shape and flat values of a nested python sequence."""
    shape = []
    s = seq
    while isinstance(s, (list, tuple)):
        shape.append(len(s))
        s = s[0] if len(s) else 0
    flat = []
    def walk(x, d):
        if d == len(shape):
            flat.append(x)
        else:
            for e_ in x:
                walk(e_, d + 1)
    walk(seq, 0)
    return tuple(shape), flat


def _result_dtype(a, b):
    an = a._dtype if isinstance(a, ndarray) else ("complex128" if isinstance(a, complex) else ("float64" if isinstance(a, float) else "int64"))
    bn = b._dtype if isinstance(b, ndarray) else ("complex128" if isinstance(b, complex) else ("float64" if isinstance(b, float) else "int64"))
    if an == "complex128" or bn == "complex128":
        return "complex128"
    af = an == "bool" or _DT[an][2]
    bf = bn == "bool" or _DT[bn][2]
    if _DT.get(an, ("", 0, True))[2] or _DT.get(bn, ("", 0, True))[2]:
        return "float64"
    return "int64"


def _broadcast_shapes(s1, s2):
    r = _b.max(len(s1), len(s2))
    s1 = (1,) * (r - len(s1)) + tuple(s1)
    s2 = (1,) * (r - len(s2)) + tuple(s2)
    out = []
    for a, b in zip(s1, s2):
        if a == b or a == 1 or b == 1:
            out.append(_b.max(a, b))
        else:
            raise ValueError("operands could not be broadcast together %s %s" % (s1, s2))
    return tuple(out), s1, s2


def _binop(a, b, op, force_float=False, out_dtype=None, op_code=None):
    a_arr = isinstance(a, ndarray)
    b_arr = isinstance(b, ndarray)
    if not a_arr and not b_arr:
        return op(a, b)
    dn = out_dtype or _result_dtype(a, b)
    if force_float and dn not in ("float64", "complex128"):
        dn = "float64"
    # native float64 kernel when available (op_code is set only for +,-,*,/); else the Python loops below
    use_c = _umnp is not None and op_code is not None and dn == "float64"
    if a_arr and not b_arr:              # array (op) scalar
        out = ndarray(a._shape, dn); ad = a._data; od = out._data
        if use_c and a._dtype == "float64":
            _umnp.binop_scalar(op_code, ad, float(b), od, 0); return out
        for i in range(len(ad)):
            od[i] = op(ad[i], b)
        return out
    if b_arr and not a_arr:              # scalar (op) array
        out = ndarray(b._shape, dn); bd = b._data; od = out._data
        if use_c and b._dtype == "float64":
            _umnp.binop_scalar(op_code, bd, float(a), od, 1); return out
        for i in range(len(bd)):
            od[i] = op(a, bd[i])
        return out
    if a._shape == b._shape:             # same-shape arrays: both are C-contiguous, so flat order lines up
        out = ndarray(a._shape, dn); ad = a._data; bd = b._data; od = out._data
        if use_c and a._dtype == "float64" and b._dtype == "float64":
            _umnp.binop(op_code, ad, bd, od); return out
        for i in range(len(ad)):
            od[i] = op(ad[i], bd[i])
        return out
    # --- general broadcasting (unequal shapes only)
    shape, s1, s2 = _broadcast_shapes(a._shape, b._shape)
    out = ndarray(shape, dn)
    a1 = a.reshape(s1); b1 = b.reshape(s2)
    st_a = a1._strides(); st_b = b1._strides()
    for flat, idx in enumerate(_ndindex(shape)):
        ia = _b.sum((i if d1 > 1 else 0) * st for i, d1, st in zip(idx, s1, st_a))
        ib = _b.sum((i if d2 > 1 else 0) * st for i, d2, st in zip(idx, s2, st_b))
        out._data[flat] = op(a1._data[ia], b1._data[ib])
    return out


def _div(x, y):
    """True division the numpy way: x/0 -> +/-inf, 0/0 -> nan, instead of raising ZeroDivisionError."""
    try:
        return x / y
    except ZeroDivisionError:
        if isinstance(x, complex) or isinstance(y, complex):
            return complex(nan, nan)
        if x == 0:
            return nan
        return inf if x > 0 else -inf


def _floordiv(x, y):
    try:
        return x // y
    except ZeroDivisionError:
        if isinstance(x, float) or isinstance(y, float):   # float // 0 -> +/-inf or nan
            return nan if x == 0 else (inf if x > 0 else -inf)
        return 0                                            # numpy: integer // 0 -> 0


def _mod(x, y):
    try:
        return x % y
    except ZeroDivisionError:
        if isinstance(x, float) or isinstance(y, float):    # float % 0 -> nan
            return nan
        return 0                                            # numpy: integer % 0 -> 0


def _scalar_dtype(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, complex):
        return "complex128"
    if isinstance(v, float):
        return "float64"
    return "int64"


def _unop(a, op, out_dtype=None):
    dn = out_dtype or a._dtype
    out = ndarray(a._shape, dn)
    for i in range(len(a._data)):
        out._data[i] = op(a._data[i])
    return out


def _ufunc(name, fn, force_float=True):
    def f(x, *rest):
        if isinstance(x, ndarray):
            dn = "complex128" if x._dtype == "complex128" else ("float64" if force_float else x._dtype)
            out = ndarray(x._shape, dn)
            for i in range(len(x._data)):
                out._data[i] = fn(x._data[i])
            return out
        return fn(x)
    try:
        f.__name__ = name
    except (AttributeError, TypeError):
        pass  # MicroPython closures don't allow setting __name__
    return f


# ------------------------------------------------------------------ indexing
def _normkey(key, ndim):
    if not isinstance(key, tuple):
        key = (key,)
    # expand Ellipsis / None
    out = []
    for k in key:
        out.append(k)
    # fill trailing slices
    n_index = _b.sum(1 for k in out if not (k is None))
    while n_index < ndim:
        out.append(slice(None))
        n_index += 1
    return tuple(out)


def _getitem(a, key):
    # boolean mask of same shape -> 1d
    if isinstance(key, ndarray) and key._dtype == "bool":
        return _from_flat([a._data[i] for i, m in enumerate(key._data) if m], (_b.sum(key._data),), a._dtype)
    # fancy integer array
    if isinstance(key, ndarray) and _DT.get(key._dtype, ("", 0, True))[2] is False and a.ndim == 1:
        return _from_flat([a._data[int(i)] for i in key._data], key._shape, a._dtype)
    if isinstance(key, list) and a.ndim == 1:
        return _from_flat([a._data[int(i)] for i in key], (len(key),), a._dtype)
    key = _normkey(key, a.ndim)
    st = a._strides()
    # separate int and slice per axis
    out_shape = []
    ranges = []
    ax = 0
    for k in key:
        if k is None:
            out_shape.append(1); ranges.append([0]); continue
        if isinstance(k, slice):
            start, stop, step = _slice_indices(k, a._shape[ax])
            r = list(range(start, stop, step))
            out_shape.append(len(r)); ranges.append([(v, ax) for v in r]); ax += 1
        else:
            kk = int(k)
            if kk < 0:
                kk += a._shape[ax]
            ranges.append([(kk, ax)]); ax += 1  # int axis consumed, not in out_shape
    # build output
    axes_kept = []
    ci = 0
    for k in key:
        if k is None:
            axes_kept.append(("new",)); continue
        if isinstance(k, slice):
            axes_kept.append(("slice", ci)); ci += 1
        else:
            ci += 1
    if _b.all(not isinstance(k, slice) and k is not None for k in key) and len(out_shape) == 0:
        # pure integer index -> scalar or sub-array
        base = 0; ax = 0
        for k in key:
            kk = int(k)
            if kk < 0:
                kk += a._shape[ax]
            base += kk * st[ax]; ax += 1
        if ax == a.ndim:
            return a._data[base]
    # general: iterate
    sh = tuple(s for s in out_shape)
    out = ndarray(sh if sh else (1,), a._dtype)
    # compute per-axis index lists
    idx_lists = []
    ax = 0
    for k in key:
        if k is None:
            idx_lists.append([("new", 0)]); continue
        if isinstance(k, slice):
            start, stop, step = _slice_indices(k, a._shape[ax])
            idx_lists.append([("ax", v, ax) for v in range(start, stop, step)]); ax += 1
        else:
            kk = int(k)
            if kk < 0:
                kk += a._shape[ax]
            idx_lists.append([("fix", kk, ax)]); ax += 1
    # cartesian over the slice/new axes only (fixed axes have length 1)
    outpos = 0
    def rec(dim, base):
        nonlocal outpos
        if dim == len(idx_lists):
            out._data[outpos] = a._data[base]; outpos += 1
            return
        for item in idx_lists[dim]:
            if item[0] == "new":
                rec(dim + 1, base)
            else:
                _, v, axx = item
                rec(dim + 1, base + v * st[axx])
    rec(0, 0)
    if not sh:
        return out._data[0]
    out._shape = sh
    return out


def _setitem(a, key, value):
    c = (complex if a._dtype == "complex128" else _DT[a._dtype][1])
    # boolean mask
    if isinstance(key, ndarray) and key._dtype == "bool":
        if isinstance(value, ndarray):
            vi = iter(value._data)
            for i, m in enumerate(key._data):
                if m:
                    a._data[i] = c(next(vi))
        else:
            for i, m in enumerate(key._data):
                if m:
                    a._data[i] = c(value)
        return
    # fancy int list/array on 1d
    if a.ndim == 1 and isinstance(key, (list, ndarray)) and not isinstance(key, slice):
        ks = key._data if isinstance(key, ndarray) else key
        if _is_seq(value):
            vals = value._data if isinstance(value, ndarray) else value
            for j, i in enumerate(ks):
                a._data[int(i)] = c(vals[j])
        else:
            for i in ks:
                a._data[int(i)] = c(value)
        return
    key = _normkey(key, a.ndim)
    st = a._strides()
    idx_lists = []
    ax = 0
    for k in key:
        if k is None:
            continue
        if isinstance(k, slice):
            start, stop, step = _slice_indices(k, a._shape[ax])
            idx_lists.append([v for v in range(start, stop, step)]); ax += 1
        else:
            kk = int(k)
            if kk < 0:
                kk += a._shape[ax]
            idx_lists.append([kk]); ax += 1
    positions = []
    def rec(dim, base):
        if dim == len(idx_lists):
            positions.append(base); return
        for v in idx_lists[dim]:
            rec(dim + 1, base + v * st[dim])
    rec(0, 0)
    if _is_seq(value):
        vals = value._data if isinstance(value, ndarray) else _infer(value)[1]
        if len(vals) == 1:
            for p in positions:
                a._data[p] = c(vals[0])
        else:
            for p, v in zip(positions, vals):
                a._data[p] = c(v)
    else:
        for p in positions:
            a._data[p] = c(value)


# ------------------------------------------------------------------ constructors
def array(obj, dtype=None, copy=True):
    if isinstance(obj, ndarray):
        return obj.astype(dtype) if dtype is not None else (obj.copy() if copy else obj)
    if not isinstance(obj, (list, tuple)):
        dn = _dtype_name(dtype) if dtype is not None else _scalar_dtype(obj)
        return _from_flat([obj], (), dn)
    shape, flat = _infer(obj)
    if dtype is None:
        dn = "complex128" if _b.any(isinstance(v, complex) for v in flat) else ("float64" if _b.any(isinstance(v, float) for v in flat) else ("bool" if flat and _b.all(isinstance(v, bool) for v in flat) else "int64"))
    else:
        dn = _dtype_name(dtype)
    return _from_flat(flat, shape, dn)


def asarray(obj, dtype=None):
    if isinstance(obj, ndarray) and (dtype is None or _dtype_name(dtype) == obj._dtype):
        return obj
    return array(obj, dtype, copy=False)


def ascontiguousarray(obj, dtype=None):
    return asarray(obj, dtype).copy()
def asfarray(obj, dtype="float64"):
    return asarray(obj, dtype)
def copy(obj):
    return asarray(obj).copy()


def zeros(shape, dtype="float64"):
    return ndarray(shape, dtype)
def ones(shape, dtype="float64"):
    a = ndarray(shape, dtype); a.fill(1); return a
def empty(shape, dtype="float64"):
    return ndarray(shape, dtype)
def full(shape, fill, dtype=None):
    dn = _dtype_name(dtype) if dtype is not None else _scalar_dtype(fill)
    a = ndarray(shape, dn); a.fill(fill); return a
def zeros_like(a, dtype=None):
    return zeros(a._shape, dtype or a._dtype)
def ones_like(a, dtype=None):
    return ones(a._shape, dtype or a._dtype)
def empty_like(a, dtype=None):
    return empty(a._shape, dtype or a._dtype)
def full_like(a, fill, dtype=None):
    return full(a._shape, fill, dtype or a._dtype)


def arange(*args, **kw):
    dtype = kw.get("dtype")
    if len(args) == 1:
        start, stop, step = 0, args[0], 1
    elif len(args) == 2:
        start, stop, step = args[0], args[1], 1
    else:
        start, stop, step = args[0], args[1], args[2]
    vals = []
    if isinstance(step, float) or isinstance(start, float) or isinstance(stop, float):
        n = int(_math.ceil((stop - start) / step))
        vals = [start + i * step for i in range(_b.max(n, 0))]
        dn = _dtype_name(dtype) if dtype is not None else "float64"
    else:
        vals = list(range(start, stop, step))
        dn = _dtype_name(dtype) if dtype is not None else "int64"
    return _from_flat(vals, (len(vals),), dn)


def linspace(start, stop, num=50, endpoint=True, dtype=None):
    if num == 1:
        vals = [float(start)]
    else:
        div = (num - 1) if endpoint else num
        step = (stop - start) / div
        vals = [start + i * step for i in range(num)]
        if endpoint:
            vals[-1] = float(stop)
    return _from_flat(vals, (num,), _dtype_name(dtype) if dtype else "float64")


def geomspace(start, stop, num=50, endpoint=True, dtype=None):
    ls = linspace(_math.log(start), _math.log(stop), num, endpoint)
    return _from_flat([_math.exp(v) for v in ls._data], (num,), _dtype_name(dtype) if dtype else "float64")


def eye(n, m=None, k=0, dtype="float64"):
    m = n if m is None else m
    a = zeros((n, m), dtype)
    for i in range(n):
        j = i + k
        if 0 <= j < m:
            a._data[i * m + j] = _DT[a._dtype][1](1)
    return a
def identity(n, dtype="float64"):
    return eye(n, dtype=dtype)


def diag(v, k=0):
    v = asarray(v)
    if v.ndim == 1:
        n = v._shape[0] + _b.abs(k)
        a = zeros((n, n), v._dtype)
        for i in range(v._shape[0]):
            r = i if k >= 0 else i - k
            c = i + k if k >= 0 else i
            a._data[r * n + c] = v._data[i]
        return a
    n, m = v._shape
    out = [v._data[i * m + (i + k)] for i in range(_b.min(n, m)) if 0 <= i + k < m]
    return _from_flat(out, (len(out),), v._dtype)


def frombuffer(buf, dtype="float64", count=-1):
    dn = _dtype_name(dtype)
    a = _array.array(_DT[dn][0])
    a.frombytes(bytes(buf))
    if count > 0:
        a = a[:count]
    return ndarray((len(a),), dn, _data=a)
def fromiter(it, dtype="float64", count=-1):
    vals = list(it)
    if count > 0:
        vals = vals[:count]
    return _from_flat(vals, (len(vals),), _dtype_name(dtype))


# ------------------------------------------------------------------ ufuncs
exp = _ufunc("exp", _math.exp)
sqrt = _ufunc("sqrt", lambda x: _math.sqrt(x) if not isinstance(x, complex) and x >= 0 else (x ** 0.5))
sin = _ufunc("sin", _math.sin); cos = _ufunc("cos", _math.cos); tan = _ufunc("tan", _math.tan)
tanh = _ufunc("tanh", _math.tanh); sinh = _ufunc("sinh", _math.sinh); cosh = _ufunc("cosh", _math.cosh)
arctan = _ufunc("arctan", _math.atan); arcsin = _ufunc("arcsin", _math.asin); arccos = _ufunc("arccos", _math.acos)
log = _ufunc("log", _math.log); log2 = _ufunc("log2", _math.log2); log10 = _ufunc("log10", _math.log10)
log1p = _ufunc("log1p", _math.log1p); expm1 = _ufunc("expm1", _math.expm1)
floor = _ufunc("floor", lambda x: float(_math.floor(x))); ceil = _ufunc("ceil", lambda x: float(_math.ceil(x)))
radians = _ufunc("radians", _math.radians); degrees = _ufunc("degrees", _math.degrees)
sign = _ufunc("sign", lambda x: (x > 0) - (x < 0) if not isinstance(x, complex) else (x / _b.abs(x) if x else 0j), force_float=False)
square = _ufunc("square", lambda x: x * x, force_float=False)
isfinite = _ufunc("isfinite", lambda x: 1 if (isinstance(x, complex) or (not _math.isinf(x) and not _math.isnan(x))) else 0)
isnan = _ufunc("isnan", lambda x: 1 if (not isinstance(x, complex) and _math.isnan(x)) else 0)
isinf = _ufunc("isinf", lambda x: 1 if (not isinstance(x, complex) and _math.isinf(x)) else 0)
signbit = _ufunc("signbit", lambda x: 1 if _math.copysign(1, x) < 0 else 0)
sinc = _ufunc("sinc", lambda x: 1.0 if x == 0 else _math.sin(_math.pi * x) / (_math.pi * x))
nan_to_num = _ufunc("nan_to_num", lambda x: 0.0 if (not isinstance(x, complex) and (_math.isnan(x) or _math.isinf(x))) else x)


def rint(x):
    return _ufunc("rint", lambda v: float(_b.round(v)))(x)
def around(x, decimals=0):
    if isinstance(x, ndarray):
        f = (lambda v: _b.round(v, decimals)) if decimals else (lambda v: float(_b.round(v)))
        return _unop(x, f, out_dtype=x._dtype if _DT.get(x._dtype, ("", 0, True))[2] else x._dtype)
    return _b.round(x, decimals)
round_ = around
round = around  # noqa: A001 (numpy exposes np.round)
def absolute(x):
    if isinstance(x, ndarray):
        return _unop(x, _b.abs, out_dtype="float64" if x._dtype == "complex128" else x._dtype)
    return _b.abs(x)
abs = absolute  # noqa: A001 (numpy exposes np.abs)
def conj(x):
    if isinstance(x, ndarray):
        return _unop(x, lambda v: complex(v.real, -v.imag) if isinstance(v, complex) else v)
    return complex(x.real, -x.imag) if isinstance(x, complex) else x
conjugate = conj
def angle(x):
    if isinstance(x, ndarray):
        return _from_flat([_math.atan2(v.imag, v.real) if isinstance(v, complex) else (0.0 if v >= 0 else _math.pi) for v in x._data], x._shape, "float64")
    return _math.atan2(x.imag, x.real) if isinstance(x, complex) else (0.0 if x >= 0 else _math.pi)


def arctan2(y, x):
    return _binop(y, x, _math.atan2, force_float=True)
def hypot(a, b):
    return _binop(a, b, _math.hypot, force_float=True)
def maximum(a, b):
    return _binop(a, b, lambda x, y: x if x >= y else y)
def minimum(a, b):
    return _binop(a, b, lambda x, y: x if x <= y else y)
def add(a, b):
    return _binop(a, b, lambda x, y: x + y, op_code=0)
def subtract(a, b):
    return _binop(a, b, lambda x, y: x - y, op_code=1)
def multiply(a, b):
    return _binop(a, b, lambda x, y: x * y, op_code=2)
def divide(a, b):
    return _binop(a, b, _div, force_float=True, op_code=3)
true_divide = divide
def power(a, b):
    return _binop(a, b, lambda x, y: x ** y)
def mod(a, b):
    return _binop(a, b, _mod)
remainder = mod
def fmax(a, b):
    return maximum(a, b)
def fmin(a, b):
    return minimum(a, b)


# ------------------------------------------------------------------ reductions
def _axis_reduce(a, axis, fn, out_float=False):
    if axis is None:
        return fn(list(a._data))
    if axis < 0:
        axis += a.ndim
    sh = a._shape
    out_shape = tuple(s for i, s in enumerate(sh) if i != axis)
    out = ndarray(out_shape if out_shape else (1,), "float64" if out_float else a._dtype)
    st = a._strides()
    outpos = 0
    for oidx in _ndindex(out_shape):
        col = []
        for j in range(sh[axis]):
            full_idx = list(oidx[:axis]) + [j] + list(oidx[axis:])
            col.append(a._data[_b.sum(ix * s for ix, s in zip(full_idx, st))])
        out._data[outpos] = fn(col); outpos += 1
    if not out_shape:
        return out._data[0]
    return out


def sum(a, axis=None):
    a = asarray(a)
    import builtins
    if axis is None and _umnp is not None and a._dtype == "float64":
        return _umnp.fsum(a._data)
    return _axis_reduce(a, axis, builtins.sum)
def prod(a, axis=None):
    a = asarray(a)
    return _axis_reduce(a, axis, _prod)
def mean(a, axis=None):
    a = asarray(a)
    import builtins
    return _axis_reduce(a, axis, lambda c: builtins.sum(c) / len(c), out_float=True)
def amax(a, axis=None):
    a = asarray(a)
    import builtins
    return _axis_reduce(a, axis, builtins.max)
def amin(a, axis=None):
    a = asarray(a)
    import builtins
    return _axis_reduce(a, axis, builtins.min)
max = amax; min = amin
def ptp(a, axis=None):
    import builtins
    a = asarray(a)
    return _axis_reduce(a, axis, lambda c: builtins.max(c) - builtins.min(c))
def var(a, axis=None):
    import builtins
    a = asarray(a)
    def v(c):
        m = builtins.sum(c) / len(c)
        return builtins.sum((x - m) ** 2 for x in c) / len(c)
    return _axis_reduce(a, axis, v, out_float=True)
def std(a, axis=None):
    r = var(a, axis)
    if isinstance(r, ndarray):
        return _unop(r, _math.sqrt)
    return _math.sqrt(r)
def median(a, axis=None):
    def med(c):
        s = sorted(c); n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return _axis_reduce(asarray(a), axis, med, out_float=True)
def nanmedian(a, axis=None):
    def med(c):
        c = [x for x in c if not (isinstance(x, float) and _math.isnan(x))]
        if not c:
            return nan
        s = sorted(c); n = len(s)
        return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return _axis_reduce(asarray(a), axis, med, out_float=True)
def percentile(a, q, axis=None):
    def pct(c):
        s = sorted(c); n = len(s)
        if n == 1:
            return s[0]
        pos = (q / 100.0) * (n - 1); lo = int(_math.floor(pos)); hi = int(_math.ceil(pos))
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)
    return _axis_reduce(asarray(a), axis, pct, out_float=True)
quantile = lambda a, q, axis=None: percentile(a, q * 100, axis)
def nanstd(a, axis=None):
    import builtins
    a = asarray(a)
    def v(c):
        c = [x for x in c if not (isinstance(x, float) and _math.isnan(x))]
        if not c:
            return nan
        m = builtins.sum(c) / len(c)
        return _math.sqrt(builtins.sum((x - m) ** 2 for x in c) / len(c))
    return _axis_reduce(a, axis, v, out_float=True)


def argmax(a, axis=None):
    a = asarray(a)
    if axis is None:
        best = 0
        for i in range(1, len(a._data)):
            if a._data[i] > a._data[best]:
                best = i
        return best
    return _axis_reduce(a, axis, lambda c: c.index(__import__("builtins").max(c)))
def argmin(a, axis=None):
    a = asarray(a)
    if axis is None:
        best = 0
        for i in range(1, len(a._data)):
            if a._data[i] < a._data[best]:
                best = i
        return best
    return _axis_reduce(a, axis, lambda c: c.index(__import__("builtins").min(c)))


def any(a, axis=None):
    a = asarray(a)
    import builtins
    if axis is None:
        return bool(builtins.any(a._data))
    return _axis_reduce(a, axis, lambda c: 1 if builtins.any(c) else 0)
def all(a, axis=None):
    a = asarray(a)
    import builtins
    if axis is None:
        return bool(builtins.all(a._data))
    return _axis_reduce(a, axis, lambda c: 1 if builtins.all(c) else 0)
def count_nonzero(a, axis=None):
    a = asarray(a)
    import builtins
    if axis is None:
        return builtins.sum(1 for v in a._data if v)
    return _axis_reduce(a, axis, lambda c: builtins.sum(1 for v in c if v))


def cumsum(a, axis=None):
    a = asarray(a)
    if axis is None or a.ndim == 1:
        out = []; s = 0
        for v in a._data:
            s += v; out.append(s)
        return _from_flat(out, (len(out),), "float64" if _DT[a._dtype][2] else a._dtype)
    raise NotImplementedError("cumsum axis on nd not yet")
def diff(a, n=1, axis=-1):
    a = asarray(a)
    for _ in range(n):
        if a.ndim == 1:
            a = _from_flat([a._data[i + 1] - a._data[i] for i in range(len(a._data) - 1)], (len(a._data) - 1,), a._dtype)
        else:
            raise NotImplementedError("diff nd axis")
    return a
def gradient(a):
    a = asarray(a); d = a._data; n = len(d)
    out = [0.0] * n
    for i in range(n):
        if i == 0:
            out[i] = d[1] - d[0]
        elif i == n - 1:
            out[i] = d[-1] - d[-2]
        else:
            out[i] = (d[i + 1] - d[i - 1]) / 2.0
    return _from_flat(out, a._shape, "float64")


# ------------------------------------------------------------------ selection / shaping
def where(cond, x=None, y=None):
    cond = asarray(cond)
    if x is None and y is None:
        return nonzero(cond)
    xi = asarray(x) if _is_seq(x) else x
    yi = asarray(y) if _is_seq(y) else y
    shape = cond._shape
    out = None
    flat = []
    for i in range(len(cond._data)):
        xv = xi._data[i] if isinstance(xi, ndarray) else xi
        yv = yi._data[i] if isinstance(yi, ndarray) else yi
        flat.append(xv if cond._data[i] else yv)
    dn = _result_dtype(xi if isinstance(xi, ndarray) else x, yi if isinstance(yi, ndarray) else y)
    return _from_flat(flat, shape, dn)


def clip(a, lo, hi):
    a = asarray(a)
    def f(v):
        if lo is not None and v < lo:
            return lo
        if hi is not None and v > hi:
            return hi
        return v
    return _unop(a, f)


def nonzero(a):
    a = asarray(a)
    if a.ndim == 1:
        return (_from_flat([i for i, v in enumerate(a._data) if v], None, "int64"),)
    st = a._strides()
    coords = [[] for _ in range(a.ndim)]
    for flat, idx in enumerate(_ndindex(a._shape)):
        if a._data[flat]:
            for d in range(a.ndim):
                coords[d].append(idx[d])
    return tuple(_from_flat(c, (len(c),), "int64") for c in coords)
def flatnonzero(a):
    a = asarray(a)
    return _from_flat([i for i, v in enumerate(a._data) if v], None, "int64")


def _flat1d(a):
    a = asarray(a)
    out = ndarray((len(a._data),), a._dtype, _data=_copy_buf(a._data, a._dtype))
    return out


def concatenate(seq, axis=0):
    seq = [asarray(s) for s in seq]
    if seq[0].ndim == 1 or axis is None:
        flat = []
        for s in seq:
            flat.extend(s._data)
        return _from_flat(flat, (len(flat),), seq[0]._dtype)
    # nd along axis
    base = list(seq[0]._shape)
    total = __import__("builtins").sum(s._shape[axis] for s in seq)
    base[axis] = total
    out = ndarray(tuple(base), seq[0]._dtype)
    st = out._strides()
    off = 0
    for s in seq:
        sst = s._strides()
        for flat, idx in enumerate(_ndindex(s._shape)):
            oidx = list(idx); oidx[axis] += off
            out._data[__import__("builtins").sum(a * b for a, b in zip(oidx, st))] = s._data[flat]
        off += s._shape[axis]
    return out


def stack(seq, axis=0):
    seq = [asarray(s) for s in seq]
    sh = seq[0]._shape
    new_shape = list(sh); new_shape.insert(axis, len(seq))
    out = ndarray(tuple(new_shape), seq[0]._dtype)
    st = out._strides()
    for k, s in enumerate(seq):
        for flat, idx in enumerate(_ndindex(sh)):
            oidx = list(idx); oidx.insert(axis, k)
            out._data[__import__("builtins").sum(a * b for a, b in zip(oidx, st))] = s._data[flat]
    return out
def vstack(seq):
    seq = [atleast_2d(asarray(s)) for s in seq]
    return concatenate(seq, 0)
def hstack(seq):
    seq = [asarray(s) for s in seq]
    if seq[0].ndim == 1:
        return concatenate(seq, 0)
    return concatenate(seq, 1)
def column_stack(seq):
    cols = []
    for s in seq:
        s = asarray(s)
        cols.append(s.reshape(s._shape[0], 1) if s.ndim == 1 else s)
    return concatenate(cols, 1)
def atleast_1d(a):
    a = asarray(a)
    return a.reshape(1) if a.ndim == 0 else a
def atleast_2d(a):
    a = asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(1, a._shape[0])
    return a


def repeat(a, n, axis=None):
    a = asarray(a)
    if axis is None:
        flat = []
        reps = n if isinstance(n, (list, ndarray)) else None
        for i, v in enumerate(a._data):
            k = (reps[i] if reps is not None else n)
            flat.extend([v] * int(k))
        return _from_flat(flat, (len(flat),), a._dtype)
    raise NotImplementedError("repeat axis")
def tile(a, reps):
    a = asarray(a)
    if isinstance(reps, int) and a.ndim == 1:
        return _from_flat(list(a._data) * reps, (len(a._data) * reps,), a._dtype)
    raise NotImplementedError("tile nd")
def roll(a, shift, axis=None):
    a = asarray(a)
    d = list(a._data); n = len(d)
    shift = shift % n if n else 0
    rolled = d[-shift:] + d[:-shift] if shift else d
    return _from_flat(rolled, a._shape, a._dtype)
def flip(a):
    a = asarray(a)
    return _from_flat(list(a._data)[::-1], a._shape, a._dtype)
def pad(a, width, mode="constant", constant_values=0):
    a = asarray(a)
    if a.ndim != 1:
        raise NotImplementedError("pad nd")
    if isinstance(width, int):
        lo = hi = width
    else:
        lo, hi = width
    cv = constant_values
    return _from_flat([cv] * lo + list(a._data) + [cv] * hi, None, a._dtype)


def sort(a):
    a = asarray(a)
    return _from_flat(sorted(a._data), a._shape, a._dtype)
def argsort(a):
    a = asarray(a)
    order = sorted(range(len(a._data)), key=lambda i: a._data[i])
    return _from_flat(order, (len(order),), "int64")
def lexsort(keys):
    keys = [asarray(k)._data for k in keys]
    n = len(keys[0])
    order = sorted(range(n), key=lambda i: tuple(keys[k][i] for k in range(len(keys) - 1, -1, -1)))
    return _from_flat(order, (n,), "int64")
def unique(a, return_counts=False):
    a = asarray(a)
    seen = {}
    for v in a._data:
        seen[v] = seen.get(v, 0) + 1
    ks = sorted(seen)
    u = _from_flat(ks, (len(ks),), a._dtype)
    if return_counts:
        return u, _from_flat([seen[k] for k in ks], (len(ks),), "int64")
    return u
def bincount(a, minlength=0):
    a = asarray(a)
    m = (__import__("builtins").max(a._data) + 1) if len(a._data) else 0
    m = __import__("builtins").max(m, minlength)
    out = [0] * m
    for v in a._data:
        out[int(v)] += 1
    return _from_flat(out, (m,), "int64")
def searchsorted(a, v, side="left"):
    a = asarray(a)
    f = _bisect_left if side == "left" else _bisect_right
    data = list(a._data)
    if _is_seq(v):
        return _from_flat([f(data, x) for x in asarray(v)._data], None, "int64")
    return f(data, v)
def isin(a, test):
    a = asarray(a); s = set(asarray(test)._data)
    return _from_flat([1 if v in s else 0 for v in a._data], a._shape, "bool")
def take(a, idx, axis=None):
    a = asarray(a)
    idx = asarray(idx)
    return _from_flat([a._data[int(i)] for i in idx._data], idx._shape, a._dtype)


def dot(a, b):
    if (_OP is not None and a.__class__ is ndarray and b.__class__ is ndarray and a._dtype == "float64" and b._dtype == "float64"
            and len(a._shape) == 1 and a._shape == b._shape):   # two float64 vectors: straight to his kernel (2026-12-20)
        return _umnp.dot(a._data, b._data)
    a = asarray(a); b = asarray(b)
    import builtins
    if a.ndim == 1 and b.ndim == 1:
        if _umnp is not None and a._dtype == "float64" and b._dtype == "float64" and hasattr(_umnp, "dot"):
            return _umnp.dot(a._data, b._data)
        return builtins.sum(x * y for x, y in zip(a._data, b._data))
    if a.ndim == 2 and b.ndim == 1:
        n, m = a._shape
        if b._shape[0] != m:
            raise ValueError("dot: inner dimensions do not match (%d vs %d)" % (m, b._shape[0]))
        if _umnp is not None and a._dtype == "float64" and b._dtype == "float64":
            out = ndarray((n,), "float64"); _umnp.matvec(a._data, b._data, out._data, n, m); return out
        return _from_flat([builtins.sum(a._data[i * m + k] * b._data[k] for k in range(m)) for i in range(n)], (n,), "float64")
    if a.ndim == 1 and b.ndim == 2:
        m, p = b._shape
        return _from_flat([builtins.sum(a._data[k] * b._data[k * p + j] for k in range(m)) for j in range(p)], (p,), "float64")
    n, m = a._shape; m2, p = b._shape
    if m != m2:
        raise ValueError("dot: inner dimensions do not match (%d vs %d)" % (m, m2))
    out = ndarray((n, p), "float64")
    if _umnp is not None and a._dtype == "float64" and b._dtype == "float64":
        _umnp.matmul(a._data, b._data, out._data, n, m, p); return out
    for i in range(n):
        for j in range(p):
            out._data[i * p + j] = builtins.sum(a._data[i * m + k] * b._data[k * p + j] for k in range(m))
    return out
def vdot(a, b):
    a = asarray(a); b = asarray(b)
    import builtins
    return builtins.sum((complex(x.real, -x.imag) if isinstance(x, complex) else x) * y for x, y in zip(a._data, b._data))
def outer(a, b):
    a = asarray(a); b = asarray(b)
    n = len(a._data); m = len(b._data)
    out = ndarray((n, m), "float64")
    for i in range(n):
        for j in range(m):
            out._data[i * m + j] = a._data[i] * b._data[j]
    return out


def allclose(a, b, rtol=1e-5, atol=1e-8):
    a = asarray(a); b = asarray(b)
    for x, y in zip(a._data, b._data):
        if _b.abs(x - y) > atol + rtol * _b.abs(y):
            return False
    return len(a._data) == len(b._data)
def isclose(a, b, rtol=1e-5, atol=1e-8):
    return _binop(a, b, lambda x, y: 1 if _b.abs(x - y) <= atol + rtol * _b.abs(y) else 0, out_dtype="bool")
def array_equal(a, b):
    a = asarray(a); b = asarray(b)
    return a._shape == b._shape and list(a._data) == list(b._data)


def interp(x, xp, fp):
    xp = asarray(xp)._data; fp = asarray(fp)._data
    def one(xv):
        if xv <= xp[0]:
            return fp[0]
        if xv >= xp[-1]:
            return fp[-1]
        i = _bisect_right(list(xp), xv) - 1
        t = (xv - xp[i]) / (xp[i + 1] - xp[i])
        return fp[i] + t * (fp[i + 1] - fp[i])
    if _is_seq(x):
        xa = asarray(x)
        return _from_flat([one(v) for v in xa._data], xa._shape, "float64")
    return one(x)


def convolve(a, v, mode="full"):
    a = asarray(a)._data; v = asarray(v)._data
    n, m = len(a), len(v)
    full_out = [0.0] * (n + m - 1)
    for i in range(n):
        for j in range(m):
            full_out[i + j] += a[i] * v[j]
    if mode == "full":
        out = full_out
    elif mode == "same":
        start = (m - 1) // 2
        out = full_out[start:start + n]
    else:  # valid
        out = full_out[m - 1:n]
    return _from_flat(out, (len(out),), "float64")


def polyfit(x, y, deg):
    # least squares via normal equations on the Vandermonde matrix
    x = asarray(x)._data; y = asarray(y)._data
    import builtins
    A = [[xi ** (deg - j) for j in range(deg + 1)] for xi in x]
    # A^T A  and  A^T y
    cols = deg + 1
    ATA = [[builtins.sum(A[r][i] * A[r][j] for r in range(len(x))) for j in range(cols)] for i in range(cols)]
    ATy = [builtins.sum(A[r][i] * y[r] for r in range(len(x))) for i in range(cols)]
    coef = _solve_dense(ATA, ATy)
    return _from_flat(coef, (cols,), "float64")
def polyval(p, x):
    p = asarray(p)._data
    def one(xv):
        r = 0.0
        for c in p:
            r = r * xv + c
        return r
    if _is_seq(x):
        xa = asarray(x)
        return _from_flat([one(v) for v in xa._data], xa._shape, "float64")
    return one(x)


def _solve_dense(A, b):
    # Gaussian elimination with partial pivoting; A is list-of-lists, b is list
    n = len(A)
    M = [list(row) + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = __import__("builtins").max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if M[col][col] == 0:
            continue
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] if M[i][i] else 0.0 for i in range(n)]


def meshgrid(x, y):
    x = asarray(x); y = asarray(y)
    nx = len(x._data); ny = len(y._data)
    X = ndarray((ny, nx), "float64"); Y = ndarray((ny, nx), "float64")
    for i in range(ny):
        for j in range(nx):
            X._data[i * nx + j] = x._data[j]; Y._data[i * nx + j] = y._data[i]
    return X, Y


def errstate(**kw):
    class _E:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    return _E()
def seterr(**kw):
    return {}


def fma(a, b, c, out=None):
    """Fused multiply-add: a*b + c in ONE pass, no temporaries. With out= it writes into an existing
    (pooled) buffer and allocates nothing - the path that beats numpy as written."""
    a = asarray(a); b = asarray(b); c = asarray(c)
    if out is None:
        out = ndarray(a._shape, "float64")
    if _umnp is not None and a._dtype == "float64" and b._dtype == "float64" and c._dtype == "float64" and out._dtype == "float64" and a._shape == b._shape == c._shape == out._shape:
        _umnp.fma(a._data, b._data, c._data, out._data); return out
    r = a * b + c
    if out is not None and out._dtype == "float64":
        for i in range(len(out._data)):
            out._data[i] = r._data[i]
        return out
    return r


def axpby(sa, a, sb, b):
    """Fused scaled add: sa*a + sb*b in one pass. Falls back without the kernel."""
    a = asarray(a); b = asarray(b)
    if _umnp is not None and a._dtype == "float64" and b._dtype == "float64" and a._shape == b._shape:
        out = ndarray(a._shape, "float64"); _umnp.axpby(float(sa), a._data, float(sb), b._data, out._data); return out
    return sa * a + sb * b


# the rest of the top-level surface
from ._extra import *    # noqa: E402,F401,F403

# submodules
from . import fft        # noqa: E402
from . import linalg     # noqa: E402
from . import random     # noqa: E402


# ---- safety net: a numpy name she reaches for that is not built yet names itself clearly,
# instead of a bare AttributeError. The goal is that this never fires; when it does, it says
# exactly what to build. (Module __getattr__: CPython 3.7+; MicroPython falls back to normal lookup.)
_NOT_YET = {
    "einsum", "einsum_path", "tensordot", "kron", "cross", "vecdot", "vecmat", "matvec",
    "apply_along_axis", "apply_over_axes", "piecewise", "block", "broadcast_arrays",
    "histogram2d", "histogramdd", "histogram_bin_edges", "corrcoef", "nanpercentile",
    "nanquantile", "nancumprod", "partition", "argpartition", "sort_complex", "unique_all",
    "unique_counts", "unique_inverse", "unique_values", "packbits", "unpackbits", "unwrap",
    "real_if_close", "poly", "polydiv", "roots",
    "save", "load", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt",
    "fromstring", "fromfile", "fromregex", "memmap", "frompyfunc",
    "busday_count", "busday_offset", "is_busday", "datetime_as_string", "datetime_data",
    "mgrid", "ogrid", "r_", "c_", "ix_",
}


def __getattr__(name):
    if name in _NOT_YET:
        raise AttributeError(
            "micronumpy: numpy.%s is a known numpy function not built yet. "
            "It is on the list to build; add it to _extra.py. "
            "(This message means she reached for it — tell the architect which, so it gets built.)" % name)
    raise AttributeError("module 'micronumpy' has no attribute '%s' (not a numpy name I know)" % name)

