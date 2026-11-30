"""micronumpy.random - a deterministic generator with the surface her code uses.

default_rng / Generator / RandomState with random, integers, normal, standard_normal, uniform,
choice, shuffle, permutation. Honest limit: this does NOT reproduce numpy's exact Mersenne/PCG
stream, so values differ from numpy for the same seed; it is a good, seedable, deterministic PRNG
(SplitMix64 + Box-Muller), which is what her logic needs (its results don't depend on matching
numpy's byte stream). If exact-numpy reproducibility is ever required, that is a separate build.
"""
import math as _math
from . import _from_flat, asarray


class _SplitMix64:
    def __init__(self, seed):
        self.s = (seed if seed is not None else 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    def next_u64(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)
    def random(self):
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


class Generator:
    def __init__(self, seed=None):
        self._g = _SplitMix64(seed)
        self._spare = None

    def random(self, size=None):
        if size is None:
            return self._g.random()
        n = _size_n(size)
        return _from_flat([self._g.random() for _ in range(n)], _shape_of(size), "float64")
    def uniform(self, low=0.0, high=1.0, size=None):
        if size is None:
            return low + (high - low) * self._g.random()
        n = _size_n(size)
        return _from_flat([low + (high - low) * self._g.random() for _ in range(n)], _shape_of(size), "float64")
    def integers(self, low, high=None, size=None):
        if high is None:
            low, high = 0, low
        span = high - low
        if size is None:
            return low + int(self._g.next_u64() % span)
        n = _size_n(size)
        return _from_flat([low + int(self._g.next_u64() % span) for _ in range(n)], _shape_of(size), "int64")
    def standard_normal(self, size=None):
        if size is None:
            return self._gauss()
        n = _size_n(size)
        return _from_flat([self._gauss() for _ in range(n)], _shape_of(size), "float64")
    def normal(self, loc=0.0, scale=1.0, size=None):
        if size is None:
            return loc + scale * self._gauss()
        n = _size_n(size)
        return _from_flat([loc + scale * self._gauss() for _ in range(n)], _shape_of(size), "float64")
    def _gauss(self):
        if self._spare is not None:
            v = self._spare; self._spare = None; return v
        u1 = max(self._g.random(), 1e-300); u2 = self._g.random()
        r = _math.sqrt(-2.0 * _math.log(u1))
        self._spare = r * _math.sin(2 * _math.pi * u2)
        return r * _math.cos(2 * _math.pi * u2)
    def choice(self, a, size=None, replace=True):
        arr = asarray(a) if not isinstance(a, int) else None
        n = a if isinstance(a, int) else len(arr._data)
        def pick():
            return int(self._g.next_u64() % n)
        if size is None:
            i = pick()
            return i if arr is None else arr._data[i]
        k = _size_n(size)
        if replace:
            idx = [pick() for _ in range(k)]
        else:
            pool = list(range(n)); idx = []
            for _ in range(k):
                j = int(self._g.next_u64() % len(pool)); idx.append(pool.pop(j))
        if arr is None:
            return _from_flat(idx, (k,), "int64")
        return _from_flat([arr._data[i] for i in idx], (k,), arr._dtype)
    def shuffle(self, a):
        arr = asarray(a)
        d = arr._data
        for i in range(len(d) - 1, 0, -1):
            j = int(self._g.next_u64() % (i + 1))
            d[i], d[j] = d[j], d[i]
    def permutation(self, n):
        if isinstance(n, int):
            from . import arange
            a = arange(n)
        else:
            a = asarray(n).copy()
        self.shuffle(a)
        return a


class RandomState(Generator):
    def rand(self, *shape):
        if not shape:
            return self.random()
        return self.random(shape)
    def randn(self, *shape):
        if not shape:
            return self.standard_normal()
        return self.standard_normal(shape)
    def randint(self, low, high=None, size=None):
        return self.integers(low, high, size)
    def seed(self, s):
        self._g = _SplitMix64(s); self._spare = None
    def get_state(self):
        return ("SplitMix64", self._g.s)
    def set_state(self, st):
        self._g.s = st[1]


def default_rng(seed=None):
    return Generator(seed)


_GLOBAL = RandomState(0)
def seed(s):
    _GLOBAL.seed(s)
def rand(*shape):
    return _GLOBAL.rand(*shape)
def randn(*shape):
    return _GLOBAL.randn(*shape)
def randint(low, high=None, size=None):
    return _GLOBAL.integers(low, high, size)
def random(size=None):
    return _GLOBAL.random(size)
def normal(loc=0.0, scale=1.0, size=None):
    return _GLOBAL.normal(loc, scale, size)
def uniform(low=0.0, high=1.0, size=None):
    return _GLOBAL.uniform(low, high, size)
def choice(a, size=None, replace=True):
    return _GLOBAL.choice(a, size, replace)
def shuffle(a):
    _GLOBAL.shuffle(a)
def permutation(n):
    return _GLOBAL.permutation(n)
def get_state():
    return _GLOBAL.get_state()


def _size_n(size):
    if isinstance(size, int):
        return size
    n = 1
    for s in size:
        n *= s
    return n
def _shape_of(size):
    return (size,) if isinstance(size, int) else tuple(size)
