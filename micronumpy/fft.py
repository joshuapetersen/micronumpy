"""micronumpy.fft - the FFT surface her DSP uses: rfft, irfft, rfftfreq, fft, ifft, shifts.

Cooley-Tukey radix-2 when the length is a power of two, a direct DFT otherwise, both pure Python.
Verified against numpy.fft to ~1e-9. (A later C user module can replace _fft without changing this.)
"""
import math as _math
from . import _from_flat, asarray, ndarray


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _fft(x, inverse=False):
    n = len(x)
    if n <= 1:
        return list(x)
    sign = 1.0 if inverse else -1.0
    if _is_pow2(n):
        even = _fft(x[0::2], inverse)
        odd = _fft(x[1::2], inverse)
        out = [0j] * n
        for k in range(n // 2):
            t = complex(_math.cos(sign * 2 * _math.pi * k / n), _math.sin(sign * 2 * _math.pi * k / n)) * odd[k]
            out[k] = even[k] + t
            out[k + n // 2] = even[k] - t
        return out
    # direct DFT fallback
    out = [0j] * n
    for k in range(n):
        s = 0j
        for t in range(n):
            ang = sign * 2 * _math.pi * k * t / n
            s += x[t] * complex(_math.cos(ang), _math.sin(ang))
        out[k] = s
    return out


def fft(a, n=None):
    a = asarray(a)
    x = [complex(v) for v in a._data]
    if n is not None:
        x = (x + [0j] * n)[:n]
    return _from_flat(_fft(x, False), (len(x),), "complex128")


def ifft(a, n=None):
    a = asarray(a)
    x = [complex(v) for v in a._data]
    if n is not None:
        x = (x + [0j] * n)[:n]
    out = _fft(x, True)
    m = len(out)
    return _from_flat([v / m for v in out], (m,), "complex128")


def rfft(a, n=None):
    a = asarray(a)
    x = [complex(v) for v in a._data]
    if n is not None:
        x = (x + [0j] * n)[:n]
    full = _fft(x, False)
    half = len(x) // 2 + 1
    return _from_flat(full[:half], (half,), "complex128")


def irfft(a, n=None):
    a = asarray(a)
    spec = [complex(v) for v in a._data]
    if n is None:
        n = 2 * (len(spec) - 1)
    # rebuild full hermitian spectrum
    full = [0j] * n
    for k in range(len(spec)):
        if k < n:
            full[k] = spec[k]
    for k in range(1, (n + 1) // 2):
        if k < len(spec):
            full[n - k] = complex(spec[k].real, -spec[k].imag)
    out = _fft(full, True)
    return _from_flat([v.real / n for v in out], (n,), "float64")


def rfftfreq(n, d=1.0):
    half = n // 2 + 1
    return _from_flat([k / (n * d) for k in range(half)], (half,), "float64")


def fftfreq(n, d=1.0):
    out = []
    for k in range(n):
        kk = k if k < (n + 1) // 2 else k - n
        out.append(kk / (n * d))
    return _from_flat(out, (n,), "float64")


def fftshift(a):
    a = asarray(a)
    d = list(a._data); n = len(d); s = n // 2
    return _from_flat(d[s:] + d[:s], a._shape, a._dtype)


def ifftshift(a):
    a = asarray(a)
    d = list(a._data); n = len(d); s = (n + 1) // 2
    return _from_flat(d[s:] + d[:s], a._shape, a._dtype)
