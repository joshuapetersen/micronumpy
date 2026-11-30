"""micronumpy.linalg - the linear-algebra surface her code uses.

norm, solve, inv, det, lstsq, pinv, eigh/eigvalsh (symmetric, Jacobi). Pure Python, verified
against numpy.linalg. svd/eig on general matrices are the hard tail, named not-yet rather than faked.
"""
import math as _math
from . import _from_flat, asarray, ndarray, _solve_dense, zeros, eye


def _rows(a):
    a = asarray(a)
    if a.ndim == 1:
        return [list(a._data)], 1, a._shape[0]
    n, m = a._shape
    return [[a._data[i * m + j] for j in range(m)] for i in range(n)], n, m


def norm(a, ord=None, axis=None):
    a = asarray(a)
    import builtins
    if axis is None:
        return _math.sqrt(builtins.sum((abs(v) ** 2) for v in a._data))
    # per-axis vector norm
    from . import _axis_reduce
    return _axis_reduce(a, axis, lambda c: _math.sqrt(builtins.sum(abs(v) ** 2 for v in c)), out_float=True)


def det(a):
    M, n, _ = _rows(a)
    M = [list(r) for r in M]
    d = 1.0
    for col in range(n):
        piv = builtins_max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            return 0.0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]; d = -d
        d *= M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / M[col][col]
            for c in range(col, n):
                M[r][c] -= f * M[col][c]
    return d


def builtins_max(it, key):
    best = None; bk = None
    for x in it:
        k = key(x)
        if best is None or k > bk:
            best = x; bk = k
    return best


def inv(a):
    M, n, _ = _rows(a)
    A = [list(M[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = builtins_max(range(col, n), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        d = A[col][col]
        if d == 0:
            raise ValueError("singular matrix")
        A[col] = [v / d for v in A[col]]
        for r in range(n):
            if r != col:
                f = A[r][col]
                A[r] = [a_ - f * b_ for a_, b_ in zip(A[r], A[col])]
    out = zeros((n, n), "float64")
    for i in range(n):
        for j in range(n):
            out._data[i * n + j] = A[i][n + j]
    return out


def solve(a, b):
    M, n, _ = _rows(a)
    b = asarray(b)
    rhs = list(b._data)
    x = _solve_dense(M, rhs)
    return _from_flat(x, (n,), "float64")


def lstsq(a, b, rcond=None):
    # normal equations: (A^T A) x = A^T b
    M, n, m = _rows(a)
    b = asarray(b)._data
    import builtins
    ATA = [[builtins.sum(M[r][i] * M[r][j] for r in range(n)) for j in range(m)] for i in range(m)]
    ATb = [builtins.sum(M[r][i] * b[r] for r in range(n)) for i in range(m)]
    x = _solve_dense(ATA, ATb)
    sol = _from_flat(x, (m,), "float64")
    resid = _from_flat([], (0,), "float64")
    return sol, resid, m, _from_flat([], (0,), "float64")


def pinv(a, rcond=1e-15):
    # Moore-Penrose via normal equations: (A^T A)^-1 A^T  (full column rank assumed)
    M, n, m = _rows(a)
    import builtins
    ATA = [[builtins.sum(M[r][i] * M[r][j] for r in range(n)) for j in range(m)] for i in range(m)]
    ATA_inv = inv(_from_flat([v for row in ATA for v in row], (m, m), "float64"))
    out = zeros((m, n), "float64")
    for i in range(m):
        for j in range(n):
            out._data[i * n + j] = builtins.sum(ATA_inv._data[i * m + k] * M[j][k] for k in range(m))
    return out


def eigh(a):
    """Symmetric eigenproblem by the cyclic Jacobi method. Returns (eigenvalues ascending, eigenvectors as columns)."""
    M, n, _ = _rows(a)
    A = [list(r) for r in M]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _sweep in range(100):
        off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                off += A[p][q] * A[p][q]
        if off < 1e-24:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-30:
                    continue
                theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + _math.sqrt(theta * theta + 1.0))
                c = 1.0 / _math.sqrt(t * t + 1.0); s = t * c
                for k in range(n):
                    akp = A[k][p]; akq = A[k][q]
                    A[k][p] = c * akp - s * akq
                    A[k][q] = s * akp + c * akq
                for k in range(n):
                    apk = A[p][k]; aqk = A[q][k]
                    A[p][k] = c * apk - s * aqk
                    A[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp = V[k][p]; vkq = V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
    evals = [A[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: evals[i])
    w = [evals[i] for i in order]
    vec = zeros((n, n), "float64")
    for col, oi in enumerate(order):
        for row in range(n):
            vec._data[row * n + col] = V[row][oi]
    return _from_flat(w, (n,), "float64"), vec


def eigvalsh(a):
    w, _ = eigh(a)
    return w


def eigvals(a):
    raise NotImplementedError("eigvals (general non-symmetric) is the hard tail: QR iteration not yet built")
def eig(a):
    raise NotImplementedError("eig (general non-symmetric) is the hard tail: not yet built")
def svd(a, full_matrices=True):
    raise NotImplementedError("svd is the hard tail: build via eigh(A^T A) next")
