// umnp_cpy - Sarah's fused ring kernels as a CPython C extension. float64-only, length-checked, bounds-safe.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <stdlib.h>

// get a CONTIGUOUS float64 buffer; reject anything else (no silent reinterpret of float32/int).
static int gb(PyObject *o, Py_buffer *v, int w) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (w ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(o, v, flags) < 0) return -1;
    if (v->format == NULL || strcmp(v->format, "d") != 0) {   // "d" = float64
        PyBuffer_Release(v);
        PyErr_SetString(PyExc_TypeError, "umnp_cpy: float64 ('d') arrays only");
        return -1;
    }
    return 0;
}

static int same_len(Py_buffer *a, Py_buffer *b, Py_buffer *c) {
    if (a->len != b->len || a->len != c->len) {
        PyErr_SetString(PyExc_ValueError, "umnp_cpy: all arrays must have the same length");
        return 0;
    }
    return 1;
}

static PyObject *py_fma(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *co, *oo;
    if (!PyArg_ParseTuple(args, "OOOO", &ao, &bo, &co, &oo)) return NULL;
    Py_buffer a, b, c, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(co,&c,0)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return NULL; }
    int ok = (a.len == b.len && a.len == c.len && a.len == out.len);
    if (ok) {
        size_t n = out.len / sizeof(double);
        double *A = a.buf, *B = b.buf, *C = c.buf, *O = out.buf;
        for (size_t i = 0; i < n; i++) O[i] = A[i] * B[i] + C[i];
    } else {
        PyErr_SetString(PyExc_ValueError, "umnp_cpy.fma: a, b, c, out must have the same length");
    }
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}

#define RING_N 8
static double *g_ring[RING_N];
static Py_ssize_t g_ring_shape[RING_N];   // persistent shape for the returned float64 memoryview
static size_t g_ring_sz[RING_N];
static int g_ring_ptr;

static PyObject *py_fma_ring(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *co;
    if (!PyArg_ParseTuple(args, "OOO", &ao, &bo, &co)) return NULL;
    Py_buffer a, b, c;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(co,&c,0)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    if (!same_len(&a,&b,&c)) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return NULL; }
    size_t n = a.len / sizeof(double);
    int i = g_ring_ptr; g_ring_ptr = (g_ring_ptr + 1) % RING_N;
    if (g_ring_sz[i] != n) {
        free(g_ring[i]); g_ring[i] = (double *)malloc(n * 8); g_ring_sz[i] = g_ring[i] ? n : 0;
    }
    if (!g_ring[i]) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return PyErr_NoMemory(); }
    double *A = a.buf, *B = b.buf, *C = c.buf, *O = g_ring[i];
    for (size_t k = 0; k < n; k++) O[k] = A[k] * B[k] + C[k];
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c);
    // return a proper FLOAT64 memoryview (format 'd', itemsize 8), so np.asarray reads doubles, not bytes
    g_ring_shape[i] = (Py_ssize_t)n;
    Py_buffer pb;
    pb.buf = O; pb.obj = NULL; pb.len = (Py_ssize_t)(n * 8); pb.itemsize = 8; pb.readonly = 1;
    pb.ndim = 1; pb.format = "d"; pb.shape = &g_ring_shape[i]; pb.strides = NULL; pb.suboffsets = NULL; pb.internal = NULL;
    return PyMemoryView_FromBuffer(&pb);
}


// heavy fma (reps passes) WITHOUT releasing the GIL: two threads calling this serialize on the lock.
static PyObject *py_fma_heavy(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *co, *oo; long reps;
    if (!PyArg_ParseTuple(args, "OOOOl", &ao, &bo, &co, &oo, &reps)) return NULL;
    Py_buffer a, b, c, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(co,&c,0)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return NULL; }
    int ok = (a.len==b.len && a.len==c.len && a.len==out.len);
    if (ok) {
        size_t n = out.len/sizeof(double); double *A=a.buf,*B=b.buf,*C=c.buf,*O=out.buf;
        for (long r=0;r<reps;r++) for (size_t i=0;i<n;i++) O[i]=A[i]*B[i]+C[i];
    } else PyErr_SetString(PyExc_ValueError, "same length required");
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}

// same, but RELEASES the GIL during the compute: two threads run in parallel on two cores.
static PyObject *py_fma_heavy_nogil(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *co, *oo; long reps;
    if (!PyArg_ParseTuple(args, "OOOOl", &ao, &bo, &co, &oo, &reps)) return NULL;
    Py_buffer a, b, c, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(co,&c,0)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return NULL; }
    int ok = (a.len==b.len && a.len==c.len && a.len==out.len);
    if (ok) {
        size_t n = out.len/sizeof(double); double *A=a.buf,*B=b.buf,*C=c.buf,*O=out.buf;
        Py_BEGIN_ALLOW_THREADS
        for (long r=0;r<reps;r++) for (size_t i=0;i<n;i++) O[i]=A[i]*B[i]+C[i];
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "same length required");
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}


// GIL-released CONSUMER: reps passes of sum-of-squares over a buffer, returns the accumulator.
static PyObject *py_sumsq_heavy_nogil(PyObject *self, PyObject *args) {
    PyObject *bo; long reps;
    if (!PyArg_ParseTuple(args, "Ol", &bo, &reps)) return NULL;
    Py_buffer b;
    if (gb(bo,&b,0)) return NULL;
    size_t n = b.len/sizeof(double); double *B=b.buf; double acc=0.0;
    Py_BEGIN_ALLOW_THREADS
    for (long r=0;r<reps;r++) { double s=0.0; for (size_t i=0;i<n;i++) s+=B[i]*B[i]; acc+=s; }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);
    return PyFloat_FromDouble(acc);
}

// sum of squares with FOUR independent accumulators: no loop-carried chain, so the compiler can vectorize it.
static double sumsq4(const double *B, size_t lo, size_t hi) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; size_t i = lo;
    for (; i + 4 <= hi; i += 4) { s0 += B[i]*B[i]; s1 += B[i+1]*B[i+1]; s2 += B[i+2]*B[i+2]; s3 += B[i+3]*B[i+3]; }
    for (; i < hi; i++) s0 += B[i]*B[i];
    return (s0 + s1) + (s2 + s3);
}
static PyObject *py_sumsq4_nogil(PyObject *self, PyObject *args) {
    PyObject *bo;
    if (!PyArg_ParseTuple(args, "O", &bo)) return NULL;
    Py_buffer b;
    if (gb(bo,&b,0)) return NULL;
    size_t n = b.len/sizeof(double); double r;
    Py_BEGIN_ALLOW_THREADS
    r = sumsq4((const double *)b.buf, 0, n);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&b);
    return PyFloat_FromDouble(r);
}

// FUSED one pass: sum over [lo,hi) of (a*b+c)^2. The intermediate array is never written or re-read.
// GIL released; two threads can each take half the range on two cores.
static PyObject *py_fma_sumsq_nogil(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *co; Py_ssize_t lo, hi;
    if (!PyArg_ParseTuple(args, "OOOnn", &ao, &bo, &co, &lo, &hi)) return NULL;
    Py_buffer a, b, c;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(co,&c,0)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    if (!same_len(&a,&b,&c)) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c); return NULL; }
    Py_ssize_t n = a.len / (Py_ssize_t)sizeof(double);
    if (lo < 0 || hi > n || lo > hi) {
        PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c);
        PyErr_SetString(PyExc_IndexError, "umnp_cpy.fma_sumsq_nogil: need 0 <= lo <= hi <= len");
        return NULL;
    }
    const double *A = a.buf, *B = b.buf, *C = c.buf; double r;
    Py_BEGIN_ALLOW_THREADS
    {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; Py_ssize_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            double x0 = A[i]*B[i]+C[i], x1 = A[i+1]*B[i+1]+C[i+1], x2 = A[i+2]*B[i+2]+C[i+2], x3 = A[i+3]*B[i+3]+C[i+3];
            s0 += x0*x0; s1 += x1*x1; s2 += x2*x2; s3 += x3*x3;
        }
        for (; i < hi; i++) { double x = A[i]*B[i]+C[i]; s0 += x*x; }
        r = (s0 + s1) + (s2 + s3);
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&c);
    return PyFloat_FromDouble(r);
}


// ---- 2026-12-20, his order "the whole point of build it was to make it faster then nump": the MicroPython umnp API, in CPython,
// so micronumpy's arithmetic runs here instead of in Python loops. Each kernel is one pass and releases the GIL.
static inline double opf(int op, double x, double y) {
    switch (op) { case 0: return x + y; case 1: return x - y; case 2: return x * y; default: return x / y; }
}
static PyObject *py_binop(PyObject *self, PyObject *args) {
    int op; PyObject *ao, *bo, *oo;
    if (!PyArg_ParseTuple(args, "iOOO", &op, &ao, &bo, &oo)) return NULL;
    Py_buffer a, b, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    int ok = (a.len == b.len && a.len == out.len);
    if (ok) {
        Py_ssize_t n = out.len / 8; const double *A = a.buf, *B = b.buf; double *O = out.buf;
        Py_BEGIN_ALLOW_THREADS
        switch (op) {
            case 0: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] + B[i]; break;
            case 1: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] - B[i]; break;
            case 2: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] * B[i]; break;
            default: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] / B[i]; break;
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "umnp_cpy.binop: a, b, out must have the same length");
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}
static PyObject *py_binop_scalar(PyObject *self, PyObject *args) {
    int op, rev; double s; PyObject *ao, *oo;
    if (!PyArg_ParseTuple(args, "iOdOi", &op, &ao, &s, &oo, &rev)) return NULL;
    Py_buffer a, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); return NULL; }
    int ok = (a.len == out.len);
    if (ok) {
        Py_ssize_t n = out.len / 8; const double *A = a.buf; double *O = out.buf;
        Py_BEGIN_ALLOW_THREADS
        if (!rev) {
            switch (op) {
                case 0: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] + s; break;
                case 1: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] - s; break;
                case 2: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] * s; break;
                default: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] / s; break;
            }
        } else {
            for (Py_ssize_t i = 0; i < n; i++) O[i] = opf(op, s, A[i]);
        }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "umnp_cpy.binop_scalar: a, out must have the same length");
    PyBuffer_Release(&a); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}
static PyObject *py_axpby(PyObject *self, PyObject *args) {
    double sa, sb; PyObject *ao, *bo, *oo;
    if (!PyArg_ParseTuple(args, "dOdOO", &sa, &ao, &sb, &bo, &oo)) return NULL;
    Py_buffer a, b, out;
    if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    int ok = (a.len == b.len && a.len == out.len);
    if (ok) {
        Py_ssize_t n = out.len / 8; const double *A = a.buf, *B = b.buf; double *O = out.buf;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) O[i] = sa * A[i] + sb * B[i];
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "umnp_cpy.axpby: a, b, out must have the same length");
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}
// fsum: pairwise in blocks of 8 accumulators, the summation numpy uses, so totals agree with numpy's to rounding
static double psum(const double *a, Py_ssize_t n) {
    if (n <= 128) {
        double r[8] = {0,0,0,0,0,0,0,0}; Py_ssize_t i = 0;
        for (; i + 8 <= n; i += 8) { r[0]+=a[i]; r[1]+=a[i+1]; r[2]+=a[i+2]; r[3]+=a[i+3]; r[4]+=a[i+4]; r[5]+=a[i+5]; r[6]+=a[i+6]; r[7]+=a[i+7]; }
        double s = ((r[0]+r[1])+(r[2]+r[3])) + ((r[4]+r[5])+(r[6]+r[7]));
        for (; i < n; i++) s += a[i];
        return s;
    }
    Py_ssize_t h = (n / 2) & ~(Py_ssize_t)7;
    return psum(a, h) + psum(a + h, n - h);
}
// dot in AVX2: four vector accumulators of four doubles, fused multiply-add (2026-12-20: numpy's dot is vector code; a scalar loop lost to it)
#include <immintrin.h>
#include <intrin.h>
// AVX2 and FMA in the CPU and enabled by the OS, asked once; without them dot runs the plain four-accumulator loop
static int g_avx = -1;
static int have_avx2_fma(void) {
    if (g_avx >= 0) return g_avx;
    int r[4]; g_avx = 0;
    __cpuid(r, 0); int maxleaf = r[0];
    if (maxleaf >= 7) {
        __cpuid(r, 1);
        int fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
        if (fma && osx && avx && (_xgetbv(0) & 6) == 6) { __cpuidex(r, 7, 0); g_avx = (r[1] >> 5) & 1; }
    }
    return g_avx;
}
static double dot_plain(const double *A, const double *B, Py_ssize_t n) {
    double r0 = 0, r1 = 0, r2 = 0, r3 = 0, s; Py_ssize_t i = 0;
    for (; i + 4 <= n; i += 4) { r0 += A[i]*B[i]; r1 += A[i+1]*B[i+1]; r2 += A[i+2]*B[i+2]; r3 += A[i+3]*B[i+3]; }
    s = (r0 + r1) + (r2 + r3);
    for (; i < n; i++) s += A[i]*B[i];
    return s;
}
static double dot_avx(const double *A, const double *B, Py_ssize_t n) {
    if (!have_avx2_fma()) return dot_plain(A, B, n);
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    Py_ssize_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i), _mm256_loadu_pd(B + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 4), _mm256_loadu_pd(B + i + 4), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 8), _mm256_loadu_pd(B + i + 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(A + i + 12), _mm256_loadu_pd(B + i + 12), s3);
    }
    __m256d t = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    double v[4]; _mm256_storeu_pd(v, t);
    double s = (v[0] + v[1]) + (v[2] + v[3]);
    for (; i < n; i++) s += A[i] * B[i];
    return s;
}
static PyObject *py_matmul(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *oo; Py_ssize_t n, m, p;
    if (!PyArg_ParseTuple(args, "OOOnnn", &ao, &bo, &oo, &n, &m, &p)) return NULL;
    Py_buffer a, b, out; if (gb(ao,&a,0)) return NULL;
    if (gb(bo,&b,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&b); return NULL; }
    int ok = (a.len == n*m*8 && b.len == m*p*8 && out.len == n*p*8);
    if (ok) {
        const double *A = a.buf, *B = b.buf; double *O = out.buf;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n*p; i++) O[i] = 0.0;
        for (Py_ssize_t i = 0; i < n; i++)
            for (Py_ssize_t k = 0; k < m; k++) { double x = A[i*m+k]; const double *Bk = B + k*p; double *Oi = O + i*p; for (Py_ssize_t j = 0; j < p; j++) Oi[j] += x * Bk[j]; }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "umnp_cpy.matmul: sizes do not match n, m, p");
    PyBuffer_Release(&a); PyBuffer_Release(&b); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}
static PyObject *py_matvec(PyObject *self, PyObject *args) {
    PyObject *ao, *xo, *oo; Py_ssize_t n, m;
    if (!PyArg_ParseTuple(args, "OOOnn", &ao, &xo, &oo, &n, &m)) return NULL;
    Py_buffer a, x, out; if (gb(ao,&a,0)) return NULL;
    if (gb(xo,&x,0)) { PyBuffer_Release(&a); return NULL; }
    if (gb(oo,&out,1)) { PyBuffer_Release(&a); PyBuffer_Release(&x); return NULL; }
    int ok = (a.len == n*m*8 && x.len == m*8 && out.len == n*8);
    if (ok) {
        const double *A = a.buf, *X = x.buf; double *O = out.buf;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) { double s = 0; const double *Ai = A + i*m; for (Py_ssize_t k = 0; k < m; k++) s += Ai[k] * X[k]; O[i] = s; }
        Py_END_ALLOW_THREADS
    } else PyErr_SetString(PyExc_ValueError, "umnp_cpy.matvec: sizes do not match n, m");
    PyBuffer_Release(&a); PyBuffer_Release(&x); PyBuffer_Release(&out);
    return ok ? (Py_INCREF(Py_None), Py_None) : NULL;
}



// ---- 2026-12-20: micronumpy's answer made here, in one call: his ring of output buffers and the ndarray that holds one.
// The ring holds RING_SLOTS buffers per length. A buffer is free when the ring is its only holder (its reference count is 1): the
// array that used it, and every view of it, are gone. So nothing runs when an answer is dropped, and a loop of arithmetic reuses
// the same few buffers instead of fresh memory. micronumpy hands over its ndarray type and a one-value float64 array at import.
#define RING_SLOTS 8
#define RING_BYTES_MAX (64LL * 1024 * 1024)   // all rings together never hold more than 64 MB; past it an answer gets plain fresh memory
static long long g_ring_bytes = 0;
static PyObject *g_nd_type = NULL, *g_zero1 = NULL, *g_rings = NULL;
static PyObject *s_data = NULL, *s_shape = NULL, *s_dtype = NULL, *s_f64 = NULL;

static PyObject *py_setup(PyObject *self, PyObject *args) {
    PyObject *t, *z;
    if (!PyArg_ParseTuple(args, "OO", &t, &z)) return NULL;
    Py_XSETREF(g_nd_type, Py_NewRef(t)); Py_XSETREF(g_zero1, Py_NewRef(z));
    if (!g_rings) g_rings = PyDict_New();
    if (!s_data) { s_data = PyUnicode_InternFromString("_data"); s_shape = PyUnicode_InternFromString("_shape");
                   s_dtype = PyUnicode_InternFromString("_dtype"); s_f64 = PyUnicode_InternFromString("float64"); }
    Py_RETURN_NONE;
}

// a free buffer of n doubles from the ring, or a new one (kept in the ring while it has room); a new reference
static PyObject *ring_take(Py_ssize_t n) {
    PyObject *key = PyLong_FromSsize_t(n); if (!key) return NULL;
    PyObject *lst = PyDict_GetItemWithError(g_rings, key);
    if (!lst) {
        if (PyErr_Occurred()) { Py_DECREF(key); return NULL; }
        lst = PyList_New(0); if (!lst || PyDict_SetItem(g_rings, key, lst) < 0) { Py_XDECREF(lst); Py_DECREF(key); return NULL; }
        Py_DECREF(lst);
    }
    Py_DECREF(key);
    Py_ssize_t k = PyList_GET_SIZE(lst);
    for (Py_ssize_t i = 0; i < k; i++) {
        PyObject *b = PyList_GET_ITEM(lst, i);
        if (Py_REFCNT(b) == 1) return Py_NewRef(b);
    }
    PyObject *b = PySequence_Repeat(g_zero1, n);
    if (b && k < RING_SLOTS && g_ring_bytes + 8LL * n <= RING_BYTES_MAX) {
        if (PyList_Append(lst, b) == 0) g_ring_bytes += 8LL * n; else PyErr_Clear();
    }
    return b;
}

// a float64 ndarray of the shape and dtype objects given, holding data; a new reference
static PyObject *nd_make(PyObject *shape, PyObject *dtype, PyObject *data) {
    PyTypeObject *t = (PyTypeObject *)g_nd_type;
    PyObject *o = t->tp_alloc(t, 0); if (!o) return NULL;
    if (PyObject_GenericSetAttr(o, s_shape, shape) < 0 || PyObject_GenericSetAttr(o, s_dtype, dtype) < 0
        || PyObject_GenericSetAttr(o, s_data, data) < 0) { Py_DECREF(o); return NULL; }
    return o;
}

// a float64 ndarray's _data, _shape and _dtype as new references in the pointers; 0 (no error set) if x is not one
static int nd_f64(PyObject *x, PyObject **data, PyObject **shape, PyObject **dtype) {
    *data = *shape = *dtype = NULL;
    if ((PyObject *)Py_TYPE(x) != g_nd_type) return 0;
    PyObject *dt = PyObject_GenericGetAttr(x, s_dtype);
    if (!dt) { PyErr_Clear(); return 0; }
    if (dt != s_f64 && (!PyUnicode_Check(dt) || PyUnicode_Compare(dt, s_f64) != 0)) { Py_DECREF(dt); return 0; }
    PyObject *sh = PyObject_GenericGetAttr(x, s_shape); if (!sh) { PyErr_Clear(); Py_DECREF(dt); return 0; }
    PyObject *da = PyObject_GenericGetAttr(x, s_data); if (!da) { PyErr_Clear(); Py_DECREF(dt); Py_DECREF(sh); return 0; }
    *data = da; *shape = sh; *dtype = dt; return 1;
}

static void run_bin(int op, const double *A, const double *B, double *O, Py_ssize_t n) {
    switch (op) {
        case 0: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] + B[i]; break;
        case 1: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] - B[i]; break;
        case 2: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] * B[i]; break;
        default: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] / B[i]; break;
    }
}
static void run_scal(int op, const double *A, double s, double *O, Py_ssize_t n, int rev) {
    if (!rev) switch (op) {
        case 0: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] + s; break;
        case 1: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] - s; break;
        case 2: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] * s; break;
        default: for (Py_ssize_t i = 0; i < n; i++) O[i] = A[i] / s; break;
    } else switch (op) {
        case 0: for (Py_ssize_t i = 0; i < n; i++) O[i] = s + A[i]; break;
        case 1: for (Py_ssize_t i = 0; i < n; i++) O[i] = s - A[i]; break;
        case 2: for (Py_ssize_t i = 0; i < n; i++) O[i] = s * A[i]; break;
        default: for (Py_ssize_t i = 0; i < n; i++) O[i] = s / A[i]; break;
    }
}

// ---- 2026-12-21, his word "not fast enough": every elementwise operation and the sum in AVX2 (four doubles at a time, two
// vectors per step), and + - * / entered straight from Python into C with no Python function in between (dunder()).
#define V_BIN(OPF, SOP) \
    for (; i + 8 <= n; i += 8) { \
        _mm256_storeu_pd(O + i, OPF(_mm256_loadu_pd(A + i), _mm256_loadu_pd(B + i))); \
        _mm256_storeu_pd(O + i + 4, OPF(_mm256_loadu_pd(A + i + 4), _mm256_loadu_pd(B + i + 4))); } \
    for (; i < n; i++) O[i] = A[i] SOP B[i];
static void bin_avx(int op, const double *A, const double *B, double *O, Py_ssize_t n) {
    Py_ssize_t i = 0;
    switch (op) {
        case 0: V_BIN(_mm256_add_pd, +) break;
        case 1: V_BIN(_mm256_sub_pd, -) break;
        case 2: V_BIN(_mm256_mul_pd, *) break;
        default: V_BIN(_mm256_div_pd, /) break;
    }
}
#define V_SCA(OPF, SOP) \
    if (!rev) { for (; i + 8 <= n; i += 8) { _mm256_storeu_pd(O + i, OPF(_mm256_loadu_pd(A + i), S)); \
                                            _mm256_storeu_pd(O + i + 4, OPF(_mm256_loadu_pd(A + i + 4), S)); } \
                for (; i < n; i++) O[i] = A[i] SOP s; } \
    else      { for (; i + 8 <= n; i += 8) { _mm256_storeu_pd(O + i, OPF(S, _mm256_loadu_pd(A + i))); \
                                            _mm256_storeu_pd(O + i + 4, OPF(S, _mm256_loadu_pd(A + i + 4))); } \
                for (; i < n; i++) O[i] = s SOP A[i]; }
static void scal_avx(int op, const double *A, double s, double *O, Py_ssize_t n, int rev) {
    Py_ssize_t i = 0; __m256d S = _mm256_set1_pd(s);
    switch (op) {
        case 0: V_SCA(_mm256_add_pd, +) break;
        case 1: V_SCA(_mm256_sub_pd, -) break;
        case 2: V_SCA(_mm256_mul_pd, *) break;
        default: V_SCA(_mm256_div_pd, /) break;
    }
}
static double sum_avx(const double *A, Py_ssize_t n) {
    if (!have_avx2_fma()) return psum(A, n);
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    Py_ssize_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_add_pd(s0, _mm256_loadu_pd(A + i));      s1 = _mm256_add_pd(s1, _mm256_loadu_pd(A + i + 4));
        s2 = _mm256_add_pd(s2, _mm256_loadu_pd(A + i + 8));  s3 = _mm256_add_pd(s3, _mm256_loadu_pd(A + i + 12));
    }
    double v[4]; _mm256_storeu_pd(v, _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    double s = (v[0] + v[1]) + (v[2] + v[3]);
    for (; i < n; i++) s += A[i];
    return s;
}

// one piece of work on [lo, hi): kind 0 elementwise (O = A op B, or A op s), 1 sum of A, 2 dot of A and B; a sum lands in res
typedef struct { int kind, code, scal, rev; const double *A, *B; double s; double *O; Py_ssize_t lo, hi; double res; } job_t;
static void job_run(job_t *j) {
    Py_ssize_t n = j->hi - j->lo; const double *A = j->A + j->lo; const double *B = j->B ? j->B + j->lo : NULL;
    if (j->kind == 1) { j->res = sum_avx(A, n); return; }
    if (j->kind == 2) { j->res = dot_avx(A, B, n); return; }
    double *O = j->O + j->lo;
    if (have_avx2_fma()) { if (j->scal) scal_avx(j->code, A, j->s, O, n, j->rev); else bin_avx(j->code, A, B, O, n); }
    else { if (j->scal) run_scal(j->code, A, j->s, O, n, j->rev); else run_bin(j->code, A, B, O, n); }
}
// run a job, with the GIL released when it is long enough to be worth it. (2026-12-21: splitting it across both cores was measured
// and lost at every size from 8,192 to 400,000 values: handing work to a second thread costs about 12 us, and at large sizes memory
// speed, not the core, is the limit. So it runs on one core.)
static void job_go(job_t *j) {
    if (j->hi - j->lo < 4096) { job_run(j); return; }
    Py_BEGIN_ALLOW_THREADS
    job_run(j);
    Py_END_ALLOW_THREADS
}
static PyObject *py_fsum2(PyObject *self, PyObject *o) {
    Py_buffer a; if (gb(o, &a, 0)) return NULL;
    job_t j = {1, 0, 0, 0, a.buf, NULL, 0, NULL, 0, a.len / 8, 0};
    job_go(&j); PyBuffer_Release(&a); return PyFloat_FromDouble(j.res);
}
static PyObject *py_dot2(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "dot(a, b)"); return NULL; }
    Py_buffer a, b; if (gb(args[0], &a, 0)) return NULL;
    if (gb(args[1], &b, 0)) { PyBuffer_Release(&a); return NULL; }
    if (a.len != b.len) { PyBuffer_Release(&a); PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "umnp_cpy.dot: same length"); return NULL; }
    job_t j = {2, 0, 0, 0, a.buf, b.buf, 0, NULL, 0, a.len / 8, 0};
    job_go(&j); PyBuffer_Release(&a); PyBuffer_Release(&b); return PyFloat_FromDouble(j.res);
}

// a (op) o, or o (op) a when rev; the answer is a new ndarray on a ring buffer. Py_None (new reference) when the operands are not
// for this path; NULL on an error.
static PyObject *op_core(int code, PyObject *A_, PyObject *o, int rev) {
    PyObject *ad, *sh, *dt, *od = NULL, *sh2 = NULL, *dt2 = NULL, *out = NULL, *r = Py_None;
    Py_buffer a, b, w; int ga = 0, gbb = 0, gw = 0, scal = 0; double s = 0;
    if (!nd_f64(A_, &ad, &sh, &dt)) Py_RETURN_NONE;
    if (PyFloat_CheckExact(o)) { s = PyFloat_AS_DOUBLE(o); scal = 1; }
    else if (PyLong_CheckExact(o)) { s = PyLong_AsDouble(o); if (s == -1.0 && PyErr_Occurred()) { PyErr_Clear(); goto done; } scal = 1; }
    else {
        if (!nd_f64(o, &od, &sh2, &dt2)) goto done;
        int eq = (sh == sh2) ? 1 : PyObject_RichCompareBool(sh, sh2, Py_EQ);
        if (eq < 0) { r = NULL; goto done; }
        if (eq == 0) goto done;
    }
    if (gb(ad, &a, 0)) { PyErr_Clear(); goto done; } ga = 1;
    if (!scal) { if (gb(od, &b, 0)) { PyErr_Clear(); goto done; } gbb = 1; if (b.len != a.len) goto done; }
    Py_ssize_t n = a.len / 8;
    out = ring_take(n);
    if (!out || gb(out, &w, 1)) { r = NULL; goto done; } gw = 1;
    {
        job_t j = {0, code, scal, rev, a.buf, scal ? NULL : b.buf, s, w.buf, 0, n, 0};
        if (!scal && rev) { j.A = b.buf; j.B = a.buf; }
        job_go(&j);
    }
    PyBuffer_Release(&w); gw = 0;
    r = nd_make(sh, dt, out);
done:
    if (gw) PyBuffer_Release(&w);
    if (ga) PyBuffer_Release(&a);
    if (gbb) PyBuffer_Release(&b);
    Py_XDECREF(out); Py_XDECREF(ad); Py_XDECREF(sh); Py_XDECREF(dt); Py_XDECREF(od); Py_XDECREF(sh2); Py_XDECREF(dt2);
    if (r == Py_None) Py_RETURN_NONE;
    return r;
}
// op(code, a, o, rev): as op_core, for micronumpy's Python side
static PyObject *py_op(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 4 || !g_nd_type) { PyErr_SetString(PyExc_TypeError, "umnp_cpy.op(code, a, o, rev) after setup"); return NULL; }
    int rev = PyObject_IsTrue(args[3]); if (rev < 0) return NULL;
    return op_core((int)PyLong_AsLong(args[0]), args[1], args[2], rev);
}
// dunder(code, rev, fallback): a method for ndarray (__add__ and the rest) that runs op_core in C and, when the operands are not for
// it, calls the Python method it replaces
typedef struct { PyObject_HEAD int code, rev; PyObject *fallback; } dunder_t;
static void dunder_dealloc(PyObject *o) { Py_XDECREF(((dunder_t *)o)->fallback); Py_TYPE(o)->tp_free(o); }
static PyObject *dunder_call(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kw);
static PyTypeObject dunder_type = { PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "umnp_cpy.dunder", .tp_basicsize = sizeof(dunder_t) + sizeof(vectorcallfunc) };
typedef struct { dunder_t d; vectorcallfunc vc; } dunder_vc;
static PyObject *dunder_call(PyObject *self, PyObject *const *args, size_t nargsf, PyObject *kw) {
    dunder_t *d = (dunder_t *)self; Py_ssize_t n = PyVectorcall_NARGS(nargsf);
    if (n == 2 && !kw) {
        PyObject *r = op_core(d->code, args[0], args[1], d->rev);
        if (r != Py_None) return r;
        Py_DECREF(r);
    }
    return PyObject_Vectorcall(d->fallback, args, nargsf, kw);
}
static PyObject *dunder_get(PyObject *self, PyObject *obj, PyObject *type) {
    if (obj == NULL || obj == Py_None) return Py_NewRef(self);
    return PyMethod_New(self, obj);
}
static PyObject *py_dunder(PyObject *self, PyObject *args) {
    int code, rev; PyObject *fb;
    if (!PyArg_ParseTuple(args, "ipO", &code, &rev, &fb)) return NULL;
    dunder_vc *d = PyObject_New(dunder_vc, &dunder_type); if (!d) return NULL;
    d->d.code = code; d->d.rev = rev; d->d.fallback = Py_NewRef(fb); d->vc = dunder_call;
    return (PyObject *)d;
}
static int dunder_ready(void) {
    dunder_type.tp_basicsize = sizeof(dunder_vc);
    dunder_type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_METHOD_DESCRIPTOR;
    dunder_type.tp_vectorcall_offset = offsetof(dunder_vc, vc);
    dunder_type.tp_call = PyVectorcall_Call;
    dunder_type.tp_descr_get = dunder_get;
    dunder_type.tp_dealloc = dunder_dealloc;
    return PyType_Ready(&dunder_type);
}

static PyMethodDef methods[] = {
    {"setup", py_setup, METH_VARARGS, "setup(ndarray_type, zero1): micronumpy hands over its ndarray type and array('d', [0.0])"},
    {"op", (PyCFunction)(void(*)(void))py_op, METH_FASTCALL, "op(code, a, o, rev): a (op) o as a new ndarray on a ring buffer, or None"},
    {"dunder", py_dunder, METH_VARARGS, "dunder(code, rev, fallback): an ndarray method that runs + - * / in C, else calls fallback"},
    {"binop", py_binop, METH_VARARGS, "binop(op,a,b,out): out = a (op) b; op 0 add 1 sub 2 mul 3 div"},
    {"binop_scalar", py_binop_scalar, METH_VARARGS, "binop_scalar(op,a,s,out,rev): out = a (op) s, or s (op) a when rev"},
    {"axpby", py_axpby, METH_VARARGS, "axpby(sa,a,sb,b,out): out = sa*a + sb*b"},
    {"fsum", py_fsum2, METH_O, "fsum(a): sum, AVX2 (pairwise blocks without it)"},
    {"dot", (PyCFunction)(void(*)(void))py_dot2, METH_FASTCALL, "dot(a,b): sum of a*b, AVX2 FMA"},
    {"matmul", py_matmul, METH_VARARGS, "matmul(a,b,out,n,m,p): out (n x p) = a (n x m) @ b (m x p)"},
    {"matvec", py_matvec, METH_VARARGS, "matvec(a,x,out,n,m): out (n) = a (n x m) @ x (m)"},
    {"sumsq4_nogil", py_sumsq4_nogil, METH_VARARGS, "sumsq4_nogil(buf): sum of squares, 4 accumulators (vectorizable), GIL released"},
    {"fma_sumsq_nogil", py_fma_sumsq_nogil, METH_VARARGS, "fma_sumsq_nogil(a,b,c,lo,hi): sum of (a*b+c)^2 over [lo,hi), one pass, no intermediate, GIL released"},
    {"fma", py_fma, METH_VARARGS, "fma(a,b,c,out): out = a*b+c, float64, same length"},
    {"fma_ring", py_fma_ring, METH_VARARGS, "fma_ring(a,b,c) -> float64 memoryview of a*b+c from the ring"},
    {"fma_heavy", py_fma_heavy, METH_VARARGS, "fma_heavy(a,b,c,out,reps): reps passes, GIL held"},
    {"fma_heavy_nogil", py_fma_heavy_nogil, METH_VARARGS, "fma_heavy_nogil(a,b,c,out,reps): reps passes, GIL released"},
    {"sumsq_heavy_nogil", py_sumsq_heavy_nogil, METH_VARARGS, "sumsq_heavy_nogil(buf,reps): sum of squares, reps passes, GIL released"},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef moddef = { PyModuleDef_HEAD_INIT, "umnp_cpy", "Sarah's fused ring kernel", -1, methods };
PyMODINIT_FUNC PyInit_umnp_cpy(void) {
    if (dunder_ready() < 0) return NULL;
    return PyModule_Create(&moddef);
}
