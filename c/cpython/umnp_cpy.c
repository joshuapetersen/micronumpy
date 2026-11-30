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

static PyMethodDef methods[] = {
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
PyMODINIT_FUNC PyInit_umnp_cpy(void) { return PyModule_Create(&moddef); }
