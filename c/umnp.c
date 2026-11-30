// umnp - native hot kernels for micronumpy (his order 2026-11-29: "then fucking compile it in c").
// Operates directly on array.array('d') float64 buffers. Plain correct C loops (no SIMD/BLAS):
// the point is to replace micronumpy's per-element Python loops with native code.
#include "py/runtime.h"
#include "py/binary.h"

// get a writable double* + element count from an array.array('d')
static double *buf_w(mp_obj_t o, size_t *n) {
    mp_buffer_info_t bi;
    mp_get_buffer_raise(o, &bi, MP_BUFFER_RW);
    *n = bi.len / sizeof(double);
    return (double *)bi.buf;
}
static double *buf_r(mp_obj_t o, size_t *n) {
    mp_buffer_info_t bi;
    mp_get_buffer_raise(o, &bi, MP_BUFFER_READ);
    *n = bi.len / sizeof(double);
    return (double *)bi.buf;
}

// binop(op, a, b, out): elementwise a (op) b -> out, length = out's length. op 0=add 1=sub 2=mul 3=div
static mp_obj_t umnp_binop(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    int op = mp_obj_get_int(args[0]);
    size_t na, nb, no;
    double *a = buf_r(args[1], &na);
    double *b = buf_r(args[2], &nb);
    double *out = buf_w(args[3], &no);
    for (size_t i = 0; i < no; i++) {
        double x = a[i], y = b[i], r;
        switch (op) { case 0: r = x + y; break; case 1: r = x - y; break; case 2: r = x * y; break; default: r = x / y; break; }
        out[i] = r;
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_binop_obj, 4, 4, umnp_binop);

// binop_scalar(op, a, s, out, rev): a (op) s  (or s (op) a if rev) -> out
static mp_obj_t umnp_binop_scalar(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    int op = mp_obj_get_int(args[0]);
    size_t na, no;
    double *a = buf_r(args[1], &na);
    double s = mp_obj_get_float(args[2]);
    double *out = buf_w(args[3], &no);
    int rev = mp_obj_get_int(args[4]);
    for (size_t i = 0; i < no; i++) {
        double x = a[i], L = rev ? s : x, R = rev ? x : s, r;
        switch (op) { case 0: r = L + R; break; case 1: r = L - R; break; case 2: r = L * R; break; default: r = L / R; break; }
        out[i] = r;
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_binop_scalar_obj, 5, 5, umnp_binop_scalar);

// fma(a, b, c, out): out[i] = a[i]*b[i] + c[i] in ONE pass, no temporaries.
// numpy evaluates a*b+c as three passes with two throwaway arrays; this is the fused win.
static mp_obj_t umnp_fma(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    size_t na, nb, nc, no;
    double *a = buf_r(args[0], &na);
    double *b = buf_r(args[1], &nb);
    double *c = buf_r(args[2], &nc);
    double *out = buf_w(args[3], &no);
    for (size_t i = 0; i < no; i++) out[i] = a[i] * b[i] + c[i];
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_fma_obj, 4, 4, umnp_fma);

// axpby(sa, a, sb, b, out): out[i] = sa*a[i] + sb*b[i] in one pass (the general fused scaled add)
static mp_obj_t umnp_axpby(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    double sa = mp_obj_get_float(args[0]);
    size_t na, nb, no;
    double *a = buf_r(args[1], &na);
    double sb = mp_obj_get_float(args[2]);
    double *b = buf_r(args[3], &nb);
    double *out = buf_w(args[4], &no);
    for (size_t i = 0; i < no; i++) out[i] = sa * a[i] + sb * b[i];
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_axpby_obj, 5, 5, umnp_axpby);

// matmul(a, b, out, n, m, p): a(n x m) * b(m x p) -> out(n x p)
static mp_obj_t umnp_matmul(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    size_t na, nb, no;
    double *a = buf_r(args[0], &na);
    double *b = buf_r(args[1], &nb);
    double *out = buf_w(args[2], &no);
    mp_int_t n = mp_obj_get_int(args[3]), m = mp_obj_get_int(args[4]), p = mp_obj_get_int(args[5]);
    for (mp_int_t i = 0; i < n; i++) {
        for (mp_int_t j = 0; j < p; j++) {
            double s = 0.0;
            for (mp_int_t k = 0; k < m; k++) s += a[i * m + k] * b[k * p + j];
            out[i * p + j] = s;
        }
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_matmul_obj, 6, 6, umnp_matmul);

// fsum(a): sum of a float64 buffer
static mp_obj_t umnp_fsum(mp_obj_t o) {
    size_t n;
    double *a = buf_r(o, &n);
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i];
    return mp_obj_new_float(s);
}
static MP_DEFINE_CONST_FUN_OBJ_1(umnp_fsum_obj, umnp_fsum);

// matvec(a, x, out, n, m): a(n x m) * x(m) -> out(n)
static mp_obj_t umnp_matvec(size_t n_args, const mp_obj_t *args) {
    (void)n_args;
    size_t na, nx, no;
    double *a = buf_r(args[0], &na);
    double *x = buf_r(args[1], &nx);
    double *out = buf_w(args[2], &no);
    mp_int_t n = mp_obj_get_int(args[3]), m = mp_obj_get_int(args[4]);
    for (mp_int_t i = 0; i < n; i++) {
        double s = 0.0;
        for (mp_int_t k = 0; k < m; k++) s += a[i * m + k] * x[k];
        out[i] = s;
    }
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(umnp_matvec_obj, 5, 5, umnp_matvec);

static const mp_rom_map_elem_t umnp_globals_table[] = {
    { MP_ROM_QSTR(MP_QSTR___name__), MP_ROM_QSTR(MP_QSTR_umnp) },
    { MP_ROM_QSTR(MP_QSTR_binop), MP_ROM_PTR(&umnp_binop_obj) },
    { MP_ROM_QSTR(MP_QSTR_binop_scalar), MP_ROM_PTR(&umnp_binop_scalar_obj) },
    { MP_ROM_QSTR(MP_QSTR_fma), MP_ROM_PTR(&umnp_fma_obj) },
    { MP_ROM_QSTR(MP_QSTR_axpby), MP_ROM_PTR(&umnp_axpby_obj) },
    { MP_ROM_QSTR(MP_QSTR_matmul), MP_ROM_PTR(&umnp_matmul_obj) },
    { MP_ROM_QSTR(MP_QSTR_matvec), MP_ROM_PTR(&umnp_matvec_obj) },
    { MP_ROM_QSTR(MP_QSTR_fsum), MP_ROM_PTR(&umnp_fsum_obj) },
};
static MP_DEFINE_CONST_DICT(umnp_globals, umnp_globals_table);

const mp_obj_module_t umnp_user_cmodule = {
    .base = { &mp_type_module },
    .globals = (mp_obj_dict_t *)&umnp_globals,
};
MP_REGISTER_MODULE(MP_QSTR_umnp, umnp_user_cmodule);
