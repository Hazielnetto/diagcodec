/* Kernels de ajuste de curvas com implementacao escalar (predictor.c) e AVX2 (predictor_avx2.c).
 * Todos leem um buffer uint8 contiguo com >= 64 bytes de folga apos o ultimo elemento util. */
#ifndef DC_KERNELS_H
#define DC_KERNELS_H

#include <stdint.h>

typedef struct {
    /* primeiro i em [0, n) com |t[i] - y0| > tol; n se nenhum */
    int64_t (*count_const)(const uint8_t *t, int64_t n, int64_t y0, int64_t tol);
    /* u = sum x*(t-y0), v = sum x^2*(t-y0), x = i + 1, i em [0, n); n <= 128 */
    void (*poly_sums)(const uint8_t *t, int64_t n, int64_t y0, int64_t *u, int64_t *v);
    /* primeiro i em [from, n) com |t[i] - pred_at(y0, aq, bq, i + 1, 0)| > tol; n se nenhum */
    int64_t (*poly_verify)(const uint8_t *t, int64_t from, int64_t n, int64_t y0, int64_t tol,
                           int64_t aq, int64_t bq);
} dc_kernels_t;

int dc_cpu_has_avx2(void);                /* predictor.c (baseline x86-64) */
void dc_install_avx2(dc_kernels_t *k);    /* predictor_avx2.c */

#endif
