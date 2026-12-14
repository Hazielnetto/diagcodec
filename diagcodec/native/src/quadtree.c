/* Variante (experimental) --exp-quadtree: ajuste top-down e render da quadtree de superficies polinomiais 2D.
 * Espelho de core/quadtree_poly.py, com saida byte a byte identica: as pseudo-inversas (double) e a base inteira
 * Q12 vem do Python (quadtree_poly.packed_tables), e o produto pseudo-inversa x bloco e a mesma soma sequencial em
 * double (sem FMA: -ffp-contract=off / MSVC fp:precise) nos dois lados. Arredondamento: nearbyint (meio para par),
 * igual a np.rint. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "diagcodec_native.h"

#define QT_NS 4
#define QT_MAXB 128
#define QT_MINB 16
#define QT_COEF_BITS 5
#define QT_SHIFT 17
static const int QT_SIZES[QT_NS] = {128, 64, 32, 16};
static const int QT_NCOEF[3] = {1, 3, 6};

typedef struct {
    const uint8_t *plane;
    int64_t W, H;
    int tol;
    const double *pinv[QT_NS][3];
    const int64_t *phi[QT_NS];
    uint8_t *recon, *mask;
    uint8_t *syms;
    int64_t nsyms, syms_cap;
    int16_t *coefs;
    int64_t ncoef, coef_cap;
    const int16_t *cin; /* decoder */
    int64_t ncin;
    double flat[QT_MAXB * QT_MAXB];
    int err;
} qt_t;

static int size_index(int b) {
    for (int i = 0; i < QT_NS; i++)
        if (QT_SIZES[i] == b) return i;
    return -1;
}

static void tables_bind(qt_t *Q, const double *pinv_all, const int64_t *phi_all) {
    const double *p = pinv_all;
    const int64_t *f = phi_all;
    for (int si = 0; si < QT_NS; si++) {
        const int64_t nn = (int64_t)QT_SIZES[si] * QT_SIZES[si];
        for (int d = 0; d < 3; d++) {
            Q->pinv[si][d] = p;
            p += QT_NCOEF[d] * nn;
        }
        Q->phi[si] = f;
        f += 6 * nn;
    }
}

static inline int64_t render_px(const int64_t *phi, int64_t nn, int64_t j, int n, const int16_t *cq) {
    int64_t acc = 0;
    for (int k = 0; k < n; k++) acc += (int64_t)cq[k] * phi[k * nn + j];
    int64_t v = (acc + ((int64_t)1 << (QT_SHIFT - 1))) >> QT_SHIFT;
    return v < 0 ? 0 : v > 255 ? 255 : v;
}

static void render_block(qt_t *Q, int64_t x, int64_t y, int b, int si, int deg, const int16_t *cq) {
    const int64_t nn = (int64_t)b * b;
    const int n = QT_NCOEF[deg];
    for (int r = 0; r < b; r++)
        for (int c = 0; c < b; c++) {
            int64_t px = (y + r) * Q->W + x + c;
            Q->recon[px] = (uint8_t)render_px(Q->phi[si], nn, (int64_t)r * b + c, n, cq);
            Q->mask[px] = 1;
        }
}

/* menor grau que fecha o bloco (interior <= T, borda de 1 pixel <= T // 2); 0 se nenhum */
static int fit_block(qt_t *Q, int64_t x, int64_t y, int b, int si, int16_t *cq, int *deg_out) {
    const int64_t nn = (int64_t)b * b;
    for (int r = 0; r < b; r++)
        for (int c = 0; c < b; c++) Q->flat[r * b + c] = (double)Q->plane[(y + r) * Q->W + x + c];
    const int64_t tin = Q->tol, tring = Q->tol / 2;
    for (int deg = 0; deg < 3; deg++) {
        const int n = QT_NCOEF[deg];
        const double *P = Q->pinv[si][deg];
        for (int k = 0; k < n; k++) {
            double s = 0.0;
            const double *row = P + k * nn;
            for (int64_t j = 0; j < nn; j++) s += row[j] * Q->flat[j];
            double v = nearbyint(s * (double)(1 << QT_COEF_BITS));
            if (v < -32768.0) v = -32768.0;
            if (v > 32767.0) v = 32767.0;
            cq[k] = (int16_t)v;
        }
        int ok = 1;
        for (int r = 0; r < b && ok; r++)
            for (int c = 0; c < b; c++) {
                int64_t j = (int64_t)r * b + c;
                int64_t e = render_px(Q->phi[si], nn, j, n, cq) - (int64_t)Q->flat[j];
                if (e < 0) e = -e;
                int ring = r == 0 || r == b - 1 || c == 0 || c == b - 1;
                if (e > (ring ? tring : tin)) { ok = 0; break; }
            }
        if (ok) { *deg_out = deg; return 1; }
    }
    return 0;
}

static void enc_node(qt_t *Q, int64_t x, int64_t y, int b) {
    if (Q->err) return;
    if (x + b <= Q->W && y + b <= Q->H) {
        const int si = size_index(b);
        int16_t cq[6];
        int deg;
        if (Q->nsyms >= Q->syms_cap) { Q->err = -1; return; }
        if (fit_block(Q, x, y, b, si, cq, &deg)) {
            const int n = QT_NCOEF[deg];
            if (Q->ncoef + n > Q->coef_cap) { Q->err = -1; return; }
            Q->syms[Q->nsyms++] = (uint8_t)(deg + 1);
            memcpy(Q->coefs + Q->ncoef, cq, n * sizeof(int16_t));
            Q->ncoef += n;
            render_block(Q, x, y, b, si, deg, cq);
            return;
        }
        Q->syms[Q->nsyms++] = 0;
    }
    if (b > QT_MINB) {
        const int h = b / 2;
        for (int dy = 0; dy <= h; dy += h)
            for (int dx = 0; dx <= h; dx += h)
                if (x + dx < Q->W && y + dy < Q->H) enc_node(Q, x + dx, y + dy, h);
    }
}

static void dec_node(qt_t *Q, int64_t x, int64_t y, int b) {
    if (Q->err) return;
    if (x + b <= Q->W && y + b <= Q->H) {
        if (Q->nsyms >= Q->syms_cap) { Q->err = -1; return; }
        const int s = Q->syms[Q->nsyms++];
        if (s > 3) { Q->err = -1; return; }
        if (s) {
            const int deg = s - 1, n = QT_NCOEF[deg];
            if (Q->ncoef + n > Q->ncin) { Q->err = -1; return; }
            render_block(Q, x, y, b, size_index(b), deg, Q->cin + Q->ncoef);
            Q->ncoef += n;
            return;
        }
    }
    if (b > QT_MINB) {
        const int h = b / 2;
        for (int dy = 0; dy <= h; dy += h)
            for (int dx = 0; dx <= h; dx += h)
                if (x + dx < Q->W && y + dy < Q->H) dec_node(Q, x + dx, y + dy, h);
    }
}

DC_API int dc_qt_encode_plane(const uint8_t *plane, int32_t W, int32_t H, int32_t tol, const double *pinv_all,
                              const int64_t *phi_all, uint8_t *recon, uint8_t *mask, uint8_t *syms,
                              int64_t syms_cap, int16_t *coefs, int64_t coef_cap, int64_t *counts) {
    if (W < 1 || H < 1 || tol < 0 || tol > 255) return -4;
    qt_t *Q = (qt_t *)calloc(1, sizeof(qt_t));
    if (!Q) return -3;
    Q->plane = plane; Q->W = W; Q->H = H; Q->tol = tol;
    Q->recon = recon; Q->mask = mask; Q->syms = syms; Q->syms_cap = syms_cap;
    Q->coefs = coefs; Q->coef_cap = coef_cap;
    tables_bind(Q, pinv_all, phi_all);
    for (int64_t y = 0; y < H && !Q->err; y += QT_MAXB)
        for (int64_t x = 0; x < W && !Q->err; x += QT_MAXB) enc_node(Q, x, y, QT_MAXB);
    int err = Q->err;
    counts[0] = Q->nsyms; counts[1] = Q->ncoef;
    free(Q);
    return err;
}

/* -1: estrutura ou coeficientes truncados/invalidos; -2: sobraram simbolos ou coeficientes */
DC_API int dc_qt_decode_plane(const uint8_t *syms, int64_t n_syms, const int16_t *coefs, int64_t n_coef,
                              int32_t W, int32_t H, const int64_t *phi_all, uint8_t *recon, uint8_t *mask) {
    if (W < 1 || H < 1) return -4;
    qt_t *Q = (qt_t *)calloc(1, sizeof(qt_t));
    if (!Q) return -3;
    Q->W = W; Q->H = H; Q->recon = recon; Q->mask = mask;
    Q->syms = (uint8_t *)syms; Q->syms_cap = n_syms; Q->cin = coefs; Q->ncin = n_coef;
    const int64_t *f = phi_all;
    for (int si = 0; si < QT_NS; si++) {
        Q->phi[si] = f;
        f += 6 * (int64_t)QT_SIZES[si] * QT_SIZES[si];
    }
    for (int64_t y = 0; y < H && !Q->err; y += QT_MAXB)
        for (int64_t x = 0; x < W && !Q->err; x += QT_MAXB) dec_node(Q, x, y, QT_MAXB);
    int err = Q->err;
    if (!err && (Q->nsyms != n_syms || Q->ncoef != n_coef)) err = -2;
    free(Q);
    return err;
}
