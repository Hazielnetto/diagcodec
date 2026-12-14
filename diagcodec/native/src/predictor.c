/* Encode/decode de um canal pela varredura `lscan` (espelha core/topology.py, predictor.py,
 * synthesizer.py). C escalar puro; vizinhos por aritmetica de indice, sem tabelas planas.
 * Sem modo delta (inter): o chamador deve usar o caminho Python nesse caso.
 *
 * Paridade bit-a-bit com o Numba: aritmetica inteira identica; as somas em ponto flutuante
 * (cum, try_fit) seguem a mesma ordem. Compilar com -ffp-contract=off. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../include/diagcodec_native.h"
#include "kernels.h"
#include "range_coder.h"

#ifdef DC_PROFILE /* contadores de ciclos (build com DC_PROFILE=1): so para diagnostico, nao thread-safe */
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
static uint64_t g_prof[16]; /* 0-3 ciclos por tipo de raio, 4-7 pixels por tipo, 9 ray_fill, 10-13 enc_load (total) por tipo */
#define PROF_T0() uint64_t _pt0 = __rdtsc()
#define PROF_T1() uint64_t _pt1 = __rdtsc()
#define PROF_ADD(i) (g_prof[i] += __rdtsc() - _pt0)
#define PROF_PIX(t, n) (g_prof[4 + (t)] += (uint64_t)(n))
DC_API void dc_prof_reset(void) { memset(g_prof, 0, sizeof g_prof); }
DC_API void dc_prof_get(uint64_t *out) { memcpy(out, g_prof, sizeof g_prof); }
#else
#define PROF_T0() ((void)0)
#define PROF_T1() ((void)0)
#define PROF_ADD(i) ((void)0)
#define PROF_PIX(t, n) ((void)0)
#endif

#define MAX_L 8191
#define MAX_CURVE_LEN 128
#define CHK_MAIN 2048
#define CHK_SIZE 2304 /* CHK_MAIN + olhada a frente (> MAX_CURVE_LEN + 1) */

enum { K_CONST = 0, K_LIN = 1, K_QUAD = 2, K_LIT = 3 };

/* ------------------------------ aritmetica ------------------------------ */
static inline int64_t i64min(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t i64abs(int64_t a) { return a < 0 ? -a : a; }
static inline int64_t clip64(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline int64_t fdiv(int64_t a, int64_t b) { /* floor, b > 0 (// do Python) */
    int64_t q = a / b;
    if ((a % b != 0) && (a < 0)) q--;
    return q;
}

static inline int64_t pred_at(int64_t y0, int64_t a_q8, int64_t b_q16, int64_t x, int64_t lo) {
    int64_t v = y0 + ((a_q8 * x * 256 + b_q16 * x * x + 32768) >> 16);
    return v < lo ? lo : v > 255 ? 255 : v;
}

static inline int64_t pred2d(int64_t p, int64_t a, int64_t ap, int64_t an) {
    int64_t mx, mn, med;
    if (p >= a) { mx = p; mn = a; } else { mx = a; mn = p; }
    if (ap >= mx) med = mn;
    else if (ap <= mn) med = mx;
    else med = p + a - ap;
    return (3 * med + ((p + an) >> 1)) >> 2;
}

static inline int ctx_of_grad(int64_t g) {
    return (g > 0) + (g > 2) + (g > 5) + (g > 9) + (g > 15) + (g > 25) + (g > 45);
}

static inline int64_t zigzag(int64_t eq) { return eq >= 0 ? 2 * eq : -2 * eq - 1; }
static inline int64_t unzigzag(int64_t u) { return (u & 1) == 0 ? (u >> 1) : -((u + 1) >> 1); }

/* ------------------------------ topologia ------------------------------- */
typedef struct {
    int type; /* 0 horizontal do esquadro, 1 vertical, 2 faixa residual W>H, 3 faixa residual H>W */
    int W, H, s, k;
    int64_t n, nb, prev;
    int64_t off; /* sub-raio (variante --exp-quadtree): pixels [off, off + n) do raio original */
    int ptype; /* tipo original do raio (so para os contadores de profile) */
} dc_ray_t;

typedef struct {
    int W, H, s, k, phase, strip_done;
} dc_topo_t;

static void topo_init(dc_topo_t *t, int W, int H) {
    t->W = W; t->H = H; t->s = W < H ? W : H;
    t->k = 0; t->phase = 0; t->strip_done = 0;
}

/* 0 = fim, 1 = ancora (*anchor_px), 2 = raio (*r) */
static int topo_next(dc_topo_t *t, dc_ray_t *r, int64_t *anchor_px) {
    int s = t->s;
    while (t->k < s) {
        int k = t->k;
        int n = s - 1 - k;
        if (t->phase == 0) {
            t->phase = 1;
            *anchor_px = (int64_t)k * t->W + k;
            return 1;
        }
        if (t->phase == 1 && n > 0) {
            t->phase = 2;
            r->type = 0; r->W = t->W; r->H = t->H; r->s = s; r->k = k;
            r->n = n; r->nb = 0; r->off = 0; r->prev = (int64_t)k * t->W + k;
            return 2;
        }
        if (t->phase == 2 && n > 0) {
            t->phase = 3;
            r->type = 1; r->W = t->W; r->H = t->H; r->s = s; r->k = k;
            r->n = n; r->nb = 0; r->off = 0; r->prev = (int64_t)k * t->W + k;
            return 2;
        }
        t->k++;
        t->phase = 0;
    }
    if (!t->strip_done) {
        t->strip_done = 1;
        if (t->W > t->H) {
            r->type = 2; r->W = t->W; r->H = t->H; r->s = s; r->k = 0;
            r->nb = t->W - s; r->n = (int64_t)t->H * r->nb; r->off = 0; r->prev = s - 1;
            return 2;
        }
        if (t->H > t->W) {
            r->type = 3; r->W = t->W; r->H = t->H; r->s = s; r->k = 0;
            r->nb = t->H - s; r->n = (int64_t)t->W * r->nb; r->off = 0; r->prev = (int64_t)(s - 1) * t->W;
            return 2;
        }
    }
    return 0;
}

/* Gera `cnt` pixels do raio a partir da posicao c0: indice do pixel, A, AP, AN e `has`. */
static void ray_fill(const dc_ray_t *R, int64_t c0, int64_t cnt, int32_t *cur, int32_t *ai,
                     int32_t *api, int32_t *ani, uint8_t *has) {
    const int64_t W = R->W;
    c0 += R->off;
    const int s = R->s;
    if (R->type == 0 || R->type == 1) {
        const int k = R->k;
        for (int64_t t = 0; t < cnt; t++) {
            int64_t idx = k + 1 + c0 + t;
            int64_t nx = idx + 1 < s ? idx + 1 : s - 1;
            if (R->type == 0) {
                cur[t] = (int32_t)(k * W + idx);
                if (k > 0) {
                    int64_t row = (int64_t)(k - 1) * W;
                    ai[t] = (int32_t)(row + idx); api[t] = (int32_t)(row + idx - 1);
                    ani[t] = (int32_t)(row + nx); has[t] = 1;
                } else { ai[t] = api[t] = ani[t] = 0; has[t] = 0; }
            } else {
                cur[t] = (int32_t)(idx * W + k);
                if (k > 0) {
                    ai[t] = (int32_t)(idx * W + k - 1); api[t] = (int32_t)((idx - 1) * W + k - 1);
                    ani[t] = (int32_t)(nx * W + k - 1); has[t] = 1;
                } else { ai[t] = api[t] = ani[t] = 0; has[t] = 0; }
            }
        }
        return;
    }
    int64_t outer = c0 / R->nb, j = c0 % R->nb;
    for (int64_t t = 0; t < cnt; t++) {
        int d = (outer & 1) ? -1 : 1;
        int64_t pos = d == 1 ? s + j : (R->type == 2 ? R->W : R->H) - 1 - j;
        if (R->type == 2) { /* faixa horizontal: linha `outer`, coluna `pos` */
            int64_t ar = outer > 0 ? outer - 1 : 0;
            int64_t lim = R->W - 1;
            cur[t] = (int32_t)(outer * W + pos);
            ai[t] = (int32_t)(ar * W + pos);
            api[t] = (int32_t)(ar * W + clip64(pos - d, s, lim));
            ani[t] = (int32_t)(ar * W + clip64(pos + d, s, lim));
            has[t] = outer >= 1;
        } else { /* faixa vertical: coluna `outer`, linha `pos` */
            int64_t ac = outer > 0 ? outer - 1 : 0;
            int64_t lim = R->H - 1;
            cur[t] = (int32_t)(pos * W + outer);
            ai[t] = (int32_t)(pos * W + ac);
            api[t] = (int32_t)(clip64(pos - d, s, lim) * W + ac);
            ani[t] = (int32_t)(clip64(pos + d, s, lim) * W + ac);
            has[t] = outer >= 1;
        }
        if (++j == R->nb) { j = 0; outer++; }
    }
}

/* ------------------------------ ajuste de curvas ------------------------ */
/* Kernels vetoriais (AVX2) ou escalares, escolhidos em tempo de execucao. Todos leem o buffer
 * local contiguo `t` (uint8) com folga de 64 bytes de zeros no fim. */
static dc_kernels_t K;
static void fit_tables_init(void);
static void fit_tables_init(void);
static int K_ready = 0;
static int K_avx2 = 0;

#if defined(_MSC_VER)
#include <intrin.h>
int dc_cpu_has_avx2(void) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    if (!(((r[2] >> 27) & 1) && ((r[2] >> 28) & 1))) return 0; /* OSXSAVE e AVX */
    if ((_xgetbv(0) & 6) != 6) return 0;                       /* SO salva estado YMM */
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
}
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
int dc_cpu_has_avx2(void) { /* cpuid + xgetbv (nao depende de __builtin_cpu_supports) */
    unsigned a, b, c, d;
    if (!__get_cpuid(0, &a, &b, &c, &d) || a < 7) return 0;
    __get_cpuid(1, &a, &b, &c, &d);
    if (!(((c >> 27) & 1) && ((c >> 28) & 1))) return 0; /* OSXSAVE e AVX */
    unsigned xa, xd;
    __asm__ volatile("xgetbv" : "=a"(xa), "=d"(xd) : "c"(0));
    if ((xa & 6) != 6) return 0; /* SO salva estado YMM */
    __cpuid_count(7, 0, a, b, c, d);
    return (b >> 5) & 1;
}
#else
int dc_cpu_has_avx2(void) { return 0; }
#endif

static int64_t sc_count_const(const uint8_t *t, int64_t n, int64_t y0, int64_t tol) {
    int64_t i = 0;
    while (i < n && i64abs(t[i] - y0) <= tol) i++;
    return i;
}

static void sc_poly_sums(const uint8_t *t, int64_t n, int64_t y0, int64_t *u, int64_t *v) {
    int64_t su = 0, sv = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t x = i + 1, d = t[i] - y0;
        su += x * d;
        sv += x * x * d;
    }
    *u = su;
    *v = sv;
}

static int64_t sc_poly_verify(const uint8_t *t, int64_t from, int64_t n, int64_t y0, int64_t tol,
                              int64_t aq, int64_t bq) {
    int64_t i = from;
    while (i < n && i64abs(t[i] - pred_at(y0, aq, bq, i + 1, 0)) <= tol) i++;
    return i;
}

static void kernels_ensure(void) {
    if (K_ready) return;
    fit_tables_init();
    K.count_const = sc_count_const;
    K.poly_sums = sc_poly_sums;
    K.poly_verify = sc_poly_verify;
    const char *no = getenv("DGC_NO_AVX2");
    if (!(no && no[0] == '1') && dc_cpu_has_avx2()) {
        dc_install_avx2(&K);
        K_avx2 = 1;
    }
    K_ready = 1;
}

DC_API int dc_active_kernels(void) { /* 0 = escalar, 1 = AVX2 */
    kernels_ensure();
    return K_avx2;
}

/* Testes: 0 forca escalar, 1 forca AVX2 (se a CPU suportar). Nao usar com threads em execucao. */
DC_API int dc_force_kernels(int avx2) {
    kernels_ensure();
    K.count_const = sc_count_const;
    K.poly_sums = sc_poly_sums;
    K.poly_verify = sc_poly_verify;
    K_avx2 = 0;
    if (avx2 && dc_cpu_has_avx2()) {
        dc_install_avx2(&K);
        K_avx2 = 1;
    }
    return K_avx2;
}

static int64_t count_const(const uint8_t *t, int64_t rest, int64_t y0, int64_t tol) {
    return K.count_const(t, i64min(rest, MAX_CURVE_LEN), y0, tol);
}

static int64_t fit_linear_int(const uint8_t *t, int64_t rest, int64_t y0, int64_t tol,
                              int64_t *a_out) {
    int64_t d = t[0] - y0;
    *a_out = 0;
    if (d == 0 || d > 127 || d < -127) return 0;
    int64_t a = d * 256;
    *a_out = a;
    return K.poly_verify(t, 0, i64min(rest, MAX_CURVE_LEN), y0, tol, a, 0);
}

static double S2[MAX_CURVE_LEN + 1], S3[MAX_CURVE_LEN + 1], S4[MAX_CURVE_LEN + 1], DET[MAX_CURVE_LEN + 1];
static uint8_t DET_SMALL[MAX_CURVE_LEN + 1];

static void fit_tables_init(void) {
    for (int64_t n = 0; n <= MAX_CURVE_LEN; n++) {
        S2[n] = (double)(n * (n + 1) * (2 * n + 1) / 6);
        S3[n] = (double)((n * (n + 1) / 2) * (n * (n + 1) / 2));
        S4[n] = (double)(n * (n + 1) * (2 * n + 1) * (3 * n * n + 3 * n - 1) / 30);
        DET[n] = S2[n] * S4[n] - S3[n] * S3[n];
        DET_SMALL[n] = fabs(DET[n]) < 1e-9;
    }
}

/* floor(x) limitado a [lo, hi]; NaN -> 0. Sem chamada a libm (identico a min/max(floor(x))) */
static inline double floor_clamp(double x, double hi, double lo) {
    if (!(x == x)) x = 0.0;
    if (x > hi + 1.0) x = hi + 1.0;
    if (x < lo - 1.0) x = lo - 1.0;
    double f = (double)(int32_t)x;
    if (f > x) f -= 1.0;
    return f > hi ? hi : f < lo ? lo : f;
}

static int try_fit(const uint8_t *t, int64_t y0, int64_t tol, int degree, int64_t n,
                   int64_t *aq_out, int64_t *bq_out) {
    /* somas inteiras: iguais, valor a valor, as somas em double do Numba (todas exatas < 2^53);
     * s2/s3/s4/det vem de tabelas por n (mesmos valores e mesma ordem de operacoes) */
    int64_t iu, iv;
    K.poly_sums(t, n, y0, &iu, &iv);
    const double s2 = S2[n], s3 = S3[n], s4 = S4[n], u = (double)iu, v = (double)iv;
    double a, b;
    if (degree == 1) {
        a = u / s2;
        b = 0.0;
    } else {
        if (DET_SMALL[n]) return 0;
        const double det = DET[n];
        a = (u * s4 - v * s3) / det;
        b = (v * s2 - u * s3) / det;
    }
    double fa = floor_clamp(a * 256.0 + 0.5, 32767.0, -32768.0);
    double fb = floor_clamp(b * 65536.0 + 0.5, 32767.0, -32768.0);
    int64_t aq = (int64_t)fa, bq = (int64_t)fb;
    if (K.poly_verify(t, 0, n, y0, tol, aq, bq) != n) return 0;
    *aq_out = aq;
    *bq_out = bq;
    return 1;
}

static int fit_poly(const uint8_t *t, int64_t rest, int64_t y0, int64_t tol, int degree,
                    int64_t *a_out, int64_t *b_out, int64_t *len_out) {
    int64_t n_max = i64min(rest, MAX_CURVE_LEN);
    int64_t mn = degree == 1 ? 4 : 6;
    int64_t a = 0, b = 0, a2, b2;
    if (n_max < mn) return 0;
    if (!try_fit(t, y0, tol, degree, mn, &a, &b)) return 0;
    int64_t n = mn;
    while (n < n_max) {
        int64_t m = i64min(n * 2, n_max);
        if (try_fit(t, y0, tol, degree, m, &a2, &b2)) {
            a = a2; b = b2; n = m;
            continue;
        }
        int64_t lo_b = n, hi_b = m;
        while (hi_b - lo_b > 1) {
            int64_t mid = (lo_b + hi_b) / 2;
            if (try_fit(t, y0, tol, degree, mid, &a2, &b2)) {
                a = a2; b = b2; lo_b = mid;
            } else hi_b = mid;
        }
        n = lo_b;
        break;
    }
    *a_out = a; *b_out = b;
    *len_out = K.poly_verify(t, n, n_max, y0, tol, a, b);
    return 1;
}

/* ------------------------------ encoder --------------------------------- */
typedef struct {
    const uint8_t *orig;
    uint8_t *recon;
    int tol, degree;
    int ctol;     /* tolerancia das formulas (variante --exp-curve-tol; padrao = tol) */
    int64_t blim; /* |erro medio| maximo de uma formula (variante --exp-curve-bias; <0 = desligado) */
    const int16_t *eg;
    int16_t *egout; /* opcional: erro de predicao 2D deste canal (para R e B) */
    const double *lg; /* lg[m] = log2(1 + m), m = 0..255 (tabela do chamador) */
    uint8_t *a_out;
    int64_t a_len, a_cap;
    uint8_t *res, *ctxo;
    int64_t nres, segs, rays;
    int err;
    int32_t cur[CHK_SIZE], ai[CHK_SIZE], api[CHK_SIZE], ani[CHK_SIZE];
    uint8_t has[CHK_SIZE];
    uint8_t tgt[CHK_SIZE + 64]; /* zeros nas 64 posicoes finais (sobre-leitura dos kernels) */
    double cum[CHK_SIZE + 1];
} enc_t;

static inline void a_put(enc_t *E, uint8_t b) {
    if (E->a_len < E->a_cap) E->a_out[E->a_len] = b;
    else E->err = -1;
    E->a_len++;
}

static void put_packet(enc_t *E, int kind, int64_t length, int64_t a, int64_t b) {
    if (length <= 31) {
        a_put(E, (uint8_t)((kind << 6) | length));
    } else {
        a_put(E, (uint8_t)((kind << 6) | 0x20 | (length & 31)));
        a_put(E, (uint8_t)(length >> 5));
    }
    if (kind == K_LIN || kind == K_QUAD) {
        a_put(E, (uint8_t)(a & 0xFF));
        a_put(E, (uint8_t)((a >> 8) & 0xFF));
    }
    if (kind == K_QUAD) {
        a_put(E, (uint8_t)(b & 0xFF));
        a_put(E, (uint8_t)((b >> 8) & 0xFF));
    }
    E->segs++;
}

static void close_run(enc_t *E, int64_t *run) {
    while (*run > 0) {
        int64_t len = i64min(*run, MAX_L);
        put_packet(E, K_LIT, len, 0, 0);
        *run -= len;
    }
}

static inline double saving(const double *cum, int64_t i, int64_t length, int kind) {
    int64_t cost = (length <= 31 ? 1 : 2) + (kind == K_CONST ? 0 : kind == K_LIN ? 2 : 4) + 1;
    return (cum[i + length] - cum[i]) / 8.0 - (double)cost;
}

/* carrega o bloco [c0, c0+cnt) e o prefixo de custos (mesma ordem de soma de cost_cum) */
static void enc_load(enc_t *E, const dc_ray_t *R, int64_t c0, int64_t *cnt, double base, int64_t p) {
    int64_t c = i64min(R->n - c0, CHK_SIZE);
    PROF_T0();
    *cnt = c;
    ray_fill(R, c0, c, E->cur, E->ai, E->api, E->ani, E->has);
    PROF_ADD(9);
    const int tol = E->tol;
    E->cum[0] = base;
    for (int64_t t = 0; t < c; t++) {
        int64_t v = E->orig[E->cur[t]];
        E->tgt[t] = (uint8_t)v;
        int64_t pr = p;
        if (E->has[t]) pr = pred2d(p, E->orig[E->ai[t]], E->orig[E->api[t]], E->orig[E->ani[t]]);
        if (E->eg) pr = clip64(pr + E->eg[E->cur[t]], 0, 255);
        int64_t e = v - pr;
        int64_t eq = tol == 0 ? e : fdiv(e + tol, 2 * tol + 1);
        E->cum[t + 1] = (E->cum[t] + 2.0) + E->lg[i64abs(eq)];
        p = v;
    }
    PROF_ADD(10 + R->ptype);
}

/* variante --exp-curve-bias: rejeita formula cujo erro medio no segmento passa de blim (soma inteira exata) */
static inline int bias_ok(const uint8_t *t, int64_t len, int64_t y0, int64_t a, int64_t b, int64_t blim) {
    if (blim < 0) return 1;
    int64_t acc = 0;
    for (int64_t j = 0; j < len; j++) acc += (int64_t)t[j] - pred_at(y0, a, b, j + 1, 0);
    return i64abs(acc) <= blim * len;
}

static void enc_ray(enc_t *E, const dc_ray_t *R) {
    const int64_t n = R->n;
    PROF_T0();
    const int tol = E->tol, degree = E->degree, ctol = E->ctol;
    const int64_t blim = E->blim;
    int64_t y0 = E->recon[R->prev];
    int64_t c0 = 0, cnt = 0, run = 0, i = 0;
    enc_load(E, R, 0, &cnt, 0.0, y0);
    E->rays++;
    while (i < n) {
        if (i >= c0 + CHK_MAIN && c0 + cnt < n) {
            int64_t off = i - c0;
            double base = E->cum[off];
            int64_t p = E->orig[E->cur[off - 1]];
            c0 = i;
            enc_load(E, R, c0, &cnt, base, p);
        }
        const int64_t off = i - c0, rest = n - i;
        const uint8_t *t = E->tgt + off;
        const double *cum = E->cum + off;
        double best_sav = 0.0;
        int64_t best_len = 0, best_a = 0, best_b = 0;
        int best_kind = 0;

        int64_t lc = count_const(t, rest, y0, ctol);
        if (lc > 0) {
            double sav = saving(cum, 0, lc, K_CONST);
            if (sav > 0 && sav > best_sav && bias_ok(t, lc, y0, 0, 0, blim)) { best_sav = sav; best_len = lc; best_kind = K_CONST; best_a = 0; best_b = 0; }
        }
        if (degree >= 1) {
            int64_t a, ll;
            ll = fit_linear_int(t, rest, y0, ctol, &a);
            if (ll > 0) {
                double sav = saving(cum, 0, ll, K_LIN);
                if (sav > 0 && sav > best_sav && bias_ok(t, ll, y0, a, 0, blim)) { best_sav = sav; best_len = ll; best_kind = K_LIN; best_a = a; best_b = 0; }
            }
            for (int deg = 1; deg <= degree; deg++) {
                int64_t b;
                if (fit_poly(t, rest, y0, ctol, deg, &a, &b, &ll)) {
                    int kd = deg == 1 ? K_LIN : K_QUAD;
                    double sav = saving(cum, 0, ll, kd);
                    if (sav > 0 && sav > best_sav && bias_ok(t, ll, y0, a, b, blim)) { best_sav = sav; best_len = ll; best_kind = kd; best_a = a; best_b = b; }
                }
            }
        }

        if (best_len > 0) {
            close_run(E, &run);
            int64_t pv = y0;
            for (int64_t j = 0; j < best_len; j++) {
                int64_t v = pred_at(y0, best_a, best_b, j + 1, 0);
                E->recon[E->cur[off + j]] = (uint8_t)v;
                if (E->egout) { /* erro de predicao 2D na mesma passada (so G) */
                    int64_t pr = pv;
                    if (E->has[off + j])
                        pr = pred2d(pv, E->recon[E->ai[off + j]], E->recon[E->api[off + j]],
                                    E->recon[E->ani[off + j]]);
                    E->egout[E->cur[off + j]] = (int16_t)(v - pr);
                }
                pv = v;
            }
            y0 = pred_at(y0, best_a, best_b, best_len, 0);
            put_packet(E, best_kind, best_len, best_a, best_b);
            i += best_len;
        } else {
            int64_t p = y0;
            int ctx = 0;
            if (E->has[off]) {
                int64_t a = E->recon[E->ai[off]], ap = E->recon[E->api[off]], an = E->recon[E->ani[off]];
                ctx = ctx_of_grad(i64abs(p - ap) + i64abs(a - ap) + i64abs(a - an));
                p = pred2d(p, a, ap, an);
            }
            const int64_t p2d = p;
            if (E->eg) p = clip64(p + E->eg[E->cur[off]], 0, 255);
            int64_t e = (int64_t)E->orig[E->cur[off]] - p, eq, rv;
            if (tol == 0) {
                eq = ((e + 128) & 255) - 128;
                rv = (p + eq) & 255;
            } else {
                int64_t st = 2 * tol + 1;
                eq = fdiv(e + tol, st);
                rv = clip64(p + eq * st, 0, 255);
            }
            E->recon[E->cur[off]] = (uint8_t)rv;
            if (E->egout) E->egout[E->cur[off]] = (int16_t)(rv - p2d);
            E->res[E->nres] = (uint8_t)zigzag(eq);
            E->ctxo[E->nres] = (uint8_t)ctx;
            E->nres++;
            run++;
            y0 = rv;
            i++;
        }
    }
    close_run(E, &run);
    PROF_ADD(R->ptype); PROF_PIX(R->ptype, n);
}

/* ---------- variante VT: raios verticais em espaco transposto (DC_FLAG_VT) ----------
 * O raio vertical k da imagem e o raio horizontal k da imagem transposta (mesmos vizinhos A, AP, AN, mesma
 * ordem de operacoes), entao roda sobre buffers s x s contiguos em vez de saltar W bytes por pixel.
 * Os raios horizontais e verticais so dependem das ancoras, logo a saida e byte a byte a mesma. */
#define TILE 32

typedef struct {
    int s;
    uint8_t *origT, *reconT;
    int16_t *egT, *egoutT;
} vt_t;

static void tr_u8(const uint8_t *src, int64_t sstride, int s, uint8_t *dst) { /* dst[c*s + r] = src[r*sstride + c] */
    for (int r0 = 0; r0 < s; r0 += TILE)
        for (int c0 = 0; c0 < s; c0 += TILE) {
            int r1 = r0 + TILE < s ? r0 + TILE : s, c1 = c0 + TILE < s ? c0 + TILE : s;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1; c++) dst[(int64_t)c * s + r] = src[(int64_t)r * sstride + c];
        }
}

static void tr_i16(const int16_t *src, int64_t sstride, int s, int16_t *dst) {
    for (int r0 = 0; r0 < s; r0 += TILE)
        for (int c0 = 0; c0 < s; c0 += TILE) {
            int r1 = r0 + TILE < s ? r0 + TILE : s, c1 = c0 + TILE < s ? c0 + TILE : s;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1; c++) dst[(int64_t)c * s + r] = src[(int64_t)r * sstride + c];
        }
}

/* copia de volta so o triangulo r > c (onde rodam os raios verticais): dst[r*dstride + c] = srcT[c*s + r] */
static void untr_tri_u8(const uint8_t *srcT, int s, uint8_t *dst, int64_t dstride) {
    for (int r0 = 0; r0 < s; r0 += TILE)
        for (int c0 = 0; c0 <= r0; c0 += TILE) {
            int r1 = r0 + TILE < s ? r0 + TILE : s, c1 = c0 + TILE < s ? c0 + TILE : s;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1 && c < r; c++) dst[(int64_t)r * dstride + c] = srcT[(int64_t)c * s + r];
        }
}

static void untr_tri_i16(const int16_t *srcT, int s, int16_t *dst, int64_t dstride) {
    for (int r0 = 0; r0 < s; r0 += TILE)
        for (int c0 = 0; c0 <= r0; c0 += TILE) {
            int r1 = r0 + TILE < s ? r0 + TILE : s, c1 = c0 + TILE < s ? c0 + TILE : s;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1 && c < r; c++) dst[(int64_t)r * dstride + c] = srcT[(int64_t)c * s + r];
        }
}

static void vt_free(vt_t *v) {
    free(v->origT); free(v->reconT); free(v->egT); free(v->egoutT);
    memset(v, 0, sizeof *v);
}

/* orig == NULL no decoder (nao precisa de origT). Retorna 0 ou -3. */
static int vt_alloc(vt_t *v, int s, const uint8_t *orig, int64_t W, const int16_t *eg, int want_egout) {
    const size_t n = (size_t)s * (size_t)s;
    memset(v, 0, sizeof *v);
    v->s = s;
    v->reconT = (uint8_t *)calloc(n, 1);
    if (orig) v->origT = (uint8_t *)malloc(n);
    if (eg) v->egT = (int16_t *)malloc(n * sizeof(int16_t));
    if (want_egout) v->egoutT = (int16_t *)calloc(n, sizeof(int16_t));
    if (!v->reconT || (orig && !v->origT) || (eg && !v->egT) || (want_egout && !v->egoutT)) {
        vt_free(v);
        return -3;
    }
    if (orig) tr_u8(orig, W, s, v->origT);
    if (eg) tr_i16(eg, W, s, v->egT);
    return 0;
}

/* raio vertical k como raio horizontal k da imagem s x s transposta */
static dc_ray_t vt_ray(const dc_ray_t *R, int s) {
    dc_ray_t r = *R;
    r.type = 0; r.W = s; r.H = s; r.prev = (int64_t)R->k * s + R->k;
    return r;
}

/* counts[0]=bytes de A, [1]=residuos (B), [2]=pacotes, [3]=raios. Retorna 0, ou <0 em erro. */
DC_API int dc_encode_channel(const uint8_t *orig, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                             int32_t degree, const int16_t *eg, const double *log2tab,
                             uint8_t *a_out, int64_t a_cap, uint8_t *res_out, uint8_t *ctx_out,
                             int64_t *counts, int16_t *eg_out, int32_t flags, int32_t curve_tol,
                             int32_t curve_bias) {
    if (W < 1 || H < 1 || tol < 0 || tol > 255 || degree < 0 || degree > 2) return -4;
    if (curve_tol > 255) return -4;
    kernels_ensure();
    enc_t *E = (enc_t *)calloc(1, sizeof(enc_t));
    if (!E) return -3;
    E->orig = orig; E->recon = recon; E->tol = tol; E->degree = degree;
    E->ctol = curve_tol < 0 ? tol : curve_tol; E->blim = curve_bias; E->eg = eg; E->egout = eg_out; E->lg = log2tab;
    E->a_out = a_out; E->a_cap = a_cap; E->res = res_out; E->ctxo = ctx_out;
    const int s = W < H ? W : H;
    vt_t V;
    const int use_vt = (flags & DC_FLAG_VT) && s >= 2;
    memset(&V, 0, sizeof V);
    if (use_vt && vt_alloc(&V, s, orig, W, eg, eg_out != NULL)) { free(E); return -3; }
    dc_topo_t T;
    dc_ray_t R;
    int64_t px;
    topo_init(&T, W, H);
    int kind;
    while ((kind = topo_next(&T, &R, &px)) != 0) {
        if (kind == 1) {
            recon[px] = orig[px];
            if (use_vt) V.reconT[(int64_t)T.k * s + T.k] = orig[px];
            a_put(E, orig[px]);
        } else if (use_vt && R.type == 1) {
            dc_ray_t Rt = vt_ray(&R, s);
            Rt.ptype = 1;
            const uint8_t *so = E->orig; uint8_t *sr = E->recon; const int16_t *se = E->eg; int16_t *sg = E->egout;
            E->orig = V.origT; E->recon = V.reconT; E->eg = V.egT; E->egout = V.egoutT;
            enc_ray(E, &Rt);
            E->orig = so; E->recon = sr; E->eg = se; E->egout = sg;
        } else {
            R.ptype = R.type;
            if (use_vt && R.type == 3) /* prev da faixa H>W = fim do raio vertical 0, que vive em reconT */
                recon[R.prev] = V.reconT[(R.prev % W) * (int64_t)s + R.prev / W];
            enc_ray(E, &R);
        }
        if (E->err) break;
    }
    if (use_vt) {
        untr_tri_u8(V.reconT, s, recon, W);
        if (eg_out) untr_tri_i16(V.egoutT, s, eg_out, W);
        vt_free(&V);
    }
    int err = E->err;
    counts[0] = E->a_len; counts[1] = E->nres; counts[2] = E->segs; counts[3] = E->rays;
    free(E);
    return err;
}

/* ------------------------------ decoder --------------------------------- */
typedef struct {
    int32_t cur[CHK_SIZE], ai[CHK_SIZE], api[CHK_SIZE], ani[CHK_SIZE];
    uint8_t has[CHK_SIZE];
} chunk_t;

/* mode 0: b = residuos zigzag crus; mode 1: coder aritmetico. Retorna 0 ou <0 (fluxo invalido). */
DC_API int dc_decode_channel(const uint8_t *a, int64_t a_len, int32_t mode, const uint8_t *b,
                             int64_t b_len, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                             const int16_t *eg, int16_t *eg_out, int32_t flags) {
    if (W < 1 || H < 1 || tol < 0 || tol > 255 || (mode != 0 && mode != 1)) return -4;
    chunk_t *C = (chunk_t *)malloc(sizeof(chunk_t));
    dc_model_t *M = (dc_model_t *)malloc(sizeof(dc_model_t));
    if (!C || !M) { free(C); free(M); return -3; }
    dc_model_init(M);
    const int s = W < H ? W : H;
    vt_t V;
    const int use_vt = (flags & DC_FLAG_VT) && s >= 2;
    memset(&V, 0, sizeof V);
    if (use_vt && vt_alloc(&V, s, NULL, W, eg, eg_out != NULL)) { free(C); free(M); return -3; }
    dc_dec_t D;
    if (mode == 1) dc_dec_init(&D, b, b_len);
    int64_t ap = 0, bp = 0;
    int rc = 0;
    dc_topo_t T;
    dc_ray_t R;
    int64_t px;
    topo_init(&T, W, H);
    int kind;
    while (rc == 0 && (kind = topo_next(&T, &R, &px)) != 0) {
        if (kind == 1) {
            if (ap >= a_len) { rc = -1; break; }
            recon[px] = a[ap++];
            if (use_vt) V.reconT[(int64_t)T.k * s + T.k] = recon[px];
            continue;
        }
        dc_ray_t Rv = (use_vt && R.type == 1) ? vt_ray(&R, s) : R;
        if (use_vt && R.type == 3) /* prev da faixa H>W = fim do raio vertical 0, que vive em reconT */
            recon[R.prev] = V.reconT[(R.prev % W) * (int64_t)s + R.prev / W];
        uint8_t *rec = (use_vt && R.type == 1) ? V.reconT : recon;
        const int16_t *egp = (use_vt && R.type == 1) ? V.egT : eg;
        int16_t *ego = (use_vt && R.type == 1) ? V.egoutT : eg_out;
        const int64_t n = Rv.n;
        int64_t y0 = rec[Rv.prev], done = 0, c0 = 0, cnt = 0;
        while (done < n) {
            if (ap >= a_len) { rc = -1; break; }
            int64_t first = a[ap++];
            int pk = (int)(first >> 6);
            int64_t length = first & 31;
            if (first & 0x20) {
                if (ap >= a_len) { rc = -1; break; }
                length |= (int64_t)a[ap++] << 5;
            }
            int64_t aq = 0, bq = 0;
            if (pk == K_LIN || pk == K_QUAD) {
                if (ap + 2 > a_len) { rc = -1; break; }
                aq = a[ap] | ((int64_t)a[ap + 1] << 8);
                if (aq >= 32768) aq -= 65536;
                ap += 2;
                if (pk == K_QUAD) {
                    if (ap + 2 > a_len) { rc = -1; break; }
                    bq = a[ap] | ((int64_t)a[ap + 1] << 8);
                    if (bq >= 32768) bq -= 65536;
                    ap += 2;
                }
            }
            if (length == 0 || done + length > n) { rc = -1; break; }
            const int64_t yb = y0; /* base do segmento de formula */
            int64_t pv = y0;       /* pixel anterior reconstruido (para eg_out) */
            for (int64_t j = 0; j < length; j++) {
                int64_t i = done + j;
                if (cnt == 0 || i < c0 || i >= c0 + cnt) {
                    c0 = i;
                    cnt = i64min(n - i, CHK_SIZE);
                    ray_fill(&Rv, c0, cnt, C->cur, C->ai, C->api, C->ani, C->has);
                }
                int64_t o = i - c0;
                if (pk == K_LIT) {
                    int64_t p = y0;
                    int ctx = 0;
                    if (C->has[o]) {
                        int64_t pa = rec[C->ai[o]], pap = rec[C->api[o]], pan = rec[C->ani[o]];
                        ctx = ctx_of_grad(i64abs(p - pap) + i64abs(pa - pap) + i64abs(pa - pan));
                        p = pred2d(p, pa, pap, pan);
                    }
                    const int64_t p2d = p;
                    if (egp) p = clip64(p + egp[C->cur[o]], 0, 255);
                    int64_t u;
                    if (mode == 1) {
                        u = dc_dec_symbol(&D, M, ctx);
                    } else {
                        if (bp >= b_len) { rc = -1; break; }
                        u = b[bp++];
                    }
                    int64_t eq = unzigzag(u);
                    y0 = tol == 0 ? ((p + eq) & 255) : clip64(p + eq * (2 * tol + 1), 0, 255);
                    rec[C->cur[o]] = (uint8_t)y0;
                    if (ego) ego[C->cur[o]] = (int16_t)(y0 - p2d);
                    pv = y0;
                } else {
                    int64_t v = pred_at(yb, aq, bq, j + 1, 0);
                    rec[C->cur[o]] = (uint8_t)v;
                    if (ego) {
                        int64_t pr = pv;
                        if (C->has[o]) pr = pred2d(pv, rec[C->ai[o]], rec[C->api[o]], rec[C->ani[o]]);
                        ego[C->cur[o]] = (int16_t)(v - pr);
                    }
                    pv = v;
                }
            }
            if (rc) break;
            if (pk != K_LIT) y0 = pred_at(yb, aq, bq, length, 0);
            done += length;
        }
    }
    if (use_vt) {
        if (rc == 0) {
            untr_tri_u8(V.reconT, s, recon, W);
            if (eg_out) untr_tri_i16(V.egoutT, s, eg_out, W);
        }
        vt_free(&V);
    }
    free(C);
    free(M);
    return rc;
}

/* eg = recon - P2D(recon) por pixel (ancoras = 0). eg deve chegar zerado. */
DC_API int dc_error_plane(const uint8_t *recon, int32_t W, int32_t H, int16_t *eg) {
    if (W < 1 || H < 1) return -4;
    chunk_t *C = (chunk_t *)malloc(sizeof(chunk_t));
    if (!C) return -3;
    dc_topo_t T;
    dc_ray_t R;
    int64_t px;
    topo_init(&T, W, H);
    int kind;
    while ((kind = topo_next(&T, &R, &px)) != 0) {
        if (kind == 1) continue;
        int64_t p = recon[R.prev];
        for (int64_t c0 = 0; c0 < R.n; c0 += CHK_SIZE) {
            int64_t cnt = i64min(R.n - c0, CHK_SIZE);
            ray_fill(&R, c0, cnt, C->cur, C->ai, C->api, C->ani, C->has);
            for (int64_t t = 0; t < cnt; t++) {
                int64_t pr = p;
                if (C->has[t]) pr = pred2d(p, recon[C->ai[t]], recon[C->api[t]], recon[C->ani[t]]);
                eg[C->cur[t]] = (int16_t)(recon[C->cur[t]] - pr);
                p = recon[C->cur[t]];
            }
        }
    }
    free(C);
    return 0;
}

/* ---------- variante (experimental) --exp-quadtree: lscan so nos pixels RESIDUAL (mask == 0) ----------
 * Espelho de core/quadtree_poly.MaskedTables: ancoras SURFACE sao puladas; cada raio vira as suas corridas maximas
 * de pixels residuais, e cada corrida e um sub-raio (off = inicio, n = tamanho, prev = pixel anterior no raio, que e
 * SURFACE ja reconstruido, ou o prev original). Sem VT (a saida seria a mesma). recon chega com as SURFACE prontas. */
#define RUNS_BEGIN(Rr, SC)                                                                       \
    {                                                                                            \
        int64_t run_s = -1, run_prev = (Rr).prev, last_px = (Rr).prev;                           \
        for (int64_t sc0 = 0; sc0 < (Rr).n; sc0 += CHK_SIZE) {                                   \
            int64_t scnt = i64min((Rr).n - sc0, CHK_SIZE);                                       \
            ray_fill(&(Rr), sc0, scnt, (SC)->cur, (SC)->ai, (SC)->api, (SC)->ani, (SC)->has);    \
            for (int64_t st_ = 0; st_ <= scnt; st_++) {                                          \
                const int at_end = st_ == scnt && sc0 + scnt == (Rr).n;                          \
                if (st_ == scnt && !at_end) break;                                               \
                const int m_ = at_end ? 1 : mask[(SC)->cur[st_]];                                \
                if (!m_ && run_s < 0) { run_s = sc0 + st_; run_prev = last_px; }                 \
                if (m_ && run_s >= 0) {                                                          \
                    dc_ray_t Rs = (Rr);                                                          \
                    Rs.off = run_s; Rs.n = sc0 + st_ - run_s; Rs.prev = run_prev;                \
                    Rs.ptype = (Rr).type;                                                        \
                    run_s = -1;
#define RUNS_END                                                                                 \
                }                                                                                \
                if (!at_end) last_px = (SC)->cur[st_];                                           \
            }                                                                                    \
        }                                                                                        \
    }

DC_API int dc_encode_channel_mask(const uint8_t *orig, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                                  int32_t degree, const int16_t *eg, const double *log2tab,
                                  uint8_t *a_out, int64_t a_cap, uint8_t *res_out, uint8_t *ctx_out,
                                  int64_t *counts, int16_t *eg_out, const uint8_t *mask, int32_t curve_tol,
                                  int32_t curve_bias) {
    if (W < 1 || H < 1 || tol < 0 || tol > 255 || degree < 0 || degree > 2 || !mask) return -4;
    if (curve_tol > 255) return -4;
    kernels_ensure();
    enc_t *E = (enc_t *)calloc(1, sizeof(enc_t));
    chunk_t *SC = (chunk_t *)malloc(sizeof(chunk_t));
    if (!E || !SC) { free(E); free(SC); return -3; }
    E->orig = orig; E->recon = recon; E->tol = tol; E->degree = degree;
    E->ctol = curve_tol < 0 ? tol : curve_tol; E->blim = curve_bias; E->eg = eg; E->egout = eg_out; E->lg = log2tab;
    E->a_out = a_out; E->a_cap = a_cap; E->res = res_out; E->ctxo = ctx_out;
    dc_topo_t T;
    dc_ray_t R;
    int64_t px;
    topo_init(&T, W, H);
    int kind;
    while (!E->err && (kind = topo_next(&T, &R, &px)) != 0) {
        if (kind == 1) {
            if (!mask[px]) { recon[px] = orig[px]; a_put(E, orig[px]); }
            continue;
        }
        RUNS_BEGIN(R, SC)
            enc_ray(E, &Rs);
        RUNS_END
    }
    int err = E->err;
    counts[0] = E->a_len; counts[1] = E->nres; counts[2] = E->segs; counts[3] = E->rays;
    free(E);
    free(SC);
    return err;
}

/* decodifica um (sub-)raio: mesmo corpo do laco de dc_decode_channel, sem VT */
static int dec_ray_m(const uint8_t *a, int64_t a_len, int64_t *app, int32_t mode, const uint8_t *b, int64_t b_len,
                     int64_t *bpp, dc_dec_t *D, dc_model_t *M, chunk_t *C, uint8_t *rec, int32_t tol,
                     const int16_t *egp, int16_t *ego, const dc_ray_t *Rv) {
    int64_t ap = *app, bp = *bpp;
    int rc = 0;
    const int64_t n = Rv->n;
    int64_t y0 = rec[Rv->prev], done = 0, c0 = 0, cnt = 0;
    while (done < n) {
        if (ap >= a_len) { rc = -1; break; }
        int64_t first = a[ap++];
        int pk = (int)(first >> 6);
        int64_t length = first & 31;
        if (first & 0x20) {
            if (ap >= a_len) { rc = -1; break; }
            length |= (int64_t)a[ap++] << 5;
        }
        int64_t aq = 0, bq = 0;
        if (pk == K_LIN || pk == K_QUAD) {
            if (ap + 2 > a_len) { rc = -1; break; }
            aq = a[ap] | ((int64_t)a[ap + 1] << 8);
            if (aq >= 32768) aq -= 65536;
            ap += 2;
            if (pk == K_QUAD) {
                if (ap + 2 > a_len) { rc = -1; break; }
                bq = a[ap] | ((int64_t)a[ap + 1] << 8);
                if (bq >= 32768) bq -= 65536;
                ap += 2;
            }
        }
        if (length == 0 || done + length > n) { rc = -1; break; }
        const int64_t yb = y0;
        int64_t pv = y0;
        for (int64_t j = 0; j < length; j++) {
            int64_t i = done + j;
            if (cnt == 0 || i < c0 || i >= c0 + cnt) {
                c0 = i;
                cnt = i64min(n - i, CHK_SIZE);
                ray_fill(Rv, c0, cnt, C->cur, C->ai, C->api, C->ani, C->has);
            }
            int64_t o = i - c0;
            if (pk == K_LIT) {
                int64_t p = y0;
                int ctx = 0;
                if (C->has[o]) {
                    int64_t pa = rec[C->ai[o]], pap = rec[C->api[o]], pan = rec[C->ani[o]];
                    ctx = ctx_of_grad(i64abs(p - pap) + i64abs(pa - pap) + i64abs(pa - pan));
                    p = pred2d(p, pa, pap, pan);
                }
                const int64_t p2d = p;
                if (egp) p = clip64(p + egp[C->cur[o]], 0, 255);
                int64_t u;
                if (mode == 1) {
                    u = dc_dec_symbol(D, M, ctx);
                } else {
                    if (bp >= b_len) { rc = -1; break; }
                    u = b[bp++];
                }
                int64_t eq = unzigzag(u);
                y0 = tol == 0 ? ((p + eq) & 255) : clip64(p + eq * (2 * tol + 1), 0, 255);
                rec[C->cur[o]] = (uint8_t)y0;
                if (ego) ego[C->cur[o]] = (int16_t)(y0 - p2d);
                pv = y0;
            } else {
                int64_t v = pred_at(yb, aq, bq, j + 1, 0);
                rec[C->cur[o]] = (uint8_t)v;
                if (ego) {
                    int64_t pr = pv;
                    if (C->has[o]) pr = pred2d(pv, rec[C->ai[o]], rec[C->api[o]], rec[C->ani[o]]);
                    ego[C->cur[o]] = (int16_t)(v - pr);
                }
                pv = v;
            }
        }
        if (rc) break;
        if (pk != K_LIT) y0 = pred_at(yb, aq, bq, length, 0);
        done += length;
    }
    *app = ap; *bpp = bp;
    return rc;
}

DC_API int dc_decode_channel_mask(const uint8_t *a, int64_t a_len, int32_t mode, const uint8_t *b,
                                  int64_t b_len, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                                  const int16_t *eg, int16_t *eg_out, const uint8_t *mask) {
    if (W < 1 || H < 1 || tol < 0 || tol > 255 || (mode != 0 && mode != 1) || !mask) return -4;
    chunk_t *C = (chunk_t *)malloc(sizeof(chunk_t));
    chunk_t *SC = (chunk_t *)malloc(sizeof(chunk_t));
    dc_model_t *M = (dc_model_t *)malloc(sizeof(dc_model_t));
    if (!C || !SC || !M) { free(C); free(SC); free(M); return -3; }
    dc_model_init(M);
    dc_dec_t D;
    if (mode == 1) dc_dec_init(&D, b, b_len);
    int64_t ap = 0, bp = 0;
    int rc = 0;
    dc_topo_t T;
    dc_ray_t R;
    int64_t px;
    topo_init(&T, W, H);
    int kind;
    while (rc == 0 && (kind = topo_next(&T, &R, &px)) != 0) {
        if (kind == 1) {
            if (mask[px]) continue;
            if (ap >= a_len) { rc = -1; break; }
            recon[px] = a[ap++];
            continue;
        }
        RUNS_BEGIN(R, SC)
            if (rc == 0) rc = dec_ray_m(a, a_len, &ap, mode, b, b_len, &bp, &D, M, C, recon, tol, eg, eg_out, &Rs);
        RUNS_END
    }
    free(C);
    free(SC);
    free(M);
    return rc;
}
