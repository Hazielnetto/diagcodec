/* Kernels AVX2 de ajuste de curvas. Compilado so com -mavx2 / /arch:AVX2; selecionado em tempo de
 * execucao por predictor.c (dc_cpu_has_avx2). Resultados identicos aos escalares (inteiros exatos). */
#include <immintrin.h>
#include <stdint.h>

#include "kernels.h"

#if defined(_MSC_VER)
#include <intrin.h>
static inline int ctz32(uint32_t m) {
    unsigned long i;
    _BitScanForward(&i, m);
    return (int)i;
}
#else
static inline int ctz32(uint32_t m) { return __builtin_ctz(m); }
#endif

static int64_t avx_count_const(const uint8_t *t, int64_t n, int64_t y0, int64_t tol) {
    const __m256i vy = _mm256_set1_epi8((char)y0), vt = _mm256_set1_epi8((char)tol);
    const __m256i zero = _mm256_setzero_si256();
    for (int64_t j = 0; j < n; j += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(t + j));
        __m256i ad = _mm256_or_si256(_mm256_subs_epu8(v, vy), _mm256_subs_epu8(vy, v));
        __m256i ok = _mm256_cmpeq_epi8(_mm256_subs_epu8(ad, vt), zero);
        uint32_t bad = ~(uint32_t)_mm256_movemask_epi8(ok);
        if (bad) {
            int64_t i = j + ctz32(bad);
            return i < n ? i : n;
        }
    }
    return n;
}

static void avx_poly_sums(const uint8_t *t, int64_t n, int64_t y0, int64_t *u, int64_t *v) {
    const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vy = _mm256_set1_epi32((int)y0);
    __m256i au = _mm256_setzero_si256(), av = _mm256_setzero_si256();
    for (int64_t j = 0; j < n; j += 8) {
        __m256i idx = _mm256_add_epi32(_mm256_set1_epi32((int)j), iota);
        __m256i x = _mm256_add_epi32(idx, _mm256_set1_epi32(1));
        __m256i d = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(t + j))), vy);
        d = _mm256_and_si256(d, _mm256_cmpgt_epi32(_mm256_set1_epi32((int)n), idx)); /* lanes < n */
        au = _mm256_add_epi32(au, _mm256_mullo_epi32(x, d));
        av = _mm256_add_epi32(av, _mm256_mullo_epi32(_mm256_mullo_epi32(x, x), d));
    }
    int32_t bu[8], bv[8];
    _mm256_storeu_si256((__m256i *)bu, au);
    _mm256_storeu_si256((__m256i *)bv, av);
    int64_t su = 0, sv = 0;
    for (int i = 0; i < 8; i++) {
        su += bu[i];
        sv += bv[i];
    }
    *u = su;
    *v = sv;
}

/* int32 sem estouro para x <= 128 e |aq|, |bq| <= 32768: 2^30 + 2^29 + 2^15 < 2^31 */
static int64_t avx_poly_verify(const uint8_t *t, int64_t from, int64_t n, int64_t y0, int64_t tol,
                               int64_t aq, int64_t bq) {
    const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vy = _mm256_set1_epi32((int)y0), vtol = _mm256_set1_epi32((int)tol);
    const __m256i vax = _mm256_set1_epi32((int)(aq * 256)), vb = _mm256_set1_epi32((int)bq);
    const __m256i c = _mm256_set1_epi32(32768), zero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    for (int64_t j = from; j < n; j += 8) {
        __m256i x = _mm256_add_epi32(_mm256_set1_epi32((int)j + 1), iota);
        __m256i p = _mm256_add_epi32(_mm256_mullo_epi32(vax, x),
                                     _mm256_mullo_epi32(vb, _mm256_mullo_epi32(x, x)));
        p = _mm256_srai_epi32(_mm256_add_epi32(p, c), 16);
        p = _mm256_max_epi32(_mm256_min_epi32(_mm256_add_epi32(p, vy), v255), zero);
        __m256i tv = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(t + j)));
        __m256i viol = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_sub_epi32(tv, p)), vtol);
        uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(viol));
        int64_t rem = n - j;
        if (rem < 8) m &= (1u << rem) - 1u;
        if (m) return j + ctz32(m);
    }
    return n;
}

void dc_install_avx2(dc_kernels_t *k) {
    k->count_const = avx_count_const;
    k->poly_sums = avx_poly_sums;
    k->poly_verify = avx_poly_verify;
}
