/* Range coder estilo LZMA, 8 contextos x 32 simbolos. Espelha core/entropy.py bit a bit.
 * Funcoes static inline: reutilizadas pelo predictor nativo sem custo de chamada. */
#ifndef DC_RANGE_CODER_H
#define DC_RANGE_CODER_H

#include <stdint.h>

#define DC_NCTX 8
#define DC_NSYM 32
#define DC_ESC 31
#define DC_INC 24u
#define DC_LIMIT 65536u
#define DC_TOP (1u << 24)

#if defined(_MSC_VER)
#define DC_ALIGN64 __declspec(align(64))
#else
#define DC_ALIGN64 __attribute__((aligned(64)))
#endif

typedef struct DC_ALIGN64 {
    uint32_t freq[DC_NCTX][DC_NSYM]; /* uint32: uma frequencia pode chegar a 65536 */
    uint32_t total[DC_NCTX];
} dc_model_t;

static inline void dc_model_init(dc_model_t *m) {
    for (int c = 0; c < DC_NCTX; c++) {
        for (int s = 0; s < DC_NSYM; s++) m->freq[c][s] = 1;
        m->total[c] = DC_NSYM;
    }
}

static inline void dc_model_update(dc_model_t *m, int ctx, int sym) {
    m->freq[ctx][sym] += DC_INC;
    m->total[ctx] += DC_INC;
    if (m->total[ctx] > DC_LIMIT) {
        uint32_t t = 0;
        for (int i = 0; i < DC_NSYM; i++) {
            m->freq[ctx][i] = (m->freq[ctx][i] + 1) >> 1;
            t += m->freq[ctx][i];
        }
        m->total[ctx] = t;
    }
}

/* ----------------------------- encoder ----------------------------- */
typedef struct {
    uint64_t low;
    uint64_t cache_size;
    uint32_t range;
    uint8_t cache;
    int overflow;
    uint8_t *out;
    int64_t pos, cap;
} dc_enc_t;

static inline void dc_enc_init(dc_enc_t *e, uint8_t *out, int64_t cap) {
    e->low = 0;
    e->range = 0xFFFFFFFFu;
    e->cache = 0;
    e->cache_size = 1;
    e->overflow = 0;
    e->out = out;
    e->pos = 0;
    e->cap = cap;
}

static inline void dc_enc_put(dc_enc_t *e, uint8_t b) {
    if (e->pos < e->cap) e->out[e->pos] = b;
    else e->overflow = 1;
    e->pos++;
}

static inline void dc_enc_shift_low(dc_enc_t *e) {
    if (e->low < 0xFF000000ull || e->low > 0xFFFFFFFFull) {
        uint8_t carry = (uint8_t)(e->low >> 32);
        uint8_t temp = e->cache;
        do {
            dc_enc_put(e, (uint8_t)(temp + carry));
            temp = 0xFF;
        } while (--e->cache_size);
        e->cache = (uint8_t)((e->low >> 24) & 0xFF);
    }
    e->cache_size++;
    e->low = (e->low & 0x00FFFFFFull) << 8;
}

static inline void dc_enc_code(dc_enc_t *e, uint32_t cum, uint32_t freq, uint32_t total) {
    uint32_t r = e->range / total;
    e->low += (uint64_t)r * cum;
    e->range = r * freq;
    while (e->range < DC_TOP) {
        e->range <<= 8;
        dc_enc_shift_low(e);
    }
}

static inline void dc_enc_symbol(dc_enc_t *e, dc_model_t *m, int ctx, int u) {
    int sym = u < DC_ESC ? u : DC_ESC;
    uint32_t cum = 0;
    for (int j = 0; j < sym; j++) cum += m->freq[ctx][j];
    dc_enc_code(e, cum, m->freq[ctx][sym], m->total[ctx]);
    dc_model_update(m, ctx, sym);
    if (sym == DC_ESC) dc_enc_code(e, (uint32_t)(u - DC_ESC), 1, 256);
}

static inline void dc_enc_finish(dc_enc_t *e) {
    for (int i = 0; i < 5; i++) dc_enc_shift_low(e);
}

/* ----------------------------- decoder ----------------------------- */
typedef struct {
    const uint8_t *data;
    int64_t len, pos;
    uint32_t range, code;
} dc_dec_t;

static inline uint32_t dc_dec_next(dc_dec_t *d) {
    uint32_t b = d->pos < d->len ? d->data[d->pos] : 0u;
    d->pos++;
    return b;
}

static inline void dc_dec_init(dc_dec_t *d, const uint8_t *data, int64_t len) {
    d->data = data;
    d->len = len;
    d->pos = 1; /* primeiro byte e sempre 0 */
    d->range = 0xFFFFFFFFu;
    d->code = 0;
    for (int i = 0; i < 4; i++) d->code = (d->code << 8) | dc_dec_next(d);
}

static inline void dc_dec_norm(dc_dec_t *d) {
    while (d->range < DC_TOP) {
        d->range <<= 8;
        d->code = (d->code << 8) | dc_dec_next(d);
    }
}

static inline int dc_dec_symbol(dc_dec_t *d, dc_model_t *m, int ctx) {
    uint32_t r = d->range / m->total[ctx];
    uint32_t v = d->code / r;
    uint32_t cum = 0;
    int sym = 0;
    while (sym < DC_ESC && cum + m->freq[ctx][sym] <= v) {
        cum += m->freq[ctx][sym];
        sym++;
    }
    d->code -= r * cum;
    d->range = r * m->freq[ctx][sym];
    dc_dec_norm(d);
    dc_model_update(m, ctx, sym);
    if (sym == DC_ESC) {
        r = d->range / 256;
        v = d->code / r;
        d->code -= r * v;
        d->range = r;
        dc_dec_norm(d);
        if (v > 255) v = 255; /* so ocorre em fluxo corrompido */
        return DC_ESC + (int)v;
    }
    return sym;
}

#endif
