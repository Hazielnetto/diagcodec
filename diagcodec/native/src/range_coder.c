#include "../include/diagcodec_native.h"
#include "range_coder.h"

DC_API int dc_abi_version(void) { return DC_ABI_VERSION; }

DC_API int64_t dc_range_encode(const uint8_t *ctxs, const uint8_t *us, int64_t n,
                               uint8_t *out, int64_t cap) {
    dc_model_t m;
    dc_enc_t e;
    dc_model_init(&m);
    dc_enc_init(&e, out, cap);
    for (int64_t k = 0; k < n; k++) {
        if (ctxs[k] >= DC_NCTX) return -2;
        dc_enc_symbol(&e, &m, ctxs[k], us[k]);
    }
    dc_enc_finish(&e);
    return e.overflow ? -1 : e.pos;
}

DC_API int64_t dc_range_decode(const uint8_t *data, int64_t len, const uint8_t *ctxs,
                               int64_t n, uint8_t *us_out) {
    dc_model_t m;
    dc_dec_t d;
    dc_model_init(&m);
    dc_dec_init(&d, data, len);
    for (int64_t k = 0; k < n; k++) {
        if (ctxs[k] >= DC_NCTX) return -2;
        us_out[k] = (uint8_t)dc_dec_symbol(&d, &m, ctxs[k]);
    }
    return n;
}
