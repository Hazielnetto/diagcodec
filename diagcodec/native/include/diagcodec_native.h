/* ABI C exportada para ctypes (core/native_bridge.py). Incrementar DC_ABI_VERSION a cada mudanca. */
#ifndef DIAGCODEC_NATIVE_H
#define DIAGCODEC_NATIVE_H

#include <stdint.h>

#define DC_ABI_VERSION 4

/* flags de dc_encode_channel / dc_decode_channel */
#define DC_FLAG_VT 1 /* variante: raios verticais em espaco transposto (saida identica ao padrao) */

#if defined(_WIN32)
#define DC_API __declspec(dllexport)
#else
#define DC_API __attribute__((visibility("default")))
#endif

DC_API int dc_abi_version(void);

/* Range coder de 8 contextos (identico a core/entropy.py).
 * encode: devolve bytes escritos, -1 se `cap` for insuficiente, -2 se algum ctx > 7.
 *         `cap` seguro: 4 * n + 32 (mesmo limite do coder Python).
 * decode: contextos fornecidos pelo chamador (uso em teste); devolve n, -2 se ctx > 7. */
DC_API int64_t dc_range_encode(const uint8_t *ctxs, const uint8_t *us, int64_t n,
                               uint8_t *out, int64_t cap);
DC_API int64_t dc_range_decode(const uint8_t *data, int64_t len, const uint8_t *ctxs,
                               int64_t n, uint8_t *us_out);

/* Canal inteiro pela varredura lscan, sem modo delta. Imagens com W*H < 2^31.
 * encode: `eg` = plano de erro do canal G (int16, H*W) ou NULL; `log2tab` = 256 doubles,
 *         log2tab[m] = log2(1 + m). a_out: cap seguro W*H + 65536; res_out/ctx_out: W*H.
 *         counts[0]=bytes do stream A, [1]=residuos, [2]=pacotes, [3]=raios. Retorna 0 ou <0.
 * curve_tol: tolerancia das formulas (<0 = tol); curve_bias: |erro medio| maximo de uma formula (<0 = sem limite).
 *   Variantes experimentais so do encoder: o decoder e o formato nao mudam.
 * eg_out (opcional, int16 H*W zerado): recebe recon - P2D(recon), igual a dc_error_plane, na mesma passada.
 * decode: mode 0 = residuos crus em `b`, mode 1 = range coder. recon chega zerado. */
DC_API int dc_encode_channel(const uint8_t *orig, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                             int32_t degree, const int16_t *eg, const double *log2tab,
                             uint8_t *a_out, int64_t a_cap, uint8_t *res_out, uint8_t *ctx_out,
                             int64_t *counts, int16_t *eg_out, int32_t flags, int32_t curve_tol,
                             int32_t curve_bias);
DC_API int dc_decode_channel(const uint8_t *a, int64_t a_len, int32_t mode, const uint8_t *b,
                             int64_t b_len, uint8_t *recon, int32_t W, int32_t H, int32_t tol,
                             const int16_t *eg, int16_t *eg_out, int32_t flags);
/* eg = recon - P2D(recon); `eg` chega zerado (ancoras ficam em 0). */
DC_API int dc_error_plane(const uint8_t *recon, int32_t W, int32_t H, int16_t *eg);

/* Kernels de ajuste de curvas: 0 = escalar, 1 = AVX2. DGC_NO_AVX2=1 forca escalar na inicializacao. */
DC_API int dc_active_kernels(void);
DC_API int dc_force_kernels(int avx2);

#endif
