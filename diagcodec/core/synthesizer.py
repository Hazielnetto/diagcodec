"""Segmentacao hibrida de um raio: formulas (const/linear/quadratica) + corridas de residuo 2D.

Modo absoluto: formulas ajustam os pixels. Modo delta (Camada 2): formulas ajustam
D = pixel - ref (ref = vizinho reconstruido do esquadro k-1).
Pixels fora de formulas sao codificados por residuo do preditor 2D (tipo LIT); os bytes dos
residuos (zigzag) vao para o stream B, e o pacote LIT leva so o comprimento.
Compilavel com Numba (arrays planos int64).
"""
import numpy as np

from .entropy import rc_get
from .jit import njit
from .predictor import (MAX_L, clip, cost_cum, count_const, ctx_pred, dequantize_residual,
                        fit_linear_int, fit_poly, pred_at, quantize_residual, unzigzag, zigzag)

CONST, LIN, QUAD, LIT = 0, 1, 2, 3
PAYLOAD_BYTES = (0, 2, 4)


@njit
def header_bytes(length):
    return 1 if length <= 31 else 2


@njit
def _saving(cum, i, length, kind):
    # +1: cabecalho da proxima corrida de residuos
    cost = header_bytes(length) + (0 if kind == 0 else 2 if kind == 1 else 4) + 1
    return (cum[i + length] - cum[i]) / 8.0 - cost


@njit
def _bias_ok(target, s, length, y0, a, b, lo, blim):
    """Variante --exp-curve-bias: rejeita formula com |erro medio| > blim no segmento (blim < 0: sem limite)."""
    if blim < 0:
        return True
    acc = 0
    for j in range(length):
        acc += target[s + j] - pred_at(y0, a, b, j + 1, lo)
    return abs(acc) <= blim * length


@njit
def segment_ray(orig, recon, cur, aidx, apidx, anidx, has, prev, tol, degree,
                refidx, use_ref, ref_prev, eg, use_eg, ctol=-1, blim=-1):
    """Codifica o raio e escreve a reconstrucao em `recon`.

    ctol: tolerancia das formulas (variante --exp-curve-tol; <0 = tol). blim: variante --exp-curve-bias.
    As duas so mudam as escolhas do encoder; o formato e o decoder sao os mesmos.
    Retorna (kinds, lens, aq, bq, npk, resid, ctxs, nres); so os primeiros npk/nres valem."""
    n = len(cur)
    kinds = np.empty(n, dtype=np.int64)
    lens = np.empty(n, dtype=np.int64)
    aqs = np.empty(n, dtype=np.int64)
    bqs = np.empty(n, dtype=np.int64)
    resid = np.empty(n, dtype=np.uint8)
    ctxs = np.empty(n, dtype=np.uint8)
    npk = 0
    nres = 0
    target = np.empty(n, dtype=np.int64)
    refv = np.zeros(n, dtype=np.int64)
    if use_ref:
        lo = -255
        y0 = recon[prev] - recon[ref_prev]
        for i in range(n):
            refv[i] = recon[refidx[i]]
            target[i] = orig[cur[i]] - refv[i]
    else:
        lo = 0
        y0 = recon[prev]
        for i in range(n):
            target[i] = orig[cur[i]]
    cum = cost_cum(orig, recon, cur, aidx, apidx, anidx, has, prev, tol, eg, use_eg)
    ft = tol if ctol < 0 else ctol

    run = 0
    i = 0
    while i < n:
        rest = n - i
        best_sav = 0.0
        best_len = 0
        best_kind = 0
        best_a = 0
        best_b = 0

        lc = count_const(target, i, rest, y0, ft)
        if lc > 0:
            sav = _saving(cum, i, lc, CONST)
            if sav > 0 and sav > best_sav and _bias_ok(target, i, lc, y0, 0, 0, lo, blim):
                best_sav, best_len, best_kind, best_a, best_b = sav, lc, CONST, 0, 0
        if degree >= 1:
            a, ll = fit_linear_int(target, i, rest, y0, ft, lo)
            if ll > 0:
                sav = _saving(cum, i, ll, LIN)
                if sav > 0 and sav > best_sav and _bias_ok(target, i, ll, y0, a, 0, lo, blim):
                    best_sav, best_len, best_kind, best_a, best_b = sav, ll, LIN, a, 0
            for deg in range(1, degree + 1):
                ok, a, b, ll = fit_poly(target, i, rest, y0, ft, deg, lo)
                if ok:
                    kd = LIN if deg == 1 else QUAD
                    sav = _saving(cum, i, ll, kd)
                    if sav > 0 and sav > best_sav and _bias_ok(target, i, ll, y0, a, b, lo, blim):
                        best_sav, best_len, best_kind, best_a, best_b = sav, ll, kd, a, b

        if best_len > 0:
            while run > 0:  # fecha a corrida de residuos pendente
                length = min(run, MAX_L)
                kinds[npk] = LIT
                lens[npk] = length
                aqs[npk] = 0
                bqs[npk] = 0
                npk += 1
                run -= length
            for j in range(best_len):
                pv = pred_at(y0, best_a, best_b, j + 1, lo)
                recon[cur[i + j]] = clip(refv[i + j] + pv, 0, 255) if use_ref else pv
            y0 = pred_at(y0, best_a, best_b, best_len, lo)
            kinds[npk] = best_kind
            lens[npk] = best_len
            aqs[npk] = best_a
            bqs[npk] = best_b
            npk += 1
            i += best_len
        else:
            p, ctx = ctx_pred(recon, cur, aidx, apidx, anidx, has, prev, i, eg, use_eg)
            eq, rv = quantize_residual(orig[cur[i]], p, tol)
            recon[cur[i]] = rv
            resid[nres] = zigzag(eq)
            ctxs[nres] = ctx
            nres += 1
            run += 1
            y0 = rv - refv[i] if use_ref else rv
            i += 1
    while run > 0:
        length = min(run, MAX_L)
        kinds[npk] = LIT
        lens[npk] = length
        aqs[npk] = 0
        bqs[npk] = 0
        npk += 1
        run -= length
    return kinds, lens, aqs, bqs, npk, resid, ctxs, nres


@njit
def decode_ray(a, ap, recon, cur, aidx, apidx, anidx, has, prev, tol, delta, refidx, ref_prev,
               eg, use_eg, mode, b, st, freq, total):
    """Decodifica um raio. a = stream A (uint8), ap = posicao; b/st/freq/total = stream B.
    mode 0: b sao os zigzag crus (st[0] = indice); mode 1: coder aritmetico. Retorna novo ap."""
    n = len(cur)
    lo = -255 if delta else 0
    y0 = recon[prev] - (recon[ref_prev] if delta else 0)
    done = 0
    while done < n:
        first = np.int64(a[ap])
        ap += 1
        kind = first >> 6
        length = first & 31
        if first & 0x20:
            length |= np.int64(a[ap]) << 5
            ap += 1
        aq = 0
        bq = 0
        if kind == LIN or kind == QUAD:
            aq = np.int64(a[ap]) | (np.int64(a[ap + 1]) << 8)
            if aq >= 32768:
                aq -= 65536
            ap += 2
            if kind == QUAD:
                bq = np.int64(a[ap]) | (np.int64(a[ap + 1]) << 8)
                if bq >= 32768:
                    bq -= 65536
                ap += 2
        if kind == LIT:
            for j in range(length):
                i = done + j
                p, ctx = ctx_pred(recon, cur, aidx, apidx, anidx, has, prev, i, eg, use_eg)
                if mode == 1:
                    u = rc_get(st, b, freq, total, ctx)
                else:
                    u = np.int64(b[st[0]])
                    st[0] += 1
                recon[cur[i]] = dequantize_residual(unzigzag(u), p, tol)
            y0 = recon[cur[done + length - 1]]
            if delta:
                y0 -= recon[refidx[done + length - 1]]
        else:
            for j in range(length):
                pv = pred_at(y0, aq, bq, j + 1, lo)
                i = done + j
                recon[cur[i]] = clip(recon[refidx[i]] + pv, 0, 255) if delta else pv
            y0 = pred_at(y0, aq, bq, length, lo)
        done += length
    return ap