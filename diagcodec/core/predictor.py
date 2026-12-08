"""Nucleo numerico (compilavel com Numba): modelo de reconstrucao inteiro, ajuste de curvas,
preditor 2D e quantizacao de residuos. Tudo em int64 / arrays planos.

Convencao dos arrays por raio (fatias dos arrays planos de topology.build_tables):
  cur  indices planos dos pixels do raio; aidx/apidx/anidx vizinhos A, AP, AN; has[i]=0 sem vizinhos.
"""
import math

import numpy as np

from .entropy import CTX_OF_GRAD
from .jit import njit

MAX_L = 8191  # maior corrida de residuos / comprimento codificavel por pacote
MAX_CURVE_LEN = 128  # teto de busca das curvas (const/linear/quadratica); so afeta o encoder


@njit
def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


@njit
def pred_at(y0, a_q8, b_q16, x, lo):
    """Pixel x (1..L) do segmento: aritmetica inteira identica em encoder e decoder."""
    v = y0 + ((a_q8 * x * 256 + b_q16 * x * x + 32768) >> 16)
    return lo if v < lo else 255 if v > 255 else v


# ----------------------------- ajuste de curvas ---------------------------
@njit
def count_const(t, s, rest, y0, tol):
    n = min(rest, MAX_CURVE_LEN)
    i = 0
    while i < n and abs(t[s + i] - y0) <= tol:
        i += 1
    return i


@njit
def fit_linear_int(t, s, rest, y0, tol, lo):
    """Inclinacao inteira d = t[s]-y0 (|d| <= 127). Retorna (a_q8, L); L=0 se inviavel."""
    d = t[s] - y0
    if d == 0 or d > 127 or d < -127:
        return 0, 0
    a = d * 256
    n = min(rest, MAX_CURVE_LEN)
    i = 0
    while i < n and abs(t[s + i] - pred_at(y0, a, 0, i + 1, lo)) <= tol:
        i += 1
    return a, i


@njit
def try_fit(t, s, y0, tol, degree, n, lo):
    """Minimos quadrados ancorado em y0 sobre n pontos, coeficientes quantizados (Q8/Q16)."""
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    u = 0.0
    v = 0.0
    for i in range(n):
        x = float(i + 1)
        d = float(t[s + i] - y0)
        x2 = x * x
        s2 += x2
        s3 += x2 * x
        s4 += x2 * x2
        u += x * d
        v += x2 * d
    if degree == 1:
        a = u / s2
        b = 0.0
    else:
        det = s2 * s4 - s3 * s3
        if abs(det) < 1e-9:
            return False, 0, 0
        a = (u * s4 - v * s3) / det
        b = (v * s2 - u * s3) / det
    aq = min(32767, max(-32768, int(math.floor(a * 256.0 + 0.5))))
    bq = min(32767, max(-32768, int(math.floor(b * 65536.0 + 0.5))))
    for i in range(n):
        if abs(t[s + i] - pred_at(y0, aq, bq, i + 1, lo)) > tol:
            return False, 0, 0
    return True, aq, bq


@njit
def fit_poly(t, s, rest, y0, tol, degree, lo):
    """Maior L (crescimento exponencial + bissecao + extensao). Retorna (ok, a_q8, b_q16, L)."""
    n_max = min(rest, MAX_CURVE_LEN)
    mn = 4 if degree == 1 else 6
    if n_max < mn:
        return False, 0, 0, 0
    ok, a, b = try_fit(t, s, y0, tol, degree, mn, lo)
    if not ok:
        return False, 0, 0, 0
    n = mn
    while n < n_max:
        m = min(n * 2, n_max)
        ok2, a2, b2 = try_fit(t, s, y0, tol, degree, m, lo)
        if ok2:
            a, b, n = a2, b2, m
            continue
        lo_b = n
        hi_b = m
        while hi_b - lo_b > 1:
            mid = (lo_b + hi_b) // 2
            ok3, a3, b3 = try_fit(t, s, y0, tol, degree, mid, lo)
            if ok3:
                a, b, lo_b = a3, b3, mid
            else:
                hi_b = mid
        n = lo_b
        break
    i = n
    while i < n_max and abs(t[s + i] - pred_at(y0, a, b, i + 1, lo)) <= tol:
        i += 1
    return True, a, b, i


# ----------------------------- preditor 2D --------------------------------
@njit
def pred2d(p, a, ap, an):
    """p = anterior no raio, a = across, ap = across-anterior, an = across-seguinte."""
    if p >= a:
        mx = p
        mn = a
    else:
        mx = a
        mn = p
    if ap >= mx:
        med = mn
    elif ap <= mn:
        med = mx
    else:
        med = p + a - ap
    return (3 * med + ((p + an) >> 1)) >> 2


@njit
def ctx_pred(recon, cur, aidx, apidx, anidx, has, prev, i, eg, use_eg):
    """Predicao 2D do pixel i do raio (so le pixels ja reconstruidos) e contexto 0..7.
    eg (erro de predicao do canal G) ajusta a predicao de R e B."""
    p = recon[prev] if i == 0 else recon[cur[i - 1]]
    ctx = 0
    if has[i]:
        a = recon[aidx[i]]
        ap = recon[apidx[i]]
        an = recon[anidx[i]]
        ctx = CTX_OF_GRAD[abs(p - ap) + abs(a - ap) + abs(a - an)]
        p = pred2d(p, a, ap, an)
    if use_eg:
        p = clip(p + eg[cur[i]], 0, 255)
    return p, ctx


@njit
def quantize_residual(v, pred, tol):
    """Retorna (eq, reconstruido). tol=0: modular (exato); tol>0: passo 2T+1 (erro <= T)."""
    e = v - pred
    if tol == 0:
        eq = ((e + 128) & 255) - 128
        return eq, (pred + eq) & 255
    s = 2 * tol + 1
    eq = (e + tol) // s
    return eq, clip(pred + eq * s, 0, 255)


@njit
def dequantize_residual(eq, pred, tol):
    if tol == 0:
        return (pred + eq) & 255
    return clip(pred + eq * (2 * tol + 1), 0, 255)


@njit
def zigzag(eq):
    return 2 * eq if eq >= 0 else -2 * eq - 1


@njit
def unzigzag(u):
    return u >> 1 if u % 2 == 0 else -((u + 1) >> 1)


@njit
def cost_cum(orig, recon, cur, aidx, apidx, anidx, has, prev, tol, eg, use_eg):
    """Bits acumulados estimados de codificar cada pixel por residuo (vizinhos originais)."""
    n = len(cur)
    cum = np.zeros(n + 1)
    p = recon[prev]
    for i in range(n):
        v = orig[cur[i]]
        pr = p
        if has[i]:
            pr = pred2d(p, orig[aidx[i]], orig[apidx[i]], orig[anidx[i]])
        if use_eg:
            pr = clip(pr + eg[cur[i]], 0, 255)
        e = v - pr
        eq = e if tol == 0 else (e + tol) // (2 * tol + 1)
        cum[i + 1] = cum[i] + 2.0 + math.log2(1.0 + abs(eq))
        p = v
    return cum


@njit
def error_plane(recon, kinds, starts, lens, prevs, cur, aidx, apidx, anidx, has):
    """eg = recon - P2D(recon) (erro total de predicao, vale para formula ou residuo)."""
    eg = np.zeros(len(recon), dtype=np.int64)
    for it in range(len(kinds)):
        if kinds[it] == 0:
            continue
        s = starts[it]
        p = recon[prevs[it]]
        for j in range(lens[it]):
            i = s + j
            pr = p
            if has[i]:
                pr = pred2d(p, recon[aidx[i]], recon[apidx[i]], recon[anidx[i]])
            eg[cur[i]] = recon[cur[i]] - pr
            p = recon[cur[i]]
    return eg
