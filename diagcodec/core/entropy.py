"""Coder aritmetico (range coder estilo LZMA) adaptativo, 8 contextos x 32 simbolos.

Simbolos 0..30 = valor zigzag; 31 = escape, seguido de (u - 31) como byte uniforme.
O contexto vem do gradiente local ja reconstruido (ver predictor.ctx_pred).
Estado do decoder: int64[3] = (pos, rng, code). Modelo: freq int64[8,32], total int64[8].
"""
import numpy as np

from .jit import njit

NCTX = 8
NSYM = 32
ESC = NSYM - 1
INC = 24
LIMIT = 1 << 16
TOP = 1 << 24

# gradiente |P-AP|+|A-AP|+|A-AN| (0..765) -> bucket 0..7
_EDGES = (0, 2, 5, 9, 15, 25, 45)
CTX_OF_GRAD = np.array([sum(g > e for e in _EDGES) for g in range(766)], dtype=np.int64)


def new_model():
    return np.ones((NCTX, NSYM), dtype=np.int64), np.full(NCTX, NSYM, dtype=np.int64)


@njit
def _update(freq, total, ctx, sym):
    freq[ctx, sym] += INC
    total[ctx] += INC
    if total[ctx] > LIMIT:
        t = 0
        for i in range(NSYM):
            freq[ctx, i] = (freq[ctx, i] + 1) >> 1
            t += freq[ctx, i]
        total[ctx] = t


# ----------------------------- encoder ------------------------------------
# st = [low, rng, cache, cache_size, outpos]
@njit
def _shift_low(st, out):
    if st[0] < 0xFF000000 or st[0] > 0xFFFFFFFF:
        carry = st[0] >> 32
        temp = st[2]
        while True:
            out[st[4]] = (temp + carry) & 0xFF
            st[4] += 1
            temp = 0xFF
            st[3] -= 1
            if st[3] == 0:
                break
        st[2] = (st[0] >> 24) & 0xFF
    st[3] += 1
    st[0] = (st[0] & 0x00FFFFFF) << 8


@njit
def _code(st, out, cum, freq, total):
    r = st[1] // total
    st[0] += r * cum
    st[1] = r * freq
    while st[1] < TOP:
        st[1] <<= 8
        _shift_low(st, out)


@njit
def encode_symbols_nb(ctxs, us):
    n = len(us)
    out = np.zeros(4 * n + 32, dtype=np.uint8)
    st = np.zeros(5, dtype=np.int64)
    st[1] = 0xFFFFFFFF
    st[3] = 1
    freq = np.ones((NCTX, NSYM), dtype=np.int64)
    total = np.full(NCTX, NSYM, dtype=np.int64)
    for k in range(n):
        ctx = np.int64(ctxs[k])
        u = np.int64(us[k])
        sym = u if u < ESC else ESC
        cum = 0
        for j in range(sym):
            cum += freq[ctx, j]
        _code(st, out, cum, freq[ctx, sym], total[ctx])
        _update(freq, total, ctx, sym)
        if sym == ESC:
            _code(st, out, u - ESC, 1, 256)
    for _ in range(5):
        _shift_low(st, out)
    return out[:st[4]]


def encode_symbols(ctxs: bytes, us: bytes) -> bytes:
    return encode_symbols_nb(np.frombuffer(ctxs, dtype=np.uint8),
                             np.frombuffer(us, dtype=np.uint8)).tobytes()


# ----------------------------- decoder ------------------------------------
@njit
def _next_byte(st, data):
    b = 0
    if st[0] < len(data):
        b = np.int64(data[st[0]])
    st[0] += 1
    return b


@njit
def rc_init(data):
    st = np.zeros(3, dtype=np.int64)
    st[0] = 1  # primeiro byte e sempre 0
    st[1] = 0xFFFFFFFF
    for _ in range(4):
        st[2] = (st[2] << 8) | _next_byte(st, data)
    return st


@njit
def _norm(st, data):
    while st[1] < TOP:
        st[1] <<= 8
        st[2] = (st[2] << 8) | _next_byte(st, data)


@njit
def rc_get(st, data, freq, total, ctx):
    r = st[1] // total[ctx]
    v = st[2] // r
    cum = 0
    sym = 0
    while cum + freq[ctx, sym] <= v:
        cum += freq[ctx, sym]
        sym += 1
    st[2] -= r * cum
    st[1] = r * freq[ctx, sym]
    _norm(st, data)
    _update(freq, total, ctx, sym)
    if sym == ESC:
        r = st[1] // 256
        v = st[2] // r
        st[2] -= r * v
        st[1] = r
        _norm(st, data)
        return ESC + v
    return sym


class Decoder:
    def __init__(self, data: bytes):
        self.data = np.frombuffer(data, dtype=np.uint8).copy()
        self.st = rc_init(self.data)
        self.freq, self.total = new_model()

    def get(self, ctx) -> int:
        return int(rc_get(self.st, self.data, self.freq, self.total, ctx))
