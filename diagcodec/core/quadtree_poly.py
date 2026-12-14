"""Variante (experimental) --exp-quadtree: quadtree de superficies polinomiais 2D, hibrida com o lscan.

Por canal, a imagem e coberta top-down por blocos quadrados B em {128, 64, 32, 16}. Um bloco totalmente dentro
da imagem vira SURFACE se um polinomio 2D de grau 0 (1 coef), 1 (3) ou 2 (6), no menor grau possivel,
reconstroi o bloco com |orig - recon| <= T no interior e <= T // 2 na borda de 1 pixel do bloco (evita degraus
entre blocos vizinhos). Blocos de 16x16 que nao fecham, blocos parciais na borda e as faixas de sobra
(W ou H nao multiplos de 16) ficam RESIDUAL: o lscan so percorre esses pixels (ver mask_tables), usando os
pixels SURFACE ja reconstruidos como vizinhos causais.

Coordenadas normalizadas em [-1, 1]^2; coeficientes em int16 (Q5). O decoder avalia o polinomio em aritmetica
inteira (base Q12), entao a reconstrucao e identica byte a byte em encoder e decoder.

Serializacao do canal: u32 n_simbolos | estrutura (2 bits por simbolo, packbits) | coeficientes int16 LE.
Simbolos (em ordem Z, so para blocos totalmente dentro da imagem): 0 = dividir (B > 16) ou RESIDUAL (B = 16);
1..3 = SURFACE de grau 0..2. Blocos parciais dividem implicitamente ate 16 e, ali, sao RESIDUAL sem simbolo.
"""
import struct

import numpy as np

from .jit import njit

SIZES = (128, 64, 32, 16)
MIN_B = SIZES[-1]
MAX_B = SIZES[0]
N_COEF = (1, 3, 6)  # grau 0, 1, 2
COEF_BITS = 5  # coeficientes em Q5
BASIS_BITS = 12  # base polinomial inteira em Q12
_SHIFT = COEF_BITS + BASIS_BITS

_TABLES: dict = {}
_RINGS: dict = {}


def _basis_float(b: int, n: int) -> np.ndarray:
    u = (2.0 * np.arange(b) - (b - 1)) / (b - 1)
    x, y = np.meshgrid(u, u)  # y varia nas linhas
    terms = (np.ones_like(x), x, y, x * x, x * y, y * y)
    return np.stack([t.ravel() for t in terms[:n]])


def tables(b: int, degree: int):
    """(pseudo-inversa float (n, B*B) so para o encoder, base inteira Q12 (n, B*B) int64)."""
    key = (b, degree)
    if key not in _TABLES:
        n = N_COEF[degree]
        phi = _basis_float(b, n)
        pinv = np.ascontiguousarray(np.linalg.pinv(phi.T))  # (n, B*B): minimos quadrados c = pinv @ bloco
        phi_int = np.rint(phi * (1 << BASIS_BITS)).astype(np.int64)
        _TABLES[key] = (pinv, phi_int)
    return _TABLES[key]


_PACKED = None


def packed_tables():
    """Tabelas para o backend nativo: (pinv de todos os B e graus em ordem SIZES x grau, base Q12 de 6 termos por B)."""
    global _PACKED
    if _PACKED is None:
        pinv = np.concatenate([tables(b, d)[0].ravel() for b in SIZES for d in range(3)])
        phi = np.concatenate([tables(b, 2)[1].ravel() for b in SIZES])
        _PACKED = (np.ascontiguousarray(pinv, dtype=np.float64), np.ascontiguousarray(phi, dtype=np.int64))
    return _PACKED


def serialize(syms: np.ndarray, coefs: np.ndarray) -> bytes:
    """u32 n_simbolos | estrutura (2 bits por simbolo, packbits) | coeficientes int16 LE."""
    arr = np.asarray(syms, dtype=np.uint8)
    bits = np.zeros(2 * len(arr), dtype=np.uint8)
    bits[0::2], bits[1::2] = arr >> 1, arr & 1
    return (struct.pack("<I", len(arr)) + np.packbits(bits).tobytes()
            + np.asarray(coefs, dtype="<i2").tobytes())


def parse(blob: bytes):
    """Inverso de serialize: (simbolos uint8, coeficientes int16). Valida so o tamanho."""
    (n_syms,) = struct.unpack_from("<I", blob, 0)
    sbytes = (2 * n_syms + 7) // 8
    if len(blob) < 4 + sbytes or (len(blob) - 4 - sbytes) % 2:
        raise ValueError("Quadtree .digc corrompida (tamanho)")
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8, count=sbytes, offset=4))[:2 * n_syms]
    syms = ((bits[0::2] << 1) | bits[1::2]).astype(np.uint8)
    return syms, np.frombuffer(blob, dtype="<i2", offset=4 + sbytes)


def _ring(b: int) -> np.ndarray:
    if b not in _RINGS:
        r = np.zeros((b, b), dtype=bool)
        r[0, :] = r[-1, :] = r[:, 0] = r[:, -1] = True
        _RINGS[b] = r
    return _RINGS[b]


def render(b: int, degree: int, cq: np.ndarray) -> np.ndarray:
    """Bloco BxB int64 a partir de coeficientes quantizados (aritmetica inteira, igual no decoder)."""
    _, phi_int = tables(b, degree)
    acc = np.asarray(cq, dtype=np.int64) @ phi_int
    return np.clip((acc + (1 << (_SHIFT - 1))) >> _SHIFT, 0, 255).reshape(b, b)


def _coef_dot_py(pinv, flat, n):
    out = np.empty(n)
    for k in range(n):
        s = 0.0
        for j in range(flat.shape[0]):
            s += pinv[k, j] * flat[j]
        out[k] = s
    return out


_coef_dot = njit(_coef_dot_py)


def fit_block(block: np.ndarray, tol: int):
    """Menor grau que fecha o bloco (interior <= T, borda de 1 pixel <= T // 2).
    Retorna (grau, cq int16, recon BxB) ou None.
    pinv @ bloco e uma soma sequencial em double (_coef_dot), a mesma do backend nativo (quadtree.c): o resultado
    nao depende da ordem de soma do BLAS, entao os dois backends geram coeficientes identicos."""
    b = block.shape[0]
    flat = np.ascontiguousarray(block.reshape(-1), dtype=np.float64)
    ring = _ring(b)
    for degree in range(3):
        pinv, _ = tables(b, degree)
        coef = _coef_dot(pinv, flat, N_COEF[degree])
        cq = np.clip(np.rint(coef * (1 << COEF_BITS)), -32768, 32767).astype(np.int16)
        rec = render(b, degree, cq)
        err = np.abs(rec - block)
        if int(err[ring].max()) <= tol // 2 and int(err[~ring].max()) <= tol:
            return degree, cq, rec
    return None


def encode_plane(plane: np.ndarray, tol: int):
    """plane (h, w) -> (blob, recon int64 (h, w), mask bool (h, w); True = SURFACE).
    recon so vale onde mask e True."""
    h, w = plane.shape
    plane = plane.astype(np.int64)
    recon = np.zeros((h, w), dtype=np.int64)
    mask = np.zeros((h, w), dtype=bool)
    syms: list = []
    coefs: list = []

    def node(x, y, b):
        if x + b <= w and y + b <= h:
            fit = fit_block(plane[y:y + b, x:x + b], tol)
            if fit is not None:
                degree, cq, rec = fit
                syms.append(degree + 1)
                coefs.append(cq)
                recon[y:y + b, x:x + b] = rec
                mask[y:y + b, x:x + b] = True
                return
            syms.append(0)
        if b > MIN_B:
            half = b // 2
            for dy in (0, half):
                for dx in (0, half):
                    if x + dx < w and y + dy < h:
                        node(x + dx, y + dy, half)

    for y0 in range(0, h, MAX_B):
        for x0 in range(0, w, MAX_B):
            node(x0, y0, MAX_B)
    bits = np.zeros(2 * len(syms), dtype=np.uint8)
    arr = np.asarray(syms, dtype=np.uint8)
    bits[0::2], bits[1::2] = arr >> 1, arr & 1
    cflat = np.concatenate(coefs).astype("<i2") if coefs else np.empty(0, dtype="<i2")
    blob = struct.pack("<I", len(syms)) + np.packbits(bits).tobytes() + cflat.tobytes()
    return blob, recon, mask


def decode_plane(blob: bytes, w: int, h: int):
    """Inverso de encode_plane: (recon int64 (h, w), mask bool (h, w))."""
    (n_syms,) = struct.unpack_from("<I", blob, 0)
    sbytes = (2 * n_syms + 7) // 8
    if len(blob) < 4 + sbytes or (len(blob) - 4 - sbytes) % 2:
        raise ValueError("Quadtree .digc corrompida (tamanho)")
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8, count=sbytes, offset=4))[:2 * n_syms]
    syms = (bits[0::2].astype(np.int64) << 1) | bits[1::2]
    cflat = np.frombuffer(blob, dtype="<i2", offset=4 + sbytes)
    recon = np.zeros((h, w), dtype=np.int64)
    mask = np.zeros((h, w), dtype=bool)
    ptr = [0, 0]  # simbolo, coeficiente

    def node(x, y, b):
        if x + b <= w and y + b <= h:
            if ptr[0] >= n_syms:
                raise ValueError("Quadtree .digc corrompida (estrutura truncada)")
            s = int(syms[ptr[0]])
            ptr[0] += 1
            if s:
                n = N_COEF[s - 1]
                if ptr[1] + n > len(cflat):
                    raise ValueError("Quadtree .digc corrompida (coeficientes truncados)")
                recon[y:y + b, x:x + b] = render(b, s - 1, cflat[ptr[1]:ptr[1] + n])
                mask[y:y + b, x:x + b] = True
                ptr[1] += n
                return
        if b > MIN_B:
            half = b // 2
            for dy in (0, half):
                for dx in (0, half):
                    if x + dx < w and y + dy < h:
                        node(x + dx, y + dy, half)

    for y0 in range(0, h, MAX_B):
        for x0 in range(0, w, MAX_B):
            node(x0, y0, MAX_B)
    if ptr[0] != n_syms or ptr[1] != len(cflat):
        raise ValueError("Quadtree .digc corrompida (tamanho)")
    return recon, mask


class MaskedTables:
    """Tabelas do lscan restritas aos pixels RESIDUAL. Mesmos atributos de topology.Tables."""

    def __init__(self, base, mask_flat: np.ndarray):
        kinds, starts, lens, prevs = [], [], [], []
        parts = {k: [] for k in ("cur", "aidx", "apidx", "anidx", "has")}
        pos = 0

        def add(kind, prev, s, e):
            nonlocal pos
            kinds.append(kind)
            starts.append(pos)
            lens.append(e - s)
            prevs.append(prev)
            for k in parts:
                parts[k].append(getattr(base, k)[s:e])
            pos += e - s

        for it in range(base.n_items):
            s = int(base.starts[it])
            n = int(base.lens[it])
            if base.kinds[it] == 0:
                if not mask_flat[base.cur[s]]:
                    add(0, int(base.prevs[it]), s, s + 1)
                continue
            keep = (~mask_flat[base.cur[s:s + n]]).astype(np.int8)
            d = np.diff(np.concatenate(([0], keep, [0])))
            for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                # corrida de RESIDUAL: prev e o pixel anterior no raio (SURFACE ja reconstruido) ou o prev original
                prev = int(base.prevs[it]) if a == 0 else int(base.cur[s + a - 1])
                add(1, prev, s + int(a), s + int(e))
        i32 = lambda x: np.concatenate(x).astype(np.int32) if x else np.empty(0, dtype=np.int32)  # noqa: E731
        self.kinds = np.array(kinds, dtype=np.int64)
        self.starts = np.array(starts, dtype=np.int64)
        self.lens = np.array(lens, dtype=np.int64)
        self.prevs = np.array(prevs, dtype=np.int64)
        self.cur, self.aidx, self.apidx, self.anidx = (i32(parts[k]) for k in ("cur", "aidx", "apidx", "anidx"))
        self.has = (np.concatenate(parts["has"]).astype(np.uint8) if parts["has"]
                    else np.empty(0, dtype=np.uint8))
        self.n_items = len(kinds)
        self.has_ref = np.zeros(self.n_items, dtype=bool)  # sem modo delta (--inter) com a quadtree
        self.ref_prevs = np.zeros(self.n_items, dtype=np.int64)
        self.refidx = np.full(len(self.cur), -1, dtype=np.int32)
        self.n_flags = 0
