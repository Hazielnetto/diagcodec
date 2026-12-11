"""Topologia de Fibonacci estatica (Fase A, experimental): particionamento recursivo de (W, H).

Mesmo contrato de `topology.Tables` (itens anchor/ray, arrays planos), sem modo delta.
Ordem (LIFO): bloco f x f linha a linha, Nordeste, Sudoeste, Sudeste. f = maior Fibonacci <= min(alt, larg).
Vizinhos A/AP/AN so valem se ja visitados; fallback deterministico: AP, AN -> A; sem A -> has=0.
Ponto de partida de cada linha (prev): esquerda se visitada, senao pixel acima, senao ancora.
"""
import numpy as np

from .topology import Tables

FIBS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233)


def _fib_le(n: int) -> int:
    f = 1
    for v in FIBS:
        if v <= n:
            f = v
    return f


class FibTables(Tables):
    def __init__(self, width: int, height: int):
        w, h = width, height
        vis = np.zeros((h, w), dtype=bool)
        kinds, starts, lens, prevs = [], [], [], []
        cur = []
        pos = 0
        stack = [(0, h, 0, w)]
        while stack:
            y0, y1, x0, x1 = stack.pop()
            if y1 <= y0 or x1 <= x0:
                continue
            f = _fib_le(min(y1 - y0, x1 - x0))
            for r in range(y0, y0 + f):
                c0 = x0
                if x0 > 0 and vis[r, x0 - 1]:
                    prev = r * w + x0 - 1
                elif r > 0 and vis[r - 1, x0]:
                    prev = (r - 1) * w + x0
                else:
                    kinds.append(0)
                    starts.append(pos)
                    lens.append(1)
                    prevs.append(r * w + x0)
                    cur.append(np.array([r * w + x0], dtype=np.int32))
                    pos += 1
                    c0 = x0 + 1
                    prev = r * w + x0
                n = x0 + f - c0
                if n > 0:
                    kinds.append(1)
                    starts.append(pos)
                    lens.append(n)
                    prevs.append(prev)
                    cur.append(np.arange(r * w + c0, r * w + c0 + n, dtype=np.int32))
                    pos += n
                vis[r, x0:x0 + f] = True
            stack.append((y0 + f, y1, x0 + f, x1))  # Sudeste
            stack.append((y0 + f, y1, x0, x0 + f))  # Sudoeste
            stack.append((y0, y0 + f, x0 + f, x1))  # Nordeste (processado primeiro)
        cur_a = np.concatenate(cur)
        t = np.empty(h * w, dtype=np.int32)
        t[cur_a] = np.arange(h * w, dtype=np.int32)
        r_, c_ = np.divmod(cur_a, w)
        tc = np.arange(h * w, dtype=np.int32)
        a = cur_a - w
        ap = a - 1
        an = a + 1
        ok_a = (r_ > 0) & (t[np.maximum(a, 0)] < tc)
        ok_ap = ok_a & (c_ > 0) & (t[np.maximum(ap, 0)] < tc)
        ok_an = ok_a & (c_ < w - 1) & (t[np.minimum(an, h * w - 1)] < tc)
        self.cur = cur_a
        self.aidx = np.where(ok_a, a, 0).astype(np.int32)
        self.apidx = np.where(ok_ap, ap, self.aidx).astype(np.int32)
        self.anidx = np.where(ok_an, an, self.aidx).astype(np.int32)
        self.has = ok_a.astype(np.uint8)
        self.refidx = np.full(h * w, -1, dtype=np.int32)
        self.kinds = np.array(kinds, dtype=np.int64)
        self.starts = np.array(starts, dtype=np.int64)
        self.lens = np.array(lens, dtype=np.int64)
        self.prevs = np.array(prevs, dtype=np.int64)
        self.has_ref = np.zeros(len(kinds), dtype=bool)
        self.ref_prevs = np.zeros(len(kinds), dtype=np.int64)
        self.n_items = len(kinds)
        self.n_flags = 0


_CACHE: dict = {}


def build_tables_fib(width: int, height: int) -> FibTables:
    key = (width, height)
    if key not in _CACHE:
        _CACHE[key] = FibTables(width, height)
    return _CACHE[key]
