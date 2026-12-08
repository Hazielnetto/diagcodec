"""Varredura em esquadro [k,k] + serpentina residual.

Itens gerados:
  ("anchor", (r, c))                       -> pixel gravado explicitamente
  ("ray", prev, rows, cols, ref, nbr)      -> vetor 1D; y0 = reconstruido[prev]
      ref = None ou (ref_rows, ref_cols, ref_prev): vizinhos do esquadro k-1 (modo delta)
      nbr = (ar, ac, apr, apc, anr, anc, has): vizinhos 2D ja reconstruidos de cada pixel
            A (across), AP (across-anterior), AN (across-seguinte). has[i]=False -> sem vizinhos.
"""
import numpy as np


def scan(width: int, height: int):
    s = min(width, height)
    for k in range(s):
        yield ("anchor", (k, k))
        n = s - 1 - k
        if n > 0:
            idx = np.arange(k + 1, s)
            nxt = np.minimum(idx + 1, s - 1)
            has = np.full(n, k > 0)
            kk = np.full(n, k)
            # horizontal: linha k; across = linha k-1
            ref = (np.full(n, k - 1), idx, (k - 1, k)) if k > 0 else None
            nbr = (kk - 1, idx, kk - 1, idx - 1, kk - 1, nxt, has)
            yield ("ray", (k, k), kk, idx, ref, nbr)
            # vertical: coluna k; across = coluna k-1
            ref = (idx, np.full(n, k - 1), (k, k - 1)) if k > 0 else None
            nbr = (idx, kk - 1, idx - 1, kk - 1, nxt, kk - 1, has)
            yield ("ray", (k, k), idx, kk, ref, nbr)

    if width > height:
        rows_l, cols_l, ar, ac, apc, anc, hs = [], [], [], [], [], [], []
        base = np.arange(s, width)
        for r in range(height):
            d = 1 if r % 2 == 0 else -1
            cs = base if d == 1 else base[::-1]
            rows_l.append(np.full(len(base), r))
            cols_l.append(cs)
            ar.append(np.full(len(base), max(r - 1, 0)))
            ac.append(cs)
            apc.append(np.clip(cs - d, s, width - 1))
            anc.append(np.clip(cs + d, s, width - 1))
            hs.append(np.full(len(base), r >= 1))
        rows, cols = np.concatenate(rows_l), np.concatenate(cols_l)
        ar, ac = np.concatenate(ar), np.concatenate(ac)
        nbr = (ar, ac, ar, np.concatenate(apc), ar, np.concatenate(anc), np.concatenate(hs))
        yield ("ray", (0, s - 1), rows, cols, None, nbr)
    elif height > width:
        rows_l, cols_l, ar, ac, apr, anr, hs = [], [], [], [], [], [], []
        base = np.arange(s, height)
        for c in range(width):
            d = 1 if c % 2 == 0 else -1
            rs = base if d == 1 else base[::-1]
            rows_l.append(rs)
            cols_l.append(np.full(len(base), c))
            ar.append(rs)
            ac.append(np.full(len(base), max(c - 1, 0)))
            apr.append(np.clip(rs - d, s, height - 1))
            anr.append(np.clip(rs + d, s, height - 1))
            hs.append(np.full(len(base), c >= 1))
        rows, cols = np.concatenate(rows_l), np.concatenate(cols_l)
        ar, ac = np.concatenate(ar), np.concatenate(ac)
        nbr = (ar, ac, np.concatenate(apr), ac, np.concatenate(anr), ac, np.concatenate(hs))
        yield ("ray", (s - 1, 0), rows, cols, None, nbr)


class Tables:
    """Tabelas planas da varredura (indice plano = r * W + c), geradas uma vez por resolucao.

    Por item (ancora ou raio): kinds (0=ancora, 1=raio), starts, lens, prevs, has_ref, ref_prevs.
    Por pixel (concatenados): cur, aidx, apidx, anidx, has, refidx (-1 sem referencia)."""

    def __init__(self, width: int, height: int):
        w = width
        kinds, starts, lens, prevs, has_ref, ref_prevs = [], [], [], [], [], []
        cur, aidx, apidx, anidx, has, refidx = [], [], [], [], [], []
        pos = 0
        for item in scan(width, height):
            if item[0] == "anchor":
                r, c = item[1]
                kinds.append(0)
                starts.append(pos)
                lens.append(1)
                prevs.append(r * w + c)
                has_ref.append(False)
                ref_prevs.append(0)
                cur.append(np.array([r * w + c]))
                for lst in (aidx, apidx, anidx, refidx):
                    lst.append(np.zeros(1, dtype=np.int64))
                has.append(np.zeros(1, dtype=np.uint8))
                pos += 1
                continue
            _, prev, rows, cols, ref, nbr = item
            n = len(rows)
            ar, ac, apr, apc, anr, anc, hs = nbr
            kinds.append(1)
            starts.append(pos)
            lens.append(n)
            prevs.append(prev[0] * w + prev[1])
            has_ref.append(ref is not None)
            ref_prevs.append(ref[2][0] * w + ref[2][1] if ref is not None else 0)
            cur.append(rows * w + cols)
            aidx.append(ar * w + ac)
            apidx.append(apr * w + apc)
            anidx.append(anr * w + anc)
            has.append(np.asarray(hs, dtype=np.uint8))
            refidx.append(ref[0] * w + ref[1] if ref is not None else np.full(n, -1))
            pos += n
        i32 = lambda x: np.concatenate(x).astype(np.int32)  # noqa: E731
        self.kinds = np.array(kinds, dtype=np.int64)
        self.starts = np.array(starts, dtype=np.int64)
        self.lens = np.array(lens, dtype=np.int64)
        self.prevs = np.array(prevs, dtype=np.int64)
        self.has_ref = np.array(has_ref, dtype=bool)
        self.ref_prevs = np.array(ref_prevs, dtype=np.int64)
        self.cur, self.aidx, self.apidx, self.anidx = i32(cur), i32(aidx), i32(apidx), i32(anidx)
        self.has = np.concatenate(has).astype(np.uint8)
        self.refidx = i32(refidx)
        self.n_items = len(kinds)
        self.n_flags = int(self.has_ref.sum())


_CACHE: dict = {}


def build_tables(width: int, height: int) -> Tables:
    key = (width, height)
    if key not in _CACHE:
        _CACHE[key] = Tables(width, height)
    return _CACHE[key]
