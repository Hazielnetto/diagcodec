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


def _nxt(idx, limit):
    return np.minimum(idx + 1, limit)


def _ray(prev, rows, cols, nbr):
    return ("ray", prev, rows, cols, None, nbr)


def _h_arm(k, x, w):
    """Braco horizontal da linha k: colunas x+1..w-1; A = linha k-1 (so existe se k > 0)."""
    cols = np.arange(x + 1, w)
    rows = np.full(len(cols), k)
    has = np.full(len(cols), k > 0)
    return _ray((k, x), rows, cols, (rows - 1, cols, rows - 1, cols - 1, rows - 1, _nxt(cols, w - 1), has))


def _v_arm(k, x, h):
    """Braco vertical da coluna x: linhas k+1..h-1; A = coluna x-1 (so existe se x > 0)."""
    rws = np.arange(k + 1, h)
    cs = np.full(len(rws), x)
    has = np.full(len(rws), x > 0)
    return _ray((k, x), rws, cs, (rws, cs - 1, rws - 1, cs - 1, _nxt(rws, h - 1), cs - 1, has))


def scan_ext(width: int, height: int):
    """lscan_ext: diagonal a 45 graus; os dois bracos de cada "L" vao ate a borda real (sem serpentina)."""
    for k in range(min(width, height)):
        yield ("anchor", (k, k))
        if k + 1 < width:
            yield _h_arm(k, k, width)
        if k + 1 < height:
            yield _v_arm(k, k, height)


def scan_bresenham(width: int, height: int):
    """bresenham_ext: diagonal de (0,0) a (W-1,H-1) por Bresenham inteiro + bracos ate a borda.

    W >= H: x_k = k*(W-1)//(H-1). Antes da ancora do passo k, cada coluna pulada vira um micro-raio
    vertical (linhas k..H-1) com prev = pixel acima. H > W: simetrico (y_k, micro-raios horizontais)."""
    if width >= height:
        xs = (np.arange(height) * (width - 1)) // (height - 1) if height > 1 else np.zeros(1, dtype=np.int64)
        for k in range(height):
            x = int(xs[k])
            if k > 0:
                for c in range(int(xs[k - 1]) + 1, x):
                    rws = np.arange(k, height)
                    cs = np.full(len(rws), c)
                    yield _ray((k - 1, c), rws, cs, (rws, cs - 1, rws - 1, cs - 1,
                                                     _nxt(rws, height - 1), cs - 1, np.ones(len(rws), bool)))
            yield ("anchor", (k, x))
            if x + 1 < width:
                yield _h_arm(k, x, width)
            if k + 1 < height:
                yield _v_arm(k, x, height)
    else:
        ys = (np.arange(width) * (height - 1)) // (width - 1) if width > 1 else np.zeros(1, dtype=np.int64)
        for k in range(width):
            y = int(ys[k])
            if k > 0:
                for r in range(int(ys[k - 1]) + 1, y):
                    cols = np.arange(k, width)
                    rows = np.full(len(cols), r)
                    yield _ray((r, k - 1), rows, cols, (rows - 1, cols, rows - 1, cols - 1, rows - 1,
                                                        _nxt(cols, width - 1), np.ones(len(cols), bool)))
            yield ("anchor", (y, k))
            if k + 1 < width:
                yield _h_arm(y, k, width)
            if y + 1 < height:
                yield _v_arm(y, k, height)


class Tables:
    """Tabelas planas da varredura (indice plano = r * W + c), geradas uma vez por resolucao.

    Por item (ancora ou raio): kinds (0=ancora, 1=raio), starts, lens, prevs, has_ref, ref_prevs.
    Por pixel (concatenados): cur, aidx, apidx, anidx, has, refidx (-1 sem referencia)."""

    def __init__(self, width: int, height: int, scan_fn=None):
        w = width
        kinds, starts, lens, prevs, has_ref, ref_prevs = [], [], [], [], [], []
        cur, aidx, apidx, anidx, has, refidx = [], [], [], [], [], []
        pos = 0
        for item in (scan_fn or scan)(width, height):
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


TOPOLOGIES = ("lscan", "fib", "lscan_ext", "bresenham_ext")  # indice = id gravado no header .digc (DGC2)
_SCANS = {"lscan": scan, "lscan_ext": scan_ext, "bresenham_ext": scan_bresenham}
_CACHE: dict = {}


def build_tables(width: int, height: int, topology: str = "lscan") -> Tables:
    key = (width, height, topology)
    if key not in _CACHE:
        if topology == "fib":
            from .topology_fib import FibTables  # import tardio: topology_fib importa Tables daqui
            _CACHE[key] = FibTables(width, height)
        elif topology in _SCANS:
            _CACHE[key] = Tables(width, height, _SCANS[topology])
        else:
            raise ValueError(f"Topologia desconhecida: {topology}")
    return _CACHE[key]