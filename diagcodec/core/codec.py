"""Encode/decode de planos (H, W, C) uint8 <-> bytes .digc.

Por canal, dois streams:
  A (LZMA2 raw): [bitmap de modo delta, se habilitado] + ancoras + pacotes de formulas/corridas
  B: residuos 2D (zigzag) dos pixels fora de formulas, o menor entre coder aritmetico
     (8 contextos) e LZMA2 raw.
Layout do canal: len(A_comp) u32, len(B_comp) u32, modo_B u8, A_comp, B_comp.
Canais RGB com inter-canal: ordem G, R, B (R e B usam o erro de predicao de G).
"""
import lzma
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import bitstream as bs
from . import native_bridge as nb
from . import quadtree_poly as qt
from .color import rgb_to_ycocg, ycocg_to_rgb
from .entropy import encode_symbols as _py_encode_symbols
from .entropy import new_model, rc_init
from .jit import HAVE_NUMBA
from .predictor import error_plane
from .synthesizer import decode_ray, segment_ray
from .topology import TOPOLOGIES, build_tables

_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 3, "lp": 0, "pb": 0}]
# O LZMA extremo domina o tempo de encode. Em streams B grandes ele so e tentado quando uma amostra
# (3 trechos) indica que pode vencer o coder aritmetico. Nao afeta o formato (byte de modo).
_LZMA_B_MAX = 1 << 20
_SAMPLE = 1 << 17
# Medido na 8K (T=0): amostra com razao LZMA/coder de 0,999 virou 1,03 no stream inteiro (LZMA perdeu
# depois de 22 s); razao 0,926 venceu no inteiro. Limiar anterior: 1,05.
_LZMA_WIN_RATIO = 0.97
_EMPTY = np.empty(0, dtype=np.int64)
_EMPTY32 = np.empty(0, dtype=np.int32)


def _pack(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_RAW, filters=_FILTERS)


# Stream B grande: preset 4 comprime ~1,6x mais rapido que 9|EXTREME e fica ~0,6% maior (medido no
# canal G da 8K, T=0). So altera o encoder: o decoder (dicionario de 64 MiB) le qualquer dicionario menor.
_FILTERS_B_FAST = [{"id": lzma.FILTER_LZMA2, "preset": 4, "lc": 3, "lp": 0, "pb": 0}]


def _pack_b(data: bytes) -> bytes:
    if len(data) <= _LZMA_B_MAX:
        return _pack(data)
    return lzma.compress(data, format=lzma.FORMAT_RAW, filters=_FILTERS_B_FAST)


def _unpack(data: bytes) -> bytes:
    return lzma.decompress(data, format=lzma.FORMAT_RAW, filters=_FILTERS)


# Backend nativo (C/AVX2): so lscan sem modo delta (inter). Saida identica byte a byte ao Numba.
NATIVE_ENABLED = True
_MAX_NATIVE_PIXELS = (1 << 31) - 1


def _native_ok(inter: bool, w: int, h: int, topology_id: int = 0) -> bool:
    return (NATIVE_ENABLED and nb.available() and not inter and topology_id == 0
            and w * h < _MAX_NATIVE_PIXELS)


def _qt_native_ok(w: int, h: int) -> bool:
    """--exp-quadtree no nativo (quadtree + lscan mascarado). DGC_QT_NATIVE=0 forca o caminho Numba/Python."""
    return NATIVE_ENABLED and nb.qt_enabled() and w * h < _MAX_NATIVE_PIXELS


def backend_info(w: int, h: int, inter: bool = False, topology_id: int = 0, quadtree: bool = False) -> str:
    """Descreve o backend que vai rodar (para o log da CLI). O nativo e o padrao; Numba/Python sao fallback."""
    if quadtree:
        if _qt_native_ok(w, h) and not inter and not topology_id:
            return "nativo C (--exp-quadtree: quadtree + lscan mascarado, raios verticais diretos)"
        why = "DGC_QT_NATIVE=0" if nb.available() and NATIVE_ENABLED else "biblioteca nativa indisponivel"
        return f"{'Numba' if HAVE_NUMBA else 'Python puro'} (fallback do --exp-quadtree: {why})"
    if _native_ok(inter, w, h, topology_id):
        kern = "AVX2" if nb.active_kernels() == "avx2" else "escalar"
        vt = "transpostos" if nb.vt_default() else "diretos"
        return f"nativo C ({kern}, raios verticais {vt})"
    if inter:
        why = "--inter"
    elif topology_id:
        why = f"topologia experimental {TOPOLOGIES[topology_id]}"
    elif not NATIVE_ENABLED:
        why = "nativo desativado no codigo"
    elif not nb.available():
        why = "biblioteca nativa nao compilada ou DGC_NO_NATIVE=1"
    else:
        why = "imagem grande demais para o nativo"
    return f"{'Numba' if HAVE_NUMBA else 'Python puro'} (fallback: {why})"


def backend_of(data: bytes) -> str:
    """backend_info a partir do header de um .digc."""
    w, h, _ch, _ycocg, inter, _interch, _tol, _pos, tid = bs.unpack_header(data)
    return backend_info(w, h, inter, tid, bs.is_quadtree(data))


def encode_symbols(ctxs: bytes, us: bytes) -> bytes:
    return nb.encode_symbols(ctxs, us) if nb.available() and NATIVE_ENABLED else _py_encode_symbols(ctxs, us)


def _finish_channel(a_raw: bytes, body_b: bytes, body_c: bytes):
    """Comprime os streams de um canal. Retorna (bloco_do_canal, len_A, len_B)."""
    a_c = _pack(a_raw)
    b_ar = encode_symbols(body_c, body_b)
    mode, b_c = 1, b_ar
    if len(body_b) <= _LZMA_B_MAX or _lzma_may_win(body_b, body_c):
        b_lz = _pack_b(body_b)
        if len(b_lz) <= len(b_ar):
            mode, b_c = 0, b_lz
    return b"".join((struct.pack("<IIB", len(a_c), len(b_c), mode), a_c, b_c)), len(a_c), len(b_c)


def _lzma_may_win(body_b: bytes, body_c: bytes) -> bool:
    n = len(body_b)
    starts = (0, (n - _SAMPLE) // 2, n - _SAMPLE)
    sb = b"".join(body_b[s:s + _SAMPLE] for s in starts)
    sc = b"".join(body_c[s:s + _SAMPLE] for s in starts)
    return len(_pack(sb)) < _LZMA_WIN_RATIO * len(encode_symbols(sc, sb))


def _names(ch: int, ycocg: bool):
    return ["Y"] if ch == 1 else ["Y", "Co", "Cg"] if ycocg else ["R", "G", "B"]


def _tick(progress, stage, name, it, total, step):
    """Chama o callback de andamento a cada `step` itens e ao concluir o canal."""
    if progress is not None and (it % step == 0 or it == total):
        progress(stage, name, it, total)


def _channel_order(ch: int, interch: bool):
    return [1, 0, 2] if interch else list(range(ch))


def _error_plane(recon, tb):
    return error_plane(recon, tb.kinds, tb.starts, tb.lens, tb.prevs, tb.cur, tb.aidx,
                       tb.apidx, tb.anidx, tb.has)


def _ray_args(tb, it):
    s = int(tb.starts[it])
    e = s + int(tb.lens[it])
    return (tb.cur[s:e], tb.aidx[s:e], tb.apidx[s:e], tb.anidx[s:e], tb.has[s:e],
            int(tb.prevs[it]), s, e)


def encode(img: np.ndarray, tol, degree: int = 2, inter: bool = False,
           ycocg: bool = False, interch: bool = True, progress=None,
           topology: str = "lscan", curve_tol=None, curve_bias=None,
           chroma_tol_1x: bool = False, exp_quadtree: bool = False) -> tuple[bytes, dict]:
    """tol: 3 tolerancias por canal. ycocg (so RGB e T>0): croma com 2*T, sem garantia de L_inf.
    progress(estagio, canal, feito, total) e opcional e so informa o andamento.

    Variantes experimentais (so do encoder; formato e decoder iguais):
      curve_tol: erro maximo das formulas, limitado a T do canal (padrao: T).
      curve_bias: |erro medio| maximo de uma formula (padrao: sem limite).
      chroma_tol_1x: com ycocg, Co e Cg usam T em vez de 2*T.
      exp_quadtree: quadtree de superficies polinomiais 2D por canal + lscan so nos pixels RESIDUAL
        (flag no header DIGC; so lscan, sem inter; roda no backend Numba/Python)."""
    if curve_tol is not None and curve_tol < 0 or curve_bias is not None and curve_bias < 0:
        raise ValueError("curve_tol e curve_bias devem ser >= 0")
    if img.ndim == 2:
        img = img[:, :, None]
    h, w, ch = img.shape
    tol = tuple(tol)
    ycocg = ycocg and ch == 3 and tol[0] > 0
    if ycocg:
        img = rgb_to_ycocg(img)
        k = 1 if chroma_tol_1x else 2
        tol = (tol[0], min(k * tol[1], 255), min(k * tol[2], 255))
    ctols = tuple(-1 if curve_tol is None else min(curve_tol, t_) for t_ in tol)
    blim = -1 if curve_bias is None else int(curve_bias)
    interch = interch and ch == 3 and not ycocg
    if topology not in TOPOLOGIES:
        raise ValueError(f"Topologia desconhecida: {topology} (use {', '.join(TOPOLOGIES)})")
    tid = TOPOLOGIES.index(topology)
    if inter and tid:
        raise ValueError("inter (modo delta) so e suportado com a topologia lscan")
    if exp_quadtree and (tid or inter):
        raise ValueError("exp_quadtree so e suportado com a topologia lscan e sem inter (modo delta)")
    out = [bs.pack_header(w, h, ch, tol, ycocg, inter, interch, tid, exp_quadtree)]
    stats = {"segments": 0, "residual_px": 0, "delta_rays": 0, "rays": 0,
             "bytes_a": 0, "bytes_b": 0, "recon": np.zeros_like(img)}
    names = _names(ch, ycocg)
    qplanes = {}
    qnat = exp_quadtree and _qt_native_ok(w, h)
    if exp_quadtree:  # payload da quadtree de cada canal, antes dos streams do lscan
        fit = nb.qt_encode_plane if qnat else qt.encode_plane

        def qstage(c):
            blob_q, rq, mq = fit(np.ascontiguousarray(img[:, :, c]), tol[c])
            return (rq.ravel(), mq.ravel()), _pack(blob_q)

        if qnat:
            with ThreadPoolExecutor(max_workers=3) as ex:
                qres = list(ex.map(qstage, range(ch)))
        else:
            qres = [qstage(c) for c in range(ch)]
        for c, (planes_c, packed) in enumerate(qres):
            qplanes[c] = planes_c
            out.append(struct.pack("<I", len(packed)) + packed)
        stats["surface_px"] = sum(int(m.sum()) for _, m in qplanes.values())
        stats["quadtree_bytes"] = sum(len(o) for o in out[1:])
    if qnat or (not exp_quadtree and _native_ok(inter, w, h, tid)):
        _encode_native(img, tol, degree, interch, names, out, stats, progress, ctols, blim, qplanes or None)
        if ycocg:
            stats["recon"] = ycocg_to_rgb(stats["recon"])
        return b"".join(out), stats
    tb_base = tb = build_tables(w, h, topology)
    step = max(1, tb.n_items // 100)
    eg = _EMPTY
    for c in _channel_order(ch, interch):
        orig = np.ascontiguousarray(img[:, :, c], dtype=np.int64).ravel()
        recon = np.zeros(h * w, dtype=np.int64)
        if exp_quadtree:  # SURFACE ja reconstruida; o lscan so percorre os pixels RESIDUAL
            qr, qm = qplanes[c]
            tb = qt.MaskedTables(tb_base, qm)
            recon[qm] = qr[qm]
        use_eg = interch and c != 1
        flags, body_a, body_b, body_c = [], [], bytearray(), bytearray()
        for it in range(tb.n_items):
            _tick(progress, "encode", names[c], it, tb.n_items, step)
            if tb.kinds[it] == 0:
                p = int(tb.cur[tb.starts[it]])
                recon[p] = orig[p]
                body_a.append(bytes([orig[p]]))
                continue
            cur, aidx, apidx, anidx, has, prev, s, e = _ray_args(tb, it)
            args = (orig, recon, cur, aidx, apidx, anidx, has, prev, tol[c], degree)
            res = segment_ray(*args, _EMPTY32, False, 0, eg, use_eg, ctols[c], blim)
            use_delta = 0
            has_ref = bool(tb.has_ref[it])
            if has_ref and inter:
                abs_rec = recon[cur].copy()
                cand = segment_ray(*args, tb.refidx[s:e], True, int(tb.ref_prevs[it]), eg, use_eg,
                                   ctols[c], blim)
                if _size(cand) < _size(res):
                    res, use_delta = cand, 1
                else:
                    recon[cur] = abs_rec
            if has_ref:
                flags.append(use_delta)
            kinds, lens, aqs, bqs, npk, resid, ctxs, nres = res
            body_a.extend(bs.pack_packet(int(kinds[j]), int(lens[j]), int(aqs[j]), int(bqs[j]), b"")
                          for j in range(npk))
            body_b.extend(resid[:nres].tobytes())
            body_c.extend(ctxs[:nres].tobytes())
            stats["rays"] += 1
            stats["delta_rays"] += use_delta
            stats["segments"] += npk
            stats["residual_px"] += nres
        _tick(progress, "encode", names[c], tb.n_items, tb.n_items, step)
        a = np.packbits(np.array(flags, dtype=np.uint8)).tobytes() if inter else b""
        blob, len_a, len_b = _finish_channel(a + b"".join(body_a), bytes(body_b), bytes(body_c))
        out.append(blob)
        stats["bytes_a"] += len_a
        stats["bytes_b"] += len_b
        stats["recon"][:, :, c] = recon.reshape(h, w)
        if interch and c == 1:
            eg = _error_plane(recon, tb)
    if ycocg:
        stats["recon"] = ycocg_to_rgb(stats["recon"])
    return b"".join(out), stats


def _encode_native(img, tol, degree, interch, names, out, stats, progress, ctols=(-1, -1, -1), blim=-1,
                   qplanes=None):
    """Backend nativo: G primeiro; depois R e B em paralelo (o LZMA/coder de G roda junto).
    qplanes (--exp-quadtree): {canal: (recon, mask)} das SURFACE; o lscan so roda nos pixels RESIDUAL."""
    ch = img.shape[2]
    order = _channel_order(ch, interch)
    nb.active_kernels()  # inicializa dispatch e tabelas antes de criar threads
    planes = {c: np.ascontiguousarray(img[:, :, c], dtype=np.uint8) for c in order}
    took = {}  # segundos por canal (pixels + compressao), para o log

    def stage(c, eg, want_eg=False):
        t0 = time.perf_counter()
        if qplanes is not None:
            r = nb.encode_channel_mask(planes[c], tol[c], degree, *qplanes[c], eg, with_eg=want_eg,
                                       curve_tol=ctols[c], curve_bias=blim)
        else:
            r = nb.encode_channel(planes[c], tol[c], degree, eg, with_eg=want_eg, curve_tol=ctols[c],
                                  curve_bias=blim)
        a, rb, rc_, recon, (npk, rays) = r[:5]
        took[c] = time.perf_counter() - t0
        return (c, a, rb, rc_, recon, npk, rays), (r[5] if want_eg else None)

    def finish(st):
        c, a, rb, rc_, recon, npk, rays = st
        t0 = time.perf_counter()
        blob, len_a, len_b = _finish_channel(a, rb, rc_)
        took[c] += time.perf_counter() - t0
        return c, blob, len_a, len_b, recon, npk, rays, len(rb)

    with ThreadPoolExecutor(max_workers=3) as ex:
        if interch:
            g, eg = stage(order[0], None, want_eg=True)  # eg sai da mesma passada do canal G
            futs = [ex.submit(finish, g)]
            futs += [ex.submit(lambda c=c: finish(stage(c, eg)[0])) for c in order[1:]]
        else:
            futs = [ex.submit(lambda c=c: finish(stage(c, None)[0])) for c in order]
        results = [f.result() for f in futs]
    for c, blob, len_a, len_b, recon, npk, rays, nres in results:
        out.append(blob)
        stats["bytes_a"] += len_a
        stats["bytes_b"] += len_b
        stats["segments"] += npk
        stats["rays"] += rays
        stats["residual_px"] += nres
        stats["recon"][:, :, c] = recon
        if progress is not None:
            progress("encode", names[c], 1, 1, elapsed=took[c])


def _decode_native(data, pos, w, h, ch, ycocg, interch, tol, progress, qplanes=None):
    """Backend nativo: desempacota os canais em paralelo; G primeiro, depois R e B em paralelo.
    qplanes (--exp-quadtree): {canal: (recon, mask)} das SURFACE ja decodificadas."""
    order = _channel_order(ch, interch)
    names = _names(ch, ycocg)
    nb.active_kernels()
    parts = {}
    for c in order:
        la, lb, mode = struct.unpack_from("<IIB", data, pos)
        pos += 9
        parts[c] = (mode, data[pos:pos + la], data[pos + la:pos + la + lb])
        pos += la + lb

    took = {c: 0.0 for c in order}  # segundos por canal (LZMA + pixels), para o log

    def prep(c):
        t0 = time.perf_counter()
        mode, a_c, b_raw = parts[c]
        res = mode, _unpack(a_c), (b_raw if mode == 1 else _unpack(b_raw))
        took[c] += time.perf_counter() - t0
        return res

    def timed_decode(c, mode, a, b, eg, with_eg=False):
        t0 = time.perf_counter()
        if qplanes is not None:
            res = nb.decode_channel_mask(a, mode, b, w, h, tol[c], *qplanes[c], eg, with_eg=with_eg)
        else:
            res = nb.decode_channel(a, mode, b, w, h, tol[c], eg, with_eg=with_eg)
        took[c] += time.perf_counter() - t0
        return res

    def dec(c, eg):
        mode, a, b = prep(c)
        return timed_decode(c, mode, a, b, eg)

    img = np.zeros((h, w, ch), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=3) as ex:
        if interch:
            pre = {c: ex.submit(prep, c) for c in order[1:]}  # LZMA de R e B enquanto G decodifica
            mode_g, a_g, b_g = prep(order[0])
            rec_g, eg = timed_decode(order[0], mode_g, a_g, b_g, None, with_eg=True)

            def dec_rest(c):
                mode, a, b = pre[c].result()
                return timed_decode(c, mode, a, b, eg)

            futs = {c: ex.submit(dec_rest, c) for c in order[1:]}
            planes = {order[0]: rec_g, **{c: f.result() for c, f in futs.items()}}
        else:
            futs = {c: ex.submit(dec, c, None) for c in order}
            planes = {c: f.result() for c, f in futs.items()}
    for c in order:
        img[:, :, c] = planes[c]
        if progress is not None:
            progress("decode", names[c], 1, 1, elapsed=took[c])
    if ycocg:
        img = ycocg_to_rgb(img)
    return img[:, :, 0] if ch == 1 else img


def _size(res) -> int:
    """Bytes (pre-LZMA) de um raio codificado: pacotes + residuos."""
    _, lens, _, _, npk, _, _, nres = res
    total = nres
    for j in range(npk):
        total += 1 if lens[j] <= 31 else 2
    kinds = res[0]
    total += int(((kinds[:npk] == 1) * 2).sum() + ((kinds[:npk] == 2) * 4).sum())
    return total


def decode(data: bytes, progress=None) -> np.ndarray:
    w, h, ch, ycocg, inter, interch, tol, pos, tid = bs.unpack_header(data)
    if inter and tid:
        raise ValueError("Arquivo .digc invalido: modo delta so existe na topologia lscan")
    quad = bs.is_quadtree(data)
    if quad and (inter or tid):
        raise ValueError("Arquivo .digc invalido: quadtree so existe na topologia lscan sem modo delta")
    qplanes = {}
    qnat = quad and _qt_native_ok(w, h)
    if quad:
        blobs = []
        for c in range(ch):
            (lq,) = struct.unpack_from("<I", data, pos)
            pos += 4
            blobs.append(data[pos:pos + lq])
            pos += lq
        dec_q = nb.qt_decode_plane if qnat else qt.decode_plane

        def qstage(blob):
            qr, qm = dec_q(_unpack(blob), w, h)
            return qr.ravel(), qm.ravel()

        if qnat:
            with ThreadPoolExecutor(max_workers=3) as ex:
                qplanes = dict(enumerate(ex.map(qstage, blobs)))
        else:
            qplanes = {c: qstage(b_) for c, b_ in enumerate(blobs)}
    if qnat or (not quad and _native_ok(inter, w, h, tid)):
        return _decode_native(data, pos, w, h, ch, ycocg, interch, tol, progress, qplanes or None)
    img = np.zeros((h, w, ch), dtype=np.uint8)
    tb_base = tb = build_tables(w, h, TOPOLOGIES[tid])
    nbytes = (tb.n_flags + 7) // 8 if inter else 0
    names = _names(ch, ycocg)
    step = max(1, tb.n_items // 100)
    eg = _EMPTY
    for c in _channel_order(ch, interch):
        la, lb, mode = struct.unpack_from("<IIB", data, pos)
        pos += 9
        a = np.frombuffer(_unpack(data[pos:pos + la]), dtype=np.uint8).copy()
        raw_b = data[pos + la:pos + la + lb]
        pos += la + lb
        if mode == 1:
            b = np.frombuffer(raw_b, dtype=np.uint8).copy()
            st = rc_init(b)
        else:
            b = np.frombuffer(_unpack(raw_b), dtype=np.uint8).copy()
            st = np.zeros(3, dtype=np.int64)
        freq, total = new_model()
        bits = np.unpackbits(a[:nbytes]) if inter else None
        ap, fi = nbytes, 0
        use_eg = interch and c != 1
        recon = np.zeros(h * w, dtype=np.int64)
        if quad:
            qr, qm = qplanes[c]
            tb = qt.MaskedTables(tb_base, qm)
            recon[qm] = qr[qm]
        for it in range(tb.n_items):
            _tick(progress, "decode", names[c], it, tb.n_items, step)
            if tb.kinds[it] == 0:
                recon[int(tb.cur[tb.starts[it]])] = a[ap]
                ap += 1
                continue
            cur, aidx, apidx, anidx, has, prev, s, e = _ray_args(tb, it)
            delta = False
            if tb.has_ref[it]:
                if inter:
                    delta = bool(bits[fi])
                    fi += 1
            refidx = tb.refidx[s:e] if delta else _EMPTY32
            ap = decode_ray(a, ap, recon, cur, aidx, apidx, anidx, has, prev, tol[c], delta,
                            refidx, int(tb.ref_prevs[it]), eg, use_eg, mode, b, st, freq, total)
        _tick(progress, "decode", names[c], tb.n_items, tb.n_items, step)
        img[:, :, c] = recon.reshape(h, w)
        if interch and c == 1:
            eg = _error_plane(recon, tb)
    if ycocg:
        img = ycocg_to_rgb(img)
    return img[:, :, 0] if ch == 1 else img
