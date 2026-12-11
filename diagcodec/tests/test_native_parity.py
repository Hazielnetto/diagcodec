"""Paridade bit-a-bit entre o range coder nativo (C) e core/entropy.py (Numba/Python)."""
import numpy as np
import pytest

from diagcodec.core import bitstream as bs
from diagcodec.core import native_bridge as nb
from diagcodec.core.codec import _error_plane, _ray_args
from diagcodec.core.entropy import Decoder, encode_symbols
from diagcodec.core.synthesizer import segment_ray
from diagcodec.core.topology import build_tables

pytestmark = pytest.mark.skipif(not nb.available(), reason="biblioteca nativa nao compilada")


def _cases():
    rng = np.random.default_rng(7)
    yield "vazio", np.zeros(0, np.uint8), np.zeros(0, np.uint8)
    yield "um", np.array([3], np.uint8), np.array([200], np.uint8)
    n = 200_000
    yield "zeros", np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    yield "uniforme", rng.integers(0, 8, n).astype(np.uint8), rng.integers(0, 256, n).astype(np.uint8)
    # distribuicao geometrica: maioria pequena + escapes ocasionais
    u = np.minimum(rng.geometric(0.25, n) - 1, 255).astype(np.uint8)
    yield "geometrica", rng.integers(0, 8, n).astype(np.uint8), u
    yield "so_escape", rng.integers(0, 8, 50_000).astype(np.uint8), np.full(50_000, 255, np.uint8)
    yield "rescale", np.zeros(300_000, np.uint8), np.full(300_000, 1, np.uint8)


@pytest.mark.parametrize("name,ctx,us", list(_cases()), ids=[c[0] for c in _cases()])
def test_encode_byte_identico(name, ctx, us):
    assert nb.encode_symbols(ctx.tobytes(), us.tobytes()) == encode_symbols(ctx.tobytes(), us.tobytes())


@pytest.mark.parametrize("name,ctx,us", list(_cases()), ids=[c[0] for c in _cases()])
def test_decode_roundtrip_e_paridade(name, ctx, us):
    data = encode_symbols(ctx.tobytes(), us.tobytes())
    assert nb.decode_symbols(data, ctx.tobytes()) == us.tobytes()
    if len(us):
        dec = Decoder(data)
        assert [dec.get(int(c)) for c in ctx[:2000]] == us[:2000].tolist()


def test_contexto_invalido():
    with pytest.raises(ValueError):
        nb.encode_symbols(bytes([9]), bytes([1]))


# ----------------------- canal inteiro (lscan, sem delta) -----------------------
_E64 = np.empty(0, dtype=np.int64)
_E32 = np.empty(0, dtype=np.int32)


def _py_encode_channel(plane, tol, degree, eg):
    """Referencia: mesmo laco de codec.encode (sem inter)."""
    h, w = plane.shape
    tb = build_tables(w, h)
    orig = plane.astype(np.int64).ravel()
    recon = np.zeros(h * w, dtype=np.int64)
    use_eg = eg is not None
    egf = eg.astype(np.int64).ravel() if use_eg else _E64
    a, b, c = bytearray(), bytearray(), bytearray()
    for it in range(tb.n_items):
        if tb.kinds[it] == 0:
            p = int(tb.cur[tb.starts[it]])
            recon[p] = orig[p]
            a.append(orig[p])
            continue
        cur, aidx, apidx, anidx, has, prev, _s, _e = _ray_args(tb, it)
        kinds, lens, aqs, bqs, npk, resid, ctxs, nres = segment_ray(
            orig, recon, cur, aidx, apidx, anidx, has, prev, tol, degree, _E32, False, 0, egf, use_eg)
        for j in range(npk):
            a.extend(bs.pack_packet(int(kinds[j]), int(lens[j]), int(aqs[j]), int(bqs[j]), b""))
        b.extend(resid[:nres].tobytes())
        c.extend(ctxs[:nres].tobytes())
    return bytes(a), bytes(b), bytes(c), recon.reshape(h, w)


def _image(h, w, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = 90 + 0.05 * x + 0.03 * y + 40 * np.sin(x / 23.0) + rng.normal(0, 1.5, (h, w))
    img[(y // 17 + x // 29) % 3 == 0] += 25  # degraus
    img[rng.random((h, w)) < 0.02] = rng.integers(0, 256)  # ruido esparso
    return np.clip(img, 0, 255).astype(np.uint8)


_SHAPES = [(1, 1), (1, 9), (9, 1), (5, 5), (20, 37), (37, 20), (64, 64), (40, 2000), (1500, 60)]
_PARAMS = [(0, 2), (0, 1), (0, 0), (1, 2), (4, 2), (17, 2)]


@pytest.fixture(params=["scalar", "avx2"], autouse=True)
def kernels(request):
    """Roda cada teste de canal com os kernels escalares e com AVX2 (se a CPU suportar)."""
    got = nb.force_kernels(request.param == "avx2")
    if request.param == "avx2" and got != "avx2":
        pytest.skip("CPU sem AVX2")
    yield got


@pytest.mark.parametrize("shape", _SHAPES, ids=[f"{h}x{w}" for h, w in _SHAPES])
@pytest.mark.parametrize("tol,degree", _PARAMS)
def test_canal_paridade(shape, tol, degree):
    h, w = shape
    plane = _image(h, w, h * 131 + w)
    a_py, b_py, c_py, rec_py = _py_encode_channel(plane, tol, degree, None)
    a_c, b_c, c_c, rec_c, _ = nb.encode_channel(plane, tol, degree)
    assert a_c == a_py
    assert b_c == b_py
    assert c_c == c_py
    assert np.array_equal(rec_c, rec_py)
    # erro de predicao (tabela do Numba x C)
    eg_py = _error_plane(rec_py.astype(np.int64).ravel(), build_tables(w, h)).reshape(h, w)
    assert np.array_equal(nb.error_plane(rec_c), eg_py)
    # decode: stream cru e range coder
    assert np.array_equal(nb.decode_channel(a_c, 0, b_c, w, h, tol), rec_py)
    assert np.array_equal(nb.decode_channel(a_c, 1, encode_symbols(c_c, b_c), w, h, tol), rec_py)


@pytest.mark.parametrize("shape", [(20, 37), (37, 20), (40, 2000), (1500, 60)])
@pytest.mark.parametrize("tol", [0, 4])
def test_canal_com_erro_intercanal(shape, tol):
    h, w = shape
    g = _image(h, w, 5)
    g_rec = nb.encode_channel(g, tol, 2)[3]
    eg = nb.error_plane(g_rec)
    plane = np.clip(g.astype(int) + 7 + _image(h, w, 9).astype(int) // 40, 0, 255).astype(np.uint8)
    a_py, b_py, c_py, rec_py = _py_encode_channel(plane, tol, 2, eg)
    a_c, b_c, c_c, rec_c, _ = nb.encode_channel(plane, tol, 2, eg)
    assert (a_c, b_c, c_c) == (a_py, b_py, c_py)
    assert np.array_equal(rec_c, rec_py)
    assert np.array_equal(nb.decode_channel(a_c, 1, encode_symbols(c_c, b_c), w, h, tol, eg), rec_py)


@pytest.mark.parametrize("tol", [0, 4])
def test_canal_tolerancia_linf(tol):
    plane = _image(120, 150, 3)
    rec = nb.encode_channel(plane, tol, 2)[3]
    assert int(np.abs(rec.astype(int) - plane.astype(int)).max()) <= tol

# ----------------------- codec completo: nativo x Numba/Python -----------------------
@pytest.fixture
def python_backend(monkeypatch):
    from diagcodec.core import codec

    def off():
        monkeypatch.setattr(codec, "NATIVE_ENABLED", False)

    def on():
        monkeypatch.setattr(codec, "NATIVE_ENABLED", True)
    return off, on


def _rgb(h, w, seed):
    return np.stack([_image(h, w, seed), _image(h, w, seed + 1), _image(h, w, seed + 2)], axis=2)


_CASES = [
    ("gray", lambda: _image(70, 90, 1), (0, 0, 0), {}),
    ("gray_T4", lambda: _image(70, 90, 1), (4, 4, 4), {}),
    ("rgb", lambda: _rgb(60, 80, 2), (0, 0, 0), {}),
    ("rgb_T3", lambda: _rgb(60, 80, 2), (3, 3, 3), {}),
    ("rgb_sem_interch", lambda: _rgb(60, 80, 2), (2, 2, 2), {"interch": False}),
    ("rgb_ycocg", lambda: _rgb(60, 80, 2), (4, 4, 4), {"ycocg": True}),
    ("rgb_faixa_larga", lambda: _rgb(30, 1200, 3), (1, 1, 1), {}),
    ("rgb_faixa_alta", lambda: _rgb(1200, 30, 3), (1, 1, 1), {}),
    ("grau1", lambda: _rgb(50, 50, 4), (2, 2, 2), {"degree": 1}),
]


@pytest.mark.parametrize("name,make,tol,kw", _CASES, ids=[c[0] for c in _CASES])
def test_codec_arquivo_identico_e_decode_cruzado(python_backend, name, make, tol, kw):
    from diagcodec.core import codec

    off, on = python_backend
    img = make()
    on()
    data_nat, st_nat = codec.encode(img, tol, **kw)
    dec_nat = codec.decode(data_nat)
    off()
    data_py, st_py = codec.encode(img, tol, **kw)
    dec_py = codec.decode(data_nat)  # arquivo nativo lido pelo Numba
    on()
    dec_cross = codec.decode(data_py)  # arquivo Numba lido pelo nativo
    assert data_nat == data_py
    for k in ("segments", "residual_px", "rays", "bytes_a", "bytes_b"):
        assert st_nat[k] == st_py[k], k
    assert np.array_equal(st_nat["recon"], st_py["recon"])
    assert np.array_equal(dec_nat, dec_py) and np.array_equal(dec_nat, dec_cross)
    if not kw.get("ycocg"):
        assert int(np.abs(dec_nat.astype(int) - img.astype(int)).max()) <= max(tol)


def test_codec_inter_usa_caminho_python(python_backend):
    from diagcodec.core import codec

    img = _rgb(40, 40, 6)
    data, _ = codec.encode(img, (0, 0, 0), inter=True)
    assert np.array_equal(codec.decode(data), img)

@pytest.mark.parametrize("shape", [(1, 9), (20, 37), (37, 20), (64, 64), (40, 2000), (1500, 60)])
@pytest.mark.parametrize("tol", [0, 4])
def test_eg_na_mesma_passada(shape, tol):
    h, w = shape
    plane = _image(h, w, 11)
    a, b, c, rec, _, eg_enc = nb.encode_channel(plane, tol, 2, with_eg=True)
    assert np.array_equal(eg_enc, nb.error_plane(rec))
    rec_d, eg_dec = nb.decode_channel(a, 1, encode_symbols(c, b), w, h, tol, with_eg=True)
    assert np.array_equal(rec_d, rec)
    assert np.array_equal(eg_dec, eg_enc)


def test_stream_b_grande_usa_preset_rapido_e_decodifica():
    from diagcodec.core import codec

    rng = np.random.default_rng(3)
    data = np.minimum(rng.geometric(0.3, codec._LZMA_B_MAX + 50_000) - 1, 255).astype(np.uint8).tobytes()
    assert codec._unpack(codec._pack_b(data)) == data
    small = data[:5000]
    assert codec._pack_b(small) == codec._pack(small)  # fluxos pequenos mantem o preset anterior

# ----------------------- variante VT (raios verticais transpostos) -----------------------
# Politica do repositorio: a variante convive com o padrao e precisa dar saida identica byte a byte.
_VT_SHAPES = [(1, 1), (2, 2), (1, 9), (9, 1), (5, 5), (7, 7), (33, 33), (20, 37), (37, 20), (64, 64),
              (31, 63), (63, 31), (40, 2000), (1500, 60)]


@pytest.mark.parametrize("shape", _VT_SHAPES, ids=[f"{h}x{w}" for h, w in _VT_SHAPES])
@pytest.mark.parametrize("tol,degree", [(0, 2), (0, 0), (1, 1), (4, 2), (17, 2)])
def test_vt_identico_ao_padrao(shape, tol, degree):
    h, w = shape
    plane = _image(h, w, h * 17 + w)
    base = nb.encode_channel(plane, tol, degree, with_eg=True, vt=False)
    vt = nb.encode_channel(plane, tol, degree, with_eg=True, vt=True)
    assert base[0] == vt[0] and base[1] == vt[1] and base[2] == vt[2]
    assert np.array_equal(base[3], vt[3]) and base[4] == vt[4]
    assert np.array_equal(base[5], vt[5])  # eg fundido
    a, b, c, rec = base[:4]
    stream = encode_symbols(c, b)
    for dvt in (False, True):
        assert np.array_equal(nb.decode_channel(a, 0, b, w, h, tol, vt=dvt), rec)
        out, eg = nb.decode_channel(a, 1, stream, w, h, tol, with_eg=True, vt=dvt)
        assert np.array_equal(out, rec) and np.array_equal(eg, base[5])


@pytest.mark.parametrize("shape", [(20, 37), (37, 20), (40, 2000), (1500, 60), (33, 33)])
@pytest.mark.parametrize("tol", [0, 4])
def test_vt_com_erro_intercanal(shape, tol):
    h, w = shape
    g = _image(h, w, 5)
    eg = nb.encode_channel(g, tol, 2, with_eg=True, vt=False)[5]
    plane = np.clip(g.astype(int) + 7 + _image(h, w, 9).astype(int) // 40, 0, 255).astype(np.uint8)
    base = nb.encode_channel(plane, tol, 2, eg, vt=False)
    vt = nb.encode_channel(plane, tol, 2, eg, vt=True)
    assert base[:3] == vt[:3] and np.array_equal(base[3], vt[3])
    stream = encode_symbols(base[2], base[1])
    assert np.array_equal(nb.decode_channel(base[0], 1, stream, w, h, tol, eg, vt=True), base[3])


@pytest.mark.parametrize("name,make,tol,kw", _CASES[:6], ids=[c[0] for c in _CASES[:6]])
def test_vt_codec_arquivo_identico(monkeypatch, name, make, tol, kw):
    from diagcodec.core import codec

    img = make()
    monkeypatch.setenv("DGC_NATIVE_VT", "0")  # variante direta (anterior a v3)
    base, _ = codec.encode(img, tol, **kw)
    monkeypatch.delenv("DGC_NATIVE_VT")  # padrao: VT
    var, _ = codec.encode(img, tol, **kw)
    assert base == var
    assert np.array_equal(codec.decode(var), codec.decode(base))