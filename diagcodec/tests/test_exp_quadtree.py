"""Variante (experimental) --exp-quadtree: quadtree de superficies polinomiais 2D + lscan nos pixels RESIDUAL."""
import numpy as np
import pytest

from diagcodec import cli
from diagcodec.core import bitstream as bs
from diagcodec.core import quadtree_poly as qt
from diagcodec.core.codec import decode, encode

_SHAPES = [(16, 16), (40, 40), (17, 33), (130, 70), (70, 130), (150, 200), (15, 300), (300, 15), (1, 1)]


def _img(h, w, ch, seed=3):
    """Metade suave (superficies) + metade texturizada (residual)."""
    rng = np.random.default_rng(seed + h * 31 + w)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    base = 60 + 0.5 * x + 0.3 * y + 0.0008 * x * y
    base[:, w // 2:] += rng.normal(0, 25, (h, w - w // 2))
    planes = [np.clip(base + 9 * c + rng.normal(0, 0.4, (h, w)), 0, 255) for c in range(ch)]
    out = np.stack(planes, axis=2).astype(np.uint8)
    return out[:, :, 0] if ch == 1 else out


def _linf(a, b):
    return int(np.abs(a.astype(int) - b.astype(int)).max())


@pytest.mark.parametrize("h,w", _SHAPES)
@pytest.mark.parametrize("ch", [1, 3])
def test_lossless_e_linf(h, w, ch):
    img = _img(h, w, ch)
    data, _ = encode(img, (0, 0, 0), exp_quadtree=True)
    assert np.array_equal(decode(data), img)
    for t in (2, 6):
        data, st = encode(img, (t, t, t), exp_quadtree=True)
        out = decode(data)
        assert out.shape == img.shape
        assert _linf(out, img) <= t
        assert np.array_equal(out, st["recon"].reshape(out.shape))  # decoder == reconstrucao do encoder


@pytest.mark.parametrize("h,w", [(64, 64), (130, 70), (150, 200)])
def test_ycocg_decoder_igual_ao_encoder(h, w):
    img = _img(h, w, 3)
    data, st = encode(img, (4, 4, 4), ycocg=True, exp_quadtree=True)
    assert np.array_equal(decode(data), st["recon"].reshape(img.shape))


def test_gera_superficies_e_economiza():
    img = _img(256, 256, 3)
    base, _ = encode(img, (6, 6, 6))
    data, st = encode(img, (6, 6, 6), exp_quadtree=True)
    assert st["surface_px"] > 0.2 * img.size
    assert len(data) < len(base)
    assert _linf(decode(data), img) <= 6


def test_header_digc_com_flag_e_sem_flag_igual_ao_padrao():
    img = _img(64, 64, 3)
    data, _ = encode(img, (3, 3, 3), exp_quadtree=True)
    assert data[:4] == b"DIGC" and bs.is_quadtree(data)
    assert bs.unpack_header(data)[8] == 0  # topologia lscan
    off, _ = encode(img, (3, 3, 3), exp_quadtree=False)
    default, _ = encode(img, (3, 3, 3))
    assert off == default and not bs.is_quadtree(default)


def test_quadtree_so_com_lscan_sem_inter():
    img = _img(40, 40, 1)
    with pytest.raises(ValueError, match="lscan"):
        encode(img, (0, 0, 0), topology="fib", exp_quadtree=True)
    with pytest.raises(ValueError, match="lscan"):
        encode(img, (0, 0, 0), inter=True, exp_quadtree=True)


def test_dimensoes_sem_blocos_completos_sao_so_residual():
    img = _img(15, 300, 1)
    data, st = encode(img, (4, 4, 4), exp_quadtree=True)
    assert st["surface_px"] == 0
    assert _linf(decode(data), img) <= 4


@pytest.mark.parametrize("b", qt.SIZES)
@pytest.mark.parametrize("degree", range(3))
def test_pseudo_inversa_reproduz_polinomio(b, degree):
    u = (2.0 * np.arange(b) - (b - 1)) / (b - 1)
    x, y = np.meshgrid(u, u)
    block = np.rint(120 + np.zeros((b, b)) + (20 * x - 15 * y if degree else 0)
                    + (10 * x * y + 8 * x * x if degree == 2 else 0))
    fit = qt.fit_block(block.astype(np.int64), 1)
    assert fit is not None and fit[0] <= degree
    assert qt.render(b, fit[0], fit[1]).shape == (b, b)


def test_borda_exige_metade_da_tolerancia():
    b = 16
    block = np.full((b, b), 100, dtype=np.int64)
    block[0, 5] = 103  # so na borda: erro 3 > T // 2 = 2 (T = 4) para qualquer grau
    assert qt.fit_block(block, 4) is None
    block[0, 5] = 102
    assert qt.fit_block(block, 4) is not None


def test_serializacao_do_plano():
    img = _img(150, 200, 1)[:, :]
    blob, rec, mask = qt.encode_plane(img, 4)
    rec2, mask2 = qt.decode_plane(blob, 200, 150)
    assert np.array_equal(mask, mask2) and np.array_equal(rec[mask], rec2[mask2])
    assert int(np.abs(rec - img.astype(np.int64))[mask].max()) <= 4
    with pytest.raises(ValueError, match="corrompida"):
        qt.decode_plane(blob[:-3], 200, 150)


def test_cli_encode_decode_automatico(tmp_path):
    from PIL import Image
    img = _img(90, 130, 3)
    src, dst, out = tmp_path / "a.png", tmp_path / "a.digc", tmp_path / "b.png"
    Image.fromarray(img).save(src)
    cli.main(["encode", "light-2", str(src), str(dst), "--exp-quadtree"])
    cli.main(["decode", str(dst), str(out)])
    assert _linf(np.asarray(Image.open(out)), img) <= 2
    assert bs.is_quadtree(dst.read_bytes())


# ---- backend nativo (C) da quadtree: bytes identicos ao caminho Numba/Python ----
_native = pytest.mark.skipif(not __import__("diagcodec.core.native_bridge", fromlist=["x"]).available(),
                             reason="biblioteca nativa nao compilada")


@_native
@pytest.mark.parametrize("h,w", [(40, 40), (17, 33), (130, 70), (150, 200), (15, 300), (1, 1)])
@pytest.mark.parametrize("ch", [1, 3])
@pytest.mark.parametrize("t,ycocg", [(0, False), (4, False), (8, True)])
def test_nativo_identico_ao_numba(monkeypatch, h, w, ch, t, ycocg):
    img = _img(h, w, ch)
    monkeypatch.setenv("DGC_QT_NATIVE", "0")
    ref, st_ref = encode(img, (t, t, t), ycocg=ycocg, exp_quadtree=True)
    out_ref = decode(ref)
    monkeypatch.setenv("DGC_QT_NATIVE", "1")
    nat, st_nat = encode(img, (t, t, t), ycocg=ycocg, exp_quadtree=True)
    assert nat == ref
    assert np.array_equal(st_nat["recon"], st_ref["recon"])
    assert np.array_equal(decode(nat), out_ref)


@_native
def test_plano_nativo_igual_ao_python():
    from diagcodec.core import native_bridge as nb
    img = _img(150, 200, 1)
    for t in (0, 3, 10):
        b_py, r_py, m_py = qt.encode_plane(img, t)
        b_c, r_c, m_c = nb.qt_encode_plane(img, t)
        assert b_c == b_py and np.array_equal(m_c, m_py) and np.array_equal(r_c[m_c], r_py[m_py])
        r_d, m_d = nb.qt_decode_plane(b_c, 200, 150)
        assert np.array_equal(m_d, m_c) and np.array_equal(r_d[m_d], r_c[m_c])
    with pytest.raises(ValueError, match="corrompida"):
        nb.qt_decode_plane(b_c[:-2], 200, 150)
