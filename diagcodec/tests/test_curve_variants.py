"""Variantes experimentais do encoder: --exp-curve-tol, --exp-curve-bias e --exp-chroma-tol-1x.

Elas so mudam escolhas do encoder: os arquivos decodificam com o decoder atual, o padrao nao muda e o
backend nativo gera os mesmos bytes que o Numba."""
import numpy as np
import pytest

from diagcodec.core import codec
from diagcodec.core import native_bridge as nb

_SHAPES = [(1, 1), (9, 1), (1, 9), (20, 60), (60, 20), (48, 48)]


def _img(h, w, ch=3, seed=3):
    rng = np.random.default_rng(seed + h * 31 + w)
    y, x = np.mgrid[0:h, 0:w]
    base = 60 + 1.3 * x + 0.7 * y + 20 * np.sin(x / 9.0) + 15 * np.cos(y / 13.0)
    planes = [np.clip(base + 25 * c + rng.normal(0, 1.5, (h, w)), 0, 255) for c in range(ch)]
    out = np.stack(planes, axis=2).astype(np.uint8)
    return out[:, :, 0] if ch == 1 else out


@pytest.fixture(params=["nativo", "numba"])
def backend(request, monkeypatch):
    if request.param == "nativo" and not nb.available():
        pytest.skip("biblioteca nativa nao compilada")
    monkeypatch.setattr(codec, "NATIVE_ENABLED", request.param == "nativo")
    return request.param


_VARIANTS = [{"curve_tol": 0}, {"curve_tol": 3}, {"curve_bias": 0}, {"curve_bias": 2},
             {"curve_tol": 4, "curve_bias": 1}]


@pytest.mark.parametrize("kw", _VARIANTS, ids=[str(k) for k in _VARIANTS])
@pytest.mark.parametrize("h,w", _SHAPES)
@pytest.mark.parametrize("tol", [0, 8])
def test_roundtrip_e_linf(backend, kw, h, w, tol):
    img = _img(h, w)
    data, _ = codec.encode(img, (tol,) * 3, **kw)
    out = codec.decode(data)
    assert int(np.abs(out.astype(int) - img.astype(int)).max()) <= tol
    if tol == 0:
        assert np.array_equal(out, img)


def test_padrao_inalterado(backend):
    img = _img(40, 70)
    base, _ = codec.encode(img, (6,) * 3)
    same, _ = codec.encode(img, (6,) * 3, curve_tol=None, curve_bias=None, chroma_tol_1x=False)
    big, _ = codec.encode(img, (6,) * 3, curve_tol=99)  # limitado a T: igual ao padrao
    assert base == same == big


def test_variantes_mudam_o_encoder_mas_nao_o_formato(backend):
    img = _img(64, 96)
    base, _ = codec.encode(img, (12,) * 3)
    for kw in ({"curve_tol": 3}, {"curve_bias": 1}):
        var, _ = codec.encode(img, (12,) * 3, **kw)
        assert var != base and var[:12] == base[:12]  # mesmo header


def test_vies_menor_com_curve_bias(backend):
    """Gradiente suave e T alto: a cadeia de formulas deriva; o limite de vies reduz o erro medio."""
    y, x = np.mgrid[0:200, 0:300]
    img = np.clip(40 + 0.35 * x + 0.2 * y, 0, 255).astype(np.uint8)
    errs = {}
    for name, kw in (("padrao", {}), ("bias", {"curve_bias": 1}), ("tol", {"curve_tol": 2})):
        out = codec.decode(codec.encode(img, (16,) * 3, **kw)[0])
        errs[name] = abs(float((out.astype(int) - img.astype(int)).mean()))
    assert errs["bias"] < errs["padrao"] and errs["tol"] < errs["padrao"]


def test_chroma_tol_1x(backend):
    y, x = np.mgrid[0:50, 0:80]
    img = np.stack([np.clip(40 + 2.5 * x, 0, 255), 120 + 60 * np.sin(y / 5.0 + x / 7.0),
                    np.clip(30 + 3.5 * y, 0, 255)], axis=2).astype(np.uint8)  # croma variando
    base, _ = codec.encode(img, (8,) * 3, ycocg=True)
    var, _ = codec.encode(img, (8,) * 3, ycocg=True, chroma_tol_1x=True)
    hdr = lambda d: tuple(d[9:12])  # noqa: E731  T0..T2 no header
    assert hdr(base) == (8, 16, 16) and hdr(var) == (8, 8, 8)
    assert codec.decode(var).shape == img.shape
    err = lambda d: np.abs(codec.decode(d).astype(int) - img.astype(int)).mean()  # noqa: E731
    assert err(var) < err(base)


def test_valores_negativos_recusados():
    with pytest.raises(ValueError):
        codec.encode(_img(4, 4), (4,) * 3, curve_tol=-1)


@pytest.mark.skipif(not nb.available(), reason="biblioteca nativa nao compilada")
@pytest.mark.parametrize("kw", _VARIANTS, ids=[str(k) for k in _VARIANTS])
@pytest.mark.parametrize("tol", [0, 5, 16])
@pytest.mark.parametrize("ycocg", [False, True])
def test_nativo_igual_ao_numba(monkeypatch, kw, tol, ycocg):
    img = _img(37, 81)
    monkeypatch.setattr(codec, "NATIVE_ENABLED", True)
    nat, _ = codec.encode(img, (tol,) * 3, ycocg=ycocg, **kw)
    monkeypatch.setattr(codec, "NATIVE_ENABLED", False)
    py, _ = codec.encode(img, (tol,) * 3, ycocg=ycocg, **kw)
    assert nat == py


# ----------------------- niveis ultra (corrigido) e ultra-legacy na CLI -----------------------
def _rgb_scene():
    y, x = np.mgrid[0:90, 0:140]
    sky = np.stack([40 + 0.2 * y, 110 + 0.3 * y, 150 + 0.1 * x], axis=2)
    rock = np.stack([170 + 0.3 * x, 80 + 0.2 * y, 50 + 0.1 * y], axis=2)
    img = np.where(((x - 90) ** 2 + (y - 70) ** 2 < 1500)[:, :, None], rock, sky)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("level", ["ultra", "ultra-legacy"])
def test_cli_niveis_ultra(tmp_path, level):
    from PIL import Image

    from diagcodec.cli import LEVELS, main

    img = _rgb_scene()
    src = tmp_path / "in.png"
    Image.fromarray(img).save(src)
    main(["encode", level, str(src), str(tmp_path / "out")])
    data = (tmp_path / "out.digc").read_bytes()
    tol, ycocg, opts = LEVELS[level]
    expected, _ = codec.encode(img, (tol,) * 3, ycocg=ycocg, **opts)
    assert data == expected
    main(["decode", str(tmp_path / "out.digc"), str(tmp_path / "out.png")])
    assert np.asarray(Image.open(tmp_path / "out.png")).shape == img.shape


def test_ultra_corrigido_x_legacy():
    from diagcodec.cli import LEVELS

    img = _rgb_scene()
    assert LEVELS["ultra-legacy"][2] == {} and LEVELS["ultra"][2] != {}
    legacy, _ = codec.encode(img, (16,) * 3, ycocg=True)
    fixed, _ = codec.encode(img, (16,) * 3, ycocg=True, **LEVELS["ultra"][2])
    err = lambda d: np.abs(codec.decode(d).astype(int) - img.astype(int))  # noqa: E731
    assert err(fixed).max() <= 3 * 16  # T em Y, Co e Cg: erro RGB limitado a 3T
    assert err(fixed).mean() <= err(legacy).mean()
