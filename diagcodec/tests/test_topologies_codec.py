"""Roundtrip do codec com cada topologia (lossless bit a bit e near-lossless com L_inf <= T)."""
import numpy as np
import pytest

from diagcodec.core.codec import decode, encode
from diagcodec.core.topology import TOPOLOGIES

_SHAPES = [(1, 1), (1, 9), (9, 1), (5, 16), (16, 5), (20, 60), (60, 20), (37, 37), (3, 100), (100, 3)]


def _img(h, w, ch, seed=1):
    rng = np.random.default_rng(seed + h * 97 + w)
    y, x = np.mgrid[0:h, 0:w]
    base = 100 + 0.4 * x + 0.2 * y + 30 * np.sin(x / 7.0)
    base[(y // 5 + x // 9) % 3 == 0] += 20
    planes = [np.clip(base + 12 * c + rng.normal(0, 2, (h, w)), 0, 255) for c in range(ch)]
    out = np.stack(planes, axis=2).astype(np.uint8)
    return out[:, :, 0] if ch == 1 else out


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("h,w", _SHAPES)
@pytest.mark.parametrize("ch", [1, 3])
def test_lossless_e_near_lossless(topology, h, w, ch):
    img = _img(h, w, ch)
    data, _ = encode(img, (0, 0, 0), topology=topology)
    assert np.array_equal(decode(data), img)
    data4, _ = encode(img, (4, 4, 4), topology=topology)
    assert int(np.abs(decode(data4).astype(int) - img.astype(int)).max()) <= 4


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_magic_e_topologia_no_header(topology):
    data, _ = encode(_img(12, 20, 3), (0, 0, 0), topology=topology)
    assert data[:4] == (b"DGC1" if topology == "lscan" else b"DGC2")


@pytest.mark.parametrize("topology", TOPOLOGIES[1:])
def test_ycocg_e_sem_interch(topology):
    img = _img(24, 40, 3)
    for kw in ({"ycocg": True}, {"interch": False}):
        data, _ = encode(img, (3, 3, 3), topology=topology, **kw)
        out = decode(data)
        assert out.shape == img.shape
        if not kw.get("ycocg"):
            assert int(np.abs(out.astype(int) - img.astype(int)).max()) <= 3


def test_lscan_continua_identico_ao_formato_original():
    img = _img(30, 50, 3)
    explicit, _ = encode(img, (2, 2, 2), topology="lscan")
    default, _ = encode(img, (2, 2, 2))
    assert explicit == default and default[:4] == b"DGC1"


def test_inter_so_com_lscan():
    img = _img(10, 10, 1)
    with pytest.raises(ValueError, match="lscan"):
        encode(img, (0, 0, 0), inter=True, topology="lscan_ext")
    assert np.array_equal(decode(encode(img, (0, 0, 0), inter=True)[0]), img)


def test_topologia_desconhecida():
    with pytest.raises(ValueError, match="Topologia"):
        encode(_img(4, 4, 1), (0, 0, 0), topology="espiral")
