"""Geometria das topologias: cobertura exata, causalidade dos vizinhos e equivalencia em imagens quadradas."""
import numpy as np
import pytest

from diagcodec.core.topology import TOPOLOGIES, build_tables

_SMALL = [(1, 1), (1, 9), (9, 1), (2, 2), (3, 17), (17, 3), (10, 11), (12, 10), (5, 16), (16, 5),
          (20, 60), (60, 20), (37, 37), (7, 64), (64, 7)]
_BIG = [(960, 720), (4368, 2457)]
_NEW = ("lscan_ext", "bresenham_ext")


def _check(tb, w, h):
    n = w * h
    assert len(tb.cur) == n
    assert np.array_equal(np.sort(tb.cur), np.arange(n)), "cobertura: pixel repetido ou omitido"
    t = np.empty(n, dtype=np.int64)
    t[tb.cur] = np.arange(n)
    has = tb.has.astype(bool)
    pos = np.arange(n)
    for name in ("aidx", "apidx", "anidx"):
        idx = getattr(tb, name)[has].astype(np.int64)
        assert idx.min(initial=0) >= 0 and idx.max(initial=0) < n
        assert (t[idx] < pos[has]).all(), f"{name} usa pixel ainda nao visitado"
    rays = tb.kinds == 1
    first = tb.cur[tb.starts[rays]]
    assert (t[tb.prevs[rays]] < t[first]).all(), "prev do raio ainda nao visitado"


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("w,h", _SMALL)
def test_cobertura_e_causalidade(topology, w, h):
    _check(build_tables(w, h, topology), w, h)


@pytest.mark.parametrize("topology", _NEW)
@pytest.mark.parametrize("w,h", _BIG)
def test_cobertura_e_causalidade_grandes(topology, w, h):
    _check(build_tables(w, h, topology), w, h)


@pytest.mark.parametrize("s", [1, 2, 3, 8, 33])
def test_quadrada_igual_ao_lscan(s):
    ref = build_tables(s, s, "lscan")
    for topology in _NEW:
        tb = build_tables(s, s, topology)
        for name in ("kinds", "starts", "lens", "prevs", "cur", "has"):
            assert np.array_equal(getattr(tb, name), getattr(ref, name)), (topology, name)
        has = ref.has.astype(bool)
        for name in ("aidx", "apidx", "anidx"):
            assert np.array_equal(getattr(tb, name)[has], getattr(ref, name)[has]), (topology, name)


def test_lscan_ext_sem_serpentina():
    """Em W > H todos os bracos horizontais crescem da esquerda para a direita."""
    tb = build_tables(40, 12, "lscan_ext")
    for it in range(tb.n_items):
        if tb.kinds[it] == 1:
            s, n = int(tb.starts[it]), int(tb.lens[it])
            c = tb.cur[s:s + n]
            d = np.diff(c)
            assert (d > 0).all()


def test_bresenham_diagonal_vai_de_canto_a_canto():
    for w, h in [(40, 12), (12, 40), (100, 7), (7, 100)]:
        tb = build_tables(w, h, "bresenham_ext")
        anchors = tb.cur[tb.starts[tb.kinds == 0]]
        assert anchors[0] == 0
        assert anchors[-1] == w * h - 1
        assert len(anchors) == min(w, h)
