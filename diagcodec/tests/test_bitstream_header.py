"""Header .digc: magic unico DIGC em todos os modos; DGC1/DGC2 so sao aceitos na leitura (arquivos antigos)."""
import struct

import pytest

from diagcodec.core import bitstream as bs
from diagcodec.core.topology import TOPOLOGIES


def _raw(magic, w, h, ch, tol=(0, 0, 0)):
    return struct.pack("<4sHHB3B", magic, w, h, ch, *tol)


@pytest.mark.parametrize("ch", [1, 3])
@pytest.mark.parametrize("ycocg,inter,interch", [(False, False, False), (True, False, False), (False, True, True)])
def test_lscan_grava_digc_com_flags_no_byte_de_canais(ch, ycocg, inter, interch):
    flags = (0x80 if ycocg else 0) | (0x40 if inter else 0) | (0x20 if interch else 0)
    got = bs.pack_header(640, 480, ch, (4, 5, 6), ycocg, inter, interch)
    assert got == _raw(b"DIGC", 640, 480, ch | flags, (4, 5, 6))
    assert got == bs.pack_header(640, 480, ch, (4, 5, 6), ycocg, inter, interch, topology=0)
    assert bs.unpack_header(got) == (640, 480, ch, ycocg, inter, interch, (4, 5, 6), bs.HEADER.size, 0)


@pytest.mark.parametrize("topology", range(1, len(TOPOLOGIES)))
@pytest.mark.parametrize("ch", [1, 3])
def test_roundtrip_topologia(topology, ch):
    data = bs.pack_header(100, 50, ch, (1, 2, 3), False, False, ch == 3, topology)
    assert data[:4] == b"DIGC"
    assert bs.unpack_header(data) == (100, 50, ch, False, False, ch == 3, (1, 2, 3), bs.HEADER.size, topology)


@pytest.mark.parametrize("topology", [4, 5, 7, -1])
def test_pack_recusa_topologia_invalida(topology):
    with pytest.raises(ValueError, match="Topologia"):
        bs.pack_header(10, 10, 1, (0, 0, 0), topology=topology)


def test_flag_quadtree_no_bit_4_nao_confunde_com_topologia():
    data = bs.pack_header(10, 10, 3, (1, 1, 1), interch=True, quadtree=True)
    assert data[:4] == b"DIGC" and bs.is_quadtree(data)
    assert bs.unpack_header(data) == (10, 10, 3, False, False, True, (1, 1, 1), bs.HEADER.size, 0)
    assert data[8] == 3 | 0x20 | 0x10
    assert not bs.is_quadtree(bs.pack_header(10, 10, 3, (1, 1, 1)))


def test_magics_antigos_nunca_tem_quadtree():
    assert not bs.is_quadtree(_raw(b"DGC1", 10, 10, 1 | 0x10))


def test_nunca_grava_magic_antigo():
    for topology in range(len(TOPOLOGIES)):
        assert bs.pack_header(10, 10, 3, (0, 0, 0), topology=topology)[:4] == b"DIGC"


def test_le_arquivo_antigo_dgc1():
    raw = _raw(b"DGC1", 640, 480, 3 | 0x20, (4, 5, 6))
    assert bs.unpack_header(raw) == (640, 480, 3, False, False, True, (4, 5, 6), bs.HEADER.size, 0)


@pytest.mark.parametrize("topology", range(1, len(TOPOLOGIES)))
def test_le_arquivo_antigo_dgc2(topology):
    raw = _raw(b"DGC2", 100, 50, 1 | (topology << 2))
    assert bs.unpack_header(raw) == (100, 50, 1, False, False, False, (0, 0, 0), bs.HEADER.size, topology)


def test_dgc2_antigo_com_topologia_zero_e_invalido():
    with pytest.raises(ValueError, match="Topologia"):
        bs.unpack_header(_raw(b"DGC2", 10, 10, 1))


def test_magic_invalido():
    with pytest.raises(ValueError, match="magic"):
        bs.unpack_header(b"XXXX" + bytes(8))
