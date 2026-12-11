"""Header .digc: lscan segue DGC1 identico ao original; outras topologias usam DGC2."""
import struct

import pytest

from diagcodec.core import bitstream as bs
from diagcodec.core.topology import TOPOLOGIES


def _legacy_header(w, h, ch, tol, flags=0):
    return struct.pack("<4sHHB3B", b"DGC1", w, h, ch | flags, *tol)


@pytest.mark.parametrize("ch", [1, 3])
@pytest.mark.parametrize("ycocg,inter,interch", [(False, False, False), (True, False, False), (False, True, True)])
def test_lscan_header_identico_ao_formato_original(ch, ycocg, inter, interch):
    flags = (0x80 if ycocg else 0) | (0x40 if inter else 0) | (0x20 if interch else 0)
    got = bs.pack_header(640, 480, ch, (4, 5, 6), ycocg, inter, interch)
    assert got == _legacy_header(640, 480, ch, (4, 5, 6), flags)
    assert got == bs.pack_header(640, 480, ch, (4, 5, 6), ycocg, inter, interch, topology=0)
    assert bs.unpack_header(got) == (640, 480, ch, ycocg, inter, interch, (4, 5, 6), bs.HEADER.size, 0)


@pytest.mark.parametrize("topology", range(1, len(TOPOLOGIES)))
@pytest.mark.parametrize("ch", [1, 3])
def test_roundtrip_topologia(topology, ch):
    data = bs.pack_header(100, 50, ch, (1, 2, 3), False, False, ch == 3, topology)
    assert data[:4] == b"DGC2"
    assert bs.unpack_header(data) == (100, 50, ch, False, False, ch == 3, (1, 2, 3), bs.HEADER.size, topology)


@pytest.mark.parametrize("topology", [4, 5, 7, -1])
def test_pack_recusa_topologia_invalida(topology):
    with pytest.raises(ValueError, match="Topologia"):
        bs.pack_header(10, 10, 1, (0, 0, 0), topology=topology)


@pytest.mark.parametrize("topology", [0, 4, 5, 6, 7])
def test_unpack_recusa_topologia_invalida_em_dgc2(topology):
    raw = struct.pack("<4sHHB3B", b"DGC2", 10, 10, 1 | (topology << 2), 0, 0, 0)
    with pytest.raises(ValueError, match="Topologia"):
        bs.unpack_header(raw)


def test_decoder_dgc1_antigo_recusa_dgc2():
    """Replica o unpack_header anterior a v3: so conhece DGC1, entao recusa DGC2 pelo magic."""
    def old_unpack(buf):
        magic, w, h, ch, t0, t1, t2 = struct.unpack_from("<4sHHB3B", buf, 0)
        if magic != b"DGC1":
            raise ValueError("Arquivo .digc invalido (magic bytes)")
        return w, h, ch & 0x1F

    assert old_unpack(bs.pack_header(10, 10, 3, (0, 0, 0))) == (10, 10, 3)
    with pytest.raises(ValueError, match="magic"):
        old_unpack(bs.pack_header(10, 10, 3, (0, 0, 0), topology=2))


def test_magic_invalido():
    with pytest.raises(ValueError, match="magic"):
        bs.unpack_header(b"XXXX" + bytes(8))
