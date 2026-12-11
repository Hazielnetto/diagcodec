"""Serializacao binaria do formato .digc (little-endian)."""
import struct

MAGIC = b"DGC1"
MAGIC2 = b"DGC2"  # topologia diferente de lscan (id nos bits 2..4 do byte de canais)
TOPOLOGY_SHIFT = 2
N_TOPOLOGIES = 4  # ids 0..3 (ver topology.TOPOLOGIES); 4..7 reservados
HEADER = struct.Struct("<4sHHB3B")  # magic, W, H, canais, T0..T2


COLOR_FLAG = 0x80  # bit 7 do byte de canais: YCoCg-R
INTER_FLAG = 0x40  # bit 6: bitmap de modo delta presente
INTERCH_FLAG = 0x20  # bit 5: predicao inter-canal G -> R,B


def pack_header(width, height, channels, tol, ycocg=False, inter=False, interch=False, topology=0):
    """topology 0 (lscan) grava DGC1, identico ao formato original. Os demais gravam DGC2 e guardam
    o id da topologia nos bits 2..4 do byte de canais (decoders DGC1 recusam o arquivo)."""
    flags = ((COLOR_FLAG if ycocg else 0) | (INTER_FLAG if inter else 0)
             | (INTERCH_FLAG if interch else 0))
    if topology == 0:
        return HEADER.pack(MAGIC, width, height, channels | flags, *tol)
    if not 0 < topology < N_TOPOLOGIES:
        raise ValueError("Topologia .digc desconhecida")
    return HEADER.pack(MAGIC2, width, height, channels | (topology << TOPOLOGY_SHIFT) | flags, *tol)


def unpack_header(buf: bytes):
    """Retorna (w, h, canais, ycocg, inter, interch, tol, tamanho_do_header, topologia)."""
    magic, w, h, ch, t0, t1, t2 = HEADER.unpack_from(buf, 0)
    if magic == MAGIC:
        topology, channels = 0, ch & 0x1F
    elif magic == MAGIC2:
        topology, channels = (ch >> TOPOLOGY_SHIFT) & 0x07, ch & 0x03
        if not 0 < topology < N_TOPOLOGIES:
            raise ValueError("Topologia .digc desconhecida")
    else:
        raise ValueError("Arquivo .digc invalido (magic bytes)")
    return (w, h, channels, bool(ch & COLOR_FLAG), bool(ch & INTER_FLAG),
            bool(ch & INTERCH_FLAG), (t0, t1, t2), HEADER.size, topology)

def pack_packet(kind, length, a_q8, b_q16, literal) -> bytes:
    if length <= 31:
        out = bytes([(kind << 6) | length])
    else:
        out = bytes([(kind << 6) | 0x20 | (length & 31), length >> 5])
    if kind == 1:
        out += struct.pack("<h", a_q8)
    elif kind == 2:
        out += struct.pack("<hh", a_q8, b_q16)
    return out


def read_packet(buf, pos):
    """Retorna ((tipo, L, a, b, literal), nova_pos)."""
    first = buf[pos]
    pos += 1
    kind = first >> 6
    length = first & 31
    if first & 0x20:
        length |= buf[pos] << 5
        pos += 1
    a = b = 0
    literal = b""
    if kind == 1:
        (a,) = struct.unpack_from("<h", buf, pos)
        pos += 2
    elif kind == 2:
        a, b = struct.unpack_from("<hh", buf, pos)
        pos += 4
    return (kind, length, a, b, literal), pos
