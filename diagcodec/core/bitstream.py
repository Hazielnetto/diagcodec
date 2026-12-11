"""Serializacao binaria do formato .digc (little-endian)."""
import struct

MAGIC = b"DGC1"
HEADER = struct.Struct("<4sHHB3B")  # magic, W, H, canais, T0..T2


COLOR_FLAG = 0x80  # bit 7 do byte de canais: YCoCg-R
INTER_FLAG = 0x40  # bit 6: bitmap de modo delta presente
INTERCH_FLAG = 0x20  # bit 5: predicao inter-canal G -> R,B


def pack_header(width, height, channels, tol, ycocg=False, inter=False, interch=False):
    flags = ((COLOR_FLAG if ycocg else 0) | (INTER_FLAG if inter else 0)
             | (INTERCH_FLAG if interch else 0))
    return HEADER.pack(MAGIC, width, height, channels | flags, *tol)


def unpack_header(buf: bytes):
    magic, w, h, ch, t0, t1, t2 = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError("Arquivo .digc invalido (magic bytes)")
    return (w, h, ch & 0x1F, bool(ch & COLOR_FLAG), bool(ch & INTER_FLAG),
            bool(ch & INTERCH_FLAG), (t0, t1, t2), HEADER.size)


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
