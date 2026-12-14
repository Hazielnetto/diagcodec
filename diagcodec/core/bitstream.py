"""Serializacao binaria do formato .digc (little-endian)."""
import struct

MAGIC = b"DIGC"  # unico magic gravado, em todos os modos (sem numero de versao)
LEGACY_MAGIC = b"DGC1"  # so leitura: arquivos antigos de laboratorio (lscan)
LEGACY_MAGIC2 = b"DGC2"  # so leitura: arquivos antigos de laboratorio (outras topologias)
TOPOLOGY_SHIFT = 2
N_TOPOLOGIES = 4  # ids 0..3 (ver topology.TOPOLOGIES), nos bits 2..3 do byte de canais
HEADER = struct.Struct("<4sHHB3B")  # magic, W, H, canais, T0..T2


# Byte de canais: bits 0..1 = canais; bits 2..3 = id da topologia; bit 4 = quadtree (--exp-quadtree);
# bit 5 = interch; bit 6 = inter; bit 7 = YCoCg-R. (O magic antigo DGC2 usava os bits 2..4 para a topologia.)
# Extensoes e experimentos novos entram aqui, em bits reservados do proprio byte (nunca em outro magic).
COLOR_FLAG = 0x80  # bit 7 do byte de canais: YCoCg-R
INTER_FLAG = 0x40  # bit 6: bitmap de modo delta presente
INTERCH_FLAG = 0x20  # bit 5: predicao inter-canal G -> R,B
QUADTREE_FLAG = 0x10  # bit 4: payload da quadtree 2D (por canal) logo apos o header, antes dos streams do lscan


def pack_header(width, height, channels, tol, ycocg=False, inter=False, interch=False, topology=0,
                quadtree=False):
    """Grava sempre o magic DIGC. O id da topologia (0 = lscan) vai nos bits 2..3 do byte de canais."""
    flags = ((COLOR_FLAG if ycocg else 0) | (INTER_FLAG if inter else 0)
             | (INTERCH_FLAG if interch else 0) | (QUADTREE_FLAG if quadtree else 0))
    if not 0 <= topology < N_TOPOLOGIES:
        raise ValueError("Topologia .digc desconhecida")
    return HEADER.pack(MAGIC, width, height, channels | (topology << TOPOLOGY_SHIFT) | flags, *tol)


def unpack_header(buf: bytes):
    """Retorna (w, h, canais, ycocg, inter, interch, tol, tamanho_do_header, topologia).
    Aceita DIGC e, so na leitura, os magics antigos DGC1 (lscan) e DGC2 (topologia nos bits 2..4)."""
    magic, w, h, ch, t0, t1, t2 = HEADER.unpack_from(buf, 0)
    if magic == MAGIC:
        topology, channels = (ch >> TOPOLOGY_SHIFT) & 0x03, ch & 0x03
    elif magic == LEGACY_MAGIC:
        topology, channels = 0, ch & 0x1F
    elif magic == LEGACY_MAGIC2:
        topology, channels = (ch >> TOPOLOGY_SHIFT) & 0x07, ch & 0x03
        if topology == 0:
            raise ValueError("Topologia .digc desconhecida")
    else:
        raise ValueError("Arquivo .digc invalido (magic bytes)")
    if topology >= N_TOPOLOGIES:
        raise ValueError("Topologia .digc desconhecida")
    return (w, h, channels, bool(ch & COLOR_FLAG), bool(ch & INTER_FLAG),
            bool(ch & INTERCH_FLAG), (t0, t1, t2), HEADER.size, topology)

def is_quadtree(buf: bytes) -> bool:
    """True se o header e DIGC com o flag da quadtree (--exp-quadtree). Magics antigos nunca a usam."""
    magic, _w, _h, ch = struct.unpack_from("<4sHHB", buf, 0)
    return magic == MAGIC and bool(ch & QUADTREE_FLAG)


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
