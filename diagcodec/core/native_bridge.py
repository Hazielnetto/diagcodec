"""Ponte ctypes para a biblioteca nativa (diagcodec/native). Sem a biblioteca, `lib` e None e o
codec segue no caminho Numba/Python. Variavel DGC_NO_NATIVE=1 desativa o carregamento."""
import ctypes
import math
import os
from pathlib import Path

import numpy as np

ABI_VERSION = 4
_LIB_DIR = Path(__file__).resolve().parent.parent / "native" / "lib"
_NAME = ("diagcodec_native.dll" if os.name == "nt" else "libdiagcodec_native.so")

_u8p = ctypes.POINTER(ctypes.c_uint8)


def _load():
    if os.environ.get("DGC_NO_NATIVE") == "1":
        return None
    path = _LIB_DIR / _NAME
    if not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.dc_abi_version.restype = ctypes.c_int
        if lib.dc_abi_version() != ABI_VERSION:
            return None
        lib.dc_range_encode.restype = ctypes.c_int64
        lib.dc_range_encode.argtypes = [_u8p, _u8p, ctypes.c_int64, _u8p, ctypes.c_int64]
        lib.dc_range_decode.restype = ctypes.c_int64
        lib.dc_range_decode.argtypes = [_u8p, ctypes.c_int64, _u8p, ctypes.c_int64, _u8p]
        vp = ctypes.c_void_p
        lib.dc_encode_channel.restype = ctypes.c_int
        lib.dc_encode_channel.argtypes = [vp, vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                          ctypes.c_int32, vp, vp, vp, ctypes.c_int64, vp, vp, vp, vp, ctypes.c_int32,
                                          ctypes.c_int32, ctypes.c_int32]
        lib.dc_decode_channel.restype = ctypes.c_int
        lib.dc_decode_channel.argtypes = [vp, ctypes.c_int64, ctypes.c_int32, vp, ctypes.c_int64,
                                          vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, vp, vp, ctypes.c_int32]
        lib.dc_active_kernels.restype = ctypes.c_int
        lib.dc_force_kernels.restype = ctypes.c_int
        lib.dc_force_kernels.argtypes = [ctypes.c_int]
        lib.dc_error_plane.restype = ctypes.c_int
        lib.dc_error_plane.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, vp]
        return lib
    except OSError:
        return None


lib = _load()


def available() -> bool:
    return lib is not None


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_u8p)


def encode_symbols(ctxs: bytes, us: bytes) -> bytes:
    """Mesmo contrato de entropy.encode_symbols."""
    n = len(us)
    c = np.frombuffer(ctxs, dtype=np.uint8)
    u = np.frombuffer(us, dtype=np.uint8)
    out = np.empty(4 * n + 32, dtype=np.uint8)
    r = lib.dc_range_encode(_ptr(c), _ptr(u), n, _ptr(out), len(out))
    if r < 0:
        raise ValueError(f"dc_range_encode falhou ({r})")
    return out[:r].tobytes()


def decode_symbols(data: bytes, ctxs: bytes) -> bytes:
    """Decodifica len(ctxs) simbolos dado o vetor de contextos (uso em teste)."""
    d = np.frombuffer(data, dtype=np.uint8)
    c = np.frombuffer(ctxs, dtype=np.uint8)
    out = np.empty(len(c), dtype=np.uint8)
    r = lib.dc_range_decode(_ptr(d), len(d), _ptr(c), len(c), _ptr(out))
    if r < 0:
        raise ValueError(f"dc_range_decode falhou ({r})")
    return out.tobytes()


_LOG2 = np.array([math.log2(1.0 + m) for m in range(256)], dtype=np.float64)


def _vp(a):
    return None if a is None else a.ctypes.data


def vt_default() -> bool:
    """Raios verticais em espaco transposto (VT): padrao desde a v3. DGC_NATIVE_VT=0 volta ao percurso
    vertical direto (variante preservada para comparacao). As duas saidas sao byte a byte identicas."""
    return os.environ.get("DGC_NATIVE_VT", "1") != "0"


def encode_channel(plane: np.ndarray, tol: int, degree: int, eg=None, with_eg: bool = False, vt=None,
                   curve_tol: int = -1, curve_bias: int = -1):
    """plane: uint8 (H, W). eg: int16 (H, W) do canal G ou None. Sem modo delta.
    Retorna (stream_a, resid, ctxs, recon (H, W) uint8, (n_pacotes, n_raios)); com with_eg=True,
    acrescenta o plano de erro de predicao int16 (igual a error_plane(recon)), calculado na mesma passada."""
    h, w = plane.shape
    orig = np.ascontiguousarray(plane, dtype=np.uint8)
    n = h * w
    recon = np.zeros(n, dtype=np.uint8)
    a_out = np.empty(n + 65536, dtype=np.uint8)
    res = np.empty(n, dtype=np.uint8)
    ctx = np.empty(n, dtype=np.uint8)
    counts = np.zeros(4, dtype=np.int64)
    eg_out = np.zeros(n, dtype=np.int16) if with_eg else None
    if eg is not None:
        eg = np.ascontiguousarray(eg, dtype=np.int16)
    rc = lib.dc_encode_channel(_vp(orig), _vp(recon), w, h, tol, degree, _vp(eg), _vp(_LOG2),
                               _vp(a_out), len(a_out), _vp(res), _vp(ctx), _vp(counts), _vp(eg_out),
                               1 if (vt_default() if vt is None else vt) else 0, curve_tol, curve_bias)
    if rc != 0:
        raise ValueError(f"dc_encode_channel falhou ({rc})")
    ret = (a_out[:counts[0]].tobytes(), res[:counts[1]].tobytes(), ctx[:counts[1]].tobytes(),
           recon.reshape(h, w), (int(counts[2]), int(counts[3])))
    return ret + (eg_out.reshape(h, w),) if with_eg else ret


def decode_channel(a: bytes, mode: int, b: bytes, w: int, h: int, tol: int, eg=None, with_eg: bool = False,
                   vt=None):
    """Inverso de encode_channel. mode 0: b = residuos crus; mode 1: range coder.
    Com with_eg=True retorna (recon, plano de erro de predicao)."""
    ab = np.frombuffer(a, dtype=np.uint8)
    bb = np.frombuffer(b, dtype=np.uint8)
    recon = np.zeros(h * w, dtype=np.uint8)
    eg_out = np.zeros(h * w, dtype=np.int16) if with_eg else None
    if eg is not None:
        eg = np.ascontiguousarray(eg, dtype=np.int16)
    rc = lib.dc_decode_channel(_vp(ab), len(ab), mode, _vp(bb), len(bb), _vp(recon), w, h, tol, _vp(eg),
                               _vp(eg_out), 1 if (vt_default() if vt is None else vt) else 0)
    if rc != 0:
        raise ValueError(f"dc_decode_channel falhou ({rc})")
    if with_eg:
        return recon.reshape(h, w), eg_out.reshape(h, w)
    return recon.reshape(h, w)


def error_plane(recon: np.ndarray) -> np.ndarray:
    h, w = recon.shape
    rc_ = np.ascontiguousarray(recon, dtype=np.uint8)
    eg = np.zeros(h * w, dtype=np.int16)
    if lib.dc_error_plane(_vp(rc_), w, h, _vp(eg)) != 0:
        raise ValueError("dc_error_plane falhou")
    return eg.reshape(h, w)

def active_kernels() -> str:
    return "avx2" if lib.dc_active_kernels() else "scalar"


def force_kernels(avx2: bool) -> str:
    """Troca os kernels (testes). Retorna o que ficou ativo."""
    return "avx2" if lib.dc_force_kernels(1 if avx2 else 0) else "scalar"