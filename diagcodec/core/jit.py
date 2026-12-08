"""Shim do Numba: usa @njit quando disponivel; senao as funcoes rodam em Python puro (lento)."""
import os

try:
    if os.environ.get("DGC_NO_JIT"):
        raise ImportError("Numba desabilitado por DGC_NO_JIT")
    from numba import njit as _njit

    HAVE_NUMBA = True

    def njit(func):
        return _njit(cache=True, nogil=True)(func)
except ImportError:  # ambiente leve: mesmo codigo, sem compilacao
    HAVE_NUMBA = False

    def njit(func):
        return func
