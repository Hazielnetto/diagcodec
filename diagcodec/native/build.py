"""Compila a biblioteca nativa em diagcodec/native/lib/. Uso: python -m diagcodec.native.build

Compilador (nesta ordem): variavel DC_CC, cl (MSVC), gcc, clang, `python -m ziglang cc`.
Fontes sem AVX2 usam o baseline x86-64; arquivos AVX2 (kernel) recebem -mavx2 / /arch:AVX2 so neles.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
INC = HERE / "include"
LIB = HERE / "lib"

BASE_SOURCES = ["range_coder.c", "predictor.c", "quadtree.c"]
AVX2_SOURCES = ["predictor_avx2.c"]


def lib_name() -> str:
    return "diagcodec_native.dll" if sys.platform == "win32" else (
        "diagcodec_native.dylib" if sys.platform == "darwin" else "libdiagcodec_native.so")


def find_compiler():
    """Retorna (tipo, comando_base) ou None. Tipo: 'msvc' ou 'gnu' (gcc/clang/zig cc)."""
    env = os.environ.get("DC_CC")
    if env:
        return ("msvc" if Path(env).stem.lower() == "cl" else "gnu"), env.split()
    if shutil.which("cl"):
        return "msvc", ["cl"]
    for name in ("gcc", "clang"):
        if shutil.which(name):
            return "gnu", [name]
    try:
        r = subprocess.run([sys.executable, "-m", "ziglang", "version"], capture_output=True)
        if r.returncode == 0:
            return "gnu", [sys.executable, "-m", "ziglang", "cc"]
    except OSError:
        pass
    return None


def build(verbose: bool = True) -> Path:
    cc = find_compiler()
    if cc is None:
        raise RuntimeError("Nenhum compilador C encontrado (cl, gcc, clang ou `pip install ziglang`).")
    kind, base = cc
    LIB.mkdir(exist_ok=True)
    out = LIB / lib_name()
    objs = []
    prof = os.environ.get("DC_PROFILE") == "1"  # contadores de ciclos em predictor.c (diagnostico)
    jobs = [(f, False) for f in BASE_SOURCES] + [(f, True) for f in AVX2_SOURCES]
    for fname, avx2 in jobs:
        src = SRC / fname
        obj = LIB / (src.stem + (".obj" if kind == "msvc" else ".o"))
        if kind == "msvc":
            cmd = base + ["/nologo", "/O2", "/std:c11", "/c", f"/I{INC}", f"/Fo{obj}", str(src)]
            if avx2:
                cmd.append("/arch:AVX2")
            if prof:
                cmd.append("/DDC_PROFILE")
        else:
            cmd = base + ["-std=c11", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-c", f"-I{INC}", "-o", str(obj), str(src)]
            baseline = "-mcpu=x86_64" if "ziglang" in base else "-march=x86-64"
            cmd.append("-mavx2" if avx2 else baseline)
            if prof:
                cmd.append("-DDC_PROFILE")
            if sys.platform != "win32":
                cmd.append("-fPIC")
        _run(cmd, verbose)
        objs.append(obj)
    if kind == "msvc":
        _run(base + ["/nologo", "/LD", f"/Fe{out}"] + [str(o) for o in objs], verbose)
    else:
        _run(base + ["-shared", "-o", str(out)] + [str(o) for o in objs], verbose)
    return out


def _run(cmd, verbose):
    if verbose:
        print(" ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE))
    if r.returncode != 0:
        raise RuntimeError(f"Falha de compilacao:\n{r.stdout}\n{r.stderr}")
    if verbose and r.stderr.strip():
        print(r.stderr)


if __name__ == "__main__":
    print("OK:", build())
