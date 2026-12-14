"""Metricas e tabela do subcomando `diagcodec compare` (sem dependencias alem de numpy/Pillow).

Todas as imagens sao promovidas a RGB (H, W, 3) uint8 para comparar. Vies = media(variante - referencia):
positivo significa que a variante e mais clara/mais forte naquele canal."""
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from ..core.codec import decode
from ..core.color import rgb_to_ycocg

RASTER_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
DIGC_EXT = ".digc"
SUPPORTED_EXTS = RASTER_EXTS + (DIGC_EXT,)
_SSIM_WIN = 7
_SSIM_BAND = 512  # linhas por faixa: limita a memoria em imagens grandes


class CompareError(ValueError):
    """Entrada invalida do compare (extensao, modo ou dimensoes)."""


def load_any(path: str) -> np.ndarray:
    """Le .digc (decodifica em memoria) ou raster comum. Retorna (H, W, 3) uint8."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise CompareError(f"Extensao nao suportada em '{path}'. Use: {', '.join(SUPPORTED_EXTS)}")
    if not os.path.isfile(path):
        raise CompareError(f"Arquivo nao encontrado: {path}")
    if ext == DIGC_EXT:
        with open(path, "rb") as f:
            arr = decode(f.read())
    else:
        im = Image.open(path)
        if im.mode in ("I;16", "I", "F"):
            raise CompareError(f"Modo '{im.mode}' nao suportado em '{path}': use imagens 8-bit.")
        arr = np.asarray(im.convert("RGB") if im.mode not in ("L", "RGB") else im, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return np.ascontiguousarray(arr)


def _box_mean(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM medio (janela uniforme 7x7, K1=0,01, K2=0,03, L=255), media dos canais. Imagens menores que a
    janela usam as estatisticas globais."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    h, w = a.shape[:2]
    k = _SSIM_WIN
    total = 0.0
    for ch in range(a.shape[2]):
        x = a[:, :, ch].astype(np.float64)
        y = b[:, :, ch].astype(np.float64)
        if min(h, w) < k:
            mx, my = x.mean(), y.mean()
            vx, vy, cxy = x.var(), y.var(), ((x - mx) * (y - my)).mean()
            total += ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
            continue
        acc, cnt = 0.0, 0
        for r0 in range(0, h - k + 1, _SSIM_BAND):
            r1 = min(r0 + _SSIM_BAND + k - 1, h)
            xs, ys = x[r0:r1], y[r0:r1]
            mx, my = _box_mean(xs, k), _box_mean(ys, k)
            vx = _box_mean(xs * xs, k) - mx * mx
            vy = _box_mean(ys * ys, k) - my * my
            cxy = _box_mean(xs * ys, k) - mx * my
            m = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
            acc += float(m.sum())
            cnt += m.size
        total += acc / cnt
    return total / a.shape[2]


def _psnr(mse: float) -> float:
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def compute_metrics(ref: np.ndarray, img: np.ndarray) -> dict:
    """Metricas de `img` contra `ref` (ambas (H, W, 3) uint8)."""
    d = img.astype(np.int64) - ref.astype(np.int64)
    ad = np.abs(d)
    dy = rgb_to_ycocg(img).astype(np.int64) - rgb_to_ycocg(ref).astype(np.int64)
    mse_ch = (d ** 2).mean(axis=(0, 1))
    mse = float((d ** 2).mean())
    return {
        "psnr": _psnr(mse), "mse": mse, "ssim": ssim(ref, img), "linf": int(ad.max()), "l1": float(ad.mean()),
        "bias_rgb": [float(v) for v in d.mean(axis=(0, 1))],
        "bias_ycocg": [float(v) for v in dy.mean(axis=(0, 1))],
        "ch_psnr": [_psnr(float(v)) for v in mse_ch],
        "ch_linf": [int(v) for v in ad.max(axis=(0, 1))],
        "ch_l1": [float(v) for v in ad.mean(axis=(0, 1))],
        "equal_pct": 100.0 * float((ad.max(axis=2) == 0).mean()),
    }


@dataclass
class Entry:
    path: str
    role: str  # "ORIG" ou "var"
    img: np.ndarray
    size: int
    metrics: dict = field(default_factory=dict)
    bpp: float = 0.0
    ratio: float = 1.0  # tamanho em disco / tamanho em disco da original

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


def build_entries(paths, original=None) -> list:
    """[original, variantes...] com metricas. Sem `original`, o primeiro de `paths` e a referencia."""
    if not paths and original is None:
        raise CompareError("Informe ao menos uma imagem.")
    ordered = ([original] if original is not None else []) + list(paths)
    imgs = [load_any(p) for p in ordered]
    w0, h0 = imgs[0].shape[1], imgs[0].shape[0]
    bad = [f"{p} ({a.shape[1]}x{a.shape[0]})" for p, a in zip(ordered, imgs) if a.shape[:2] != (h0, w0)]
    if bad:
        raise CompareError(f"Dimensoes diferentes da referencia {ordered[0]} ({w0}x{h0}): {', '.join(bad)}")
    entries = []
    for i, (p, a) in enumerate(zip(ordered, imgs)):
        size = os.path.getsize(p)
        entries.append(Entry(p, "ORIG" if i == 0 else "var", a, size, compute_metrics(imgs[0], a),
                             size * 8 / (w0 * h0)))
    base = max(entries[0].size, 1)
    for e in entries:
        e.ratio = e.size / base
    return entries


def _num(v: float, spec: str) -> str:
    return "inf" if v == float("inf") else format(v, spec)


def format_table(entries) -> str:
    """Tabela de qualidade/tamanho e tabela de vies por canal (RGB e YCoCg)."""
    rows = [("#", "papel", "arquivo", "bytes", "bpp", "tam/orig", "PSNR dB", "SSIM", "Linf", "L1")]
    bias = [("#", "dR", "dG", "dB", "dY", "dCo", "dCg")]
    for i, e in enumerate(entries):
        m = e.metrics
        rows.append((str(i), "[ORIG]" if i == 0 else f"[{i}]", e.name, f"{e.size}", f"{e.bpp:.3f}",
                     f"{e.ratio:.3f}", _num(m["psnr"], ".2f"), f"{m['ssim']:.4f}", str(m["linf"]),
                     f"{m['l1']:.3f}"))
        bias.append((str(i), *(f"{v:+.3f}" for v in m["bias_rgb"] + m["bias_ycocg"])))

    def fmt(table, left=()):
        widths = [max(len(r[c]) for r in table) for c in range(len(table[0]))]
        lines = ["  ".join(cell.ljust(wd) if c in left else cell.rjust(wd)
                           for c, (cell, wd) in enumerate(zip(r, widths))) for r in table]
        lines.insert(1, "  ".join("-" * wd for wd in widths))
        return "\n".join(lines)

    h, w = entries[0].img.shape[:2]
    head = f"Resolucao: {w}x{h} | referencia: {entries[0].name} | vies = media(variante - referencia)"
    return f"{head}\n{fmt(rows, (1, 2))}\n\nVies por canal\n{fmt(bias)}"


def format_verbose(entries) -> str:
    """Detalhes por canal RGB de cada variante."""
    out = []
    for i, e in enumerate(entries):
        m = e.metrics
        out.append(f"[{i}] {e.name} ({e.role}) | MSE {m['mse']:.4f} | RMSE {np.sqrt(m['mse']):.4f} | "
                   f"pixels identicos {m['equal_pct']:.2f}%")
        for c, nm in enumerate("RGB"):
            out.append(f"     {nm}: PSNR {_num(m['ch_psnr'][c], '.2f')} dB | Linf {m['ch_linf'][c]} | "
                       f"L1 {m['ch_l1'][c]:.3f} | vies {m['bias_rgb'][c]:+.3f}")
        out.append(f"     YCoCg vies: Y {m['bias_ycocg'][0]:+.3f} | Co {m['bias_ycocg'][1]:+.3f} | "
                   f"Cg {m['bias_ycocg'][2]:+.3f}")
    return "\n".join(out)
