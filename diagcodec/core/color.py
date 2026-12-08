"""YCoCg-R de 8 bits (com perda de 1 bit na crominancia). Usado apenas com T > 0."""
import numpy as np


def rgb_to_ycocg(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[:, :, i].astype(np.int64) for i in range(3))
    co = (r - b) >> 1
    t = b + co
    cg = (g - t) >> 1
    y = t + cg
    return np.stack([y, co + 128, cg + 128], axis=2).astype(np.uint8)


def ycocg_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y = ycc[:, :, 0].astype(np.int64)
    co = ycc[:, :, 1].astype(np.int64) - 128
    cg = ycc[:, :, 2].astype(np.int64) - 128
    t = y - cg
    g = t + 2 * cg
    b = t - co
    r = b + 2 * co
    return np.clip(np.stack([r, g, b], axis=2), 0, 255).astype(np.uint8)
