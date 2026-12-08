import numpy as np


def evaluate(original: np.ndarray, recon: np.ndarray, compressed_bytes: int) -> dict:
    diff = original.astype(np.int64) - recon.astype(np.int64)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    return {
        "mse": mse,
        "psnr": psnr,
        "linf": int(np.abs(diff).max()),
        "bpp": compressed_bytes * 8 / (original.shape[0] * original.shape[1]),
        "ratio": original.size / compressed_bytes,
    }
