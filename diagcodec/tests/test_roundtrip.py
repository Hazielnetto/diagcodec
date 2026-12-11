import hashlib

import numpy as np
import pytest

from diagcodec.core.codec import decode, encode


@pytest.mark.parametrize("shape", [(16, 16, 3), (20, 12, 3), (12, 20, 3), (9, 17), (1, 5), (7, 1)])
def test_lossless_roundtrip(shape):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    # trechos suaves para exercitar constante/linear
    img[: shape[0] // 2] = (np.arange(shape[1])[None, :, None] * 2 if len(shape) == 3
                            else np.arange(shape[1])[None, :] * 2) % 256
    data, _ = encode(img, (0, 0, 0))
    out = decode(data)
    assert hashlib.sha256(out.tobytes()).digest() == hashlib.sha256(img.tobytes()).digest()


def test_lossy_respects_tolerance():
    rng = np.random.default_rng(1)
    img = np.clip(np.linspace(0, 255, 40 * 30)[:, None].reshape(30, 40, 1).repeat(3, 2)
                  + rng.integers(-3, 4, (30, 40, 3)), 0, 255).astype(np.uint8)
    data, st = encode(img, (4, 4, 4))
    out = decode(data)
    assert np.array_equal(out, st["recon"])
    # RGB lossy usa YCoCg-R: L_inf em RGB nao e garantido, apenas o PSNR
    mse = np.mean((out.astype(float) - img.astype(float)) ** 2)
    assert 10 * np.log10(255 ** 2 / mse) > 30


def test_lossy_gray_linf():
    rng = np.random.default_rng(2)
    img = np.clip(np.linspace(0, 255, 1200).reshape(30, 40) + rng.integers(-3, 4, (30, 40)), 0, 255).astype(np.uint8)
    data, st = encode(img, (4, 0, 0))
    out = decode(data)
    assert np.array_equal(out, st["recon"][:, :, 0])
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 4


@pytest.mark.parametrize("tol", [0, 2, 6])
def test_quadratic_roundtrip_and_tolerance(tol):
    x = np.arange(64)
    row = np.clip(20 + 3 * x - 0.03 * x * x, 0, 255)
    img = np.tile(row, (64, 1)).astype(np.uint8)[:, :, None].repeat(3, 2)
    data, st = encode(img, (tol,) * 3, 2)
    out = decode(data)
    assert np.array_equal(out, st["recon"])
    assert np.abs(out.astype(int) - img.astype(int)).max() <= tol


@pytest.mark.parametrize("shape", [(20, 12, 3), (12, 20, 3), (16, 16)])
@pytest.mark.parametrize("tol", [0, 3])
@pytest.mark.parametrize("opts", [{"inter": True}, {"ycocg": True}])
def test_option_roundtrips(shape, tol, opts):
    rng = np.random.default_rng(3)
    base = np.linspace(0, 255, int(np.prod(shape))).reshape(shape)
    img = np.clip(base + rng.integers(-5, 6, shape), 0, 255).astype(np.uint8)
    data, st = encode(img, (tol,) * 3, 2, **opts)
    out = decode(data)
    assert np.array_equal(out, st["recon"] if len(shape) == 3 else st["recon"][:, :, 0])
    if tol == 0 and "ycocg" not in opts:
        assert np.array_equal(out, img)


def test_entropy_coder_roundtrip():
    from diagcodec.core.entropy import Decoder, encode_symbols
    rng = np.random.default_rng(5)
    ctxs = rng.integers(0, 8, 5000, dtype=np.uint8).tobytes()
    us = np.minimum(rng.geometric(0.1, 5000), 255).astype(np.uint8).tobytes()  # inclui escapes
    dec = Decoder(encode_symbols(ctxs, us))
    assert bytes(dec.get(c) for c in ctxs) == us


@pytest.mark.parametrize("tol", [0, 3])
def test_arithmetic_stream_selected_and_roundtrip(tol):
    import struct
    rng = np.random.default_rng(6)
    base = np.add.outer(np.arange(80), np.arange(80)) * 1.5
    img = np.clip(base[:, :, None] + rng.normal(0, 4, (80, 80, 3)), 0, 255).astype(np.uint8)
    data, st = encode(img, (tol,) * 3)
    _, _, mode = struct.unpack_from("<IIB", data, 12)
    assert mode == 1  # coder aritmetico venceu o LZMA
    assert np.array_equal(decode(data), st["recon"])
    if tol == 0:
        assert np.array_equal(decode(data), img)


def test_curve_length_cap():
    from diagcodec.core.predictor import MAX_CURVE_LEN, count_const, fit_linear_int, fit_poly
    flat = np.full(1000, 7, dtype=np.int64)
    ramp = (np.arange(1000) + 7).clip(0, 255).astype(np.int64)
    assert count_const(flat, 0, 1000, 7, 0) == MAX_CURVE_LEN
    assert fit_linear_int(ramp, 0, 1000, 6, 0, 0)[1] <= MAX_CURVE_LEN
    for deg in (1, 2):
        assert fit_poly(ramp, 0, 200, 6, 0, deg, 0)[3] <= MAX_CURVE_LEN


def test_jit_and_pure_python_produce_identical_bytes():
    import os
    import subprocess
    import sys
    from diagcodec.core.jit import HAVE_NUMBA
    if not HAVE_NUMBA:
        pytest.skip("numba indisponivel: so ha um caminho")
    code = (
        "import numpy as np, hashlib;from diagcodec.core.codec import encode;"
        "r=np.random.default_rng(9);b=np.add.outer(np.arange(60),np.arange(70))*1.2;"
        "i=np.clip(b[:,:,None]+r.normal(0,3,(60,70,3)),0,255).astype(np.uint8);"
        "i[:20]=50;print(hashlib.sha256(encode(i,(2,2,2))[0]).hexdigest()+"
        "hashlib.sha256(encode(i,(0,0,0))[0]).hexdigest())")
    out = []
    for nojit in ("", "1"):
        env = dict(os.environ, DGC_NO_JIT=nojit, DGC_NO_NATIVE="1")  # compara Numba x Python puro, sem o nativo
        out.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                  text=True, check=True).stdout)
    assert out[0] == out[1]
