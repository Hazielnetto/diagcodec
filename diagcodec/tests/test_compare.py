"""Subcomando `diagcodec compare`: carga (.digc e raster), metricas, tabela, validacao e estado da janela."""
import numpy as np
import pytest
from PIL import Image

from diagcodec import cli, compare_view
from diagcodec.core.codec import encode
from diagcodec.metrics import compare as cmp
from diagcodec.metrics.evaluator import evaluate


def _img(h=48, w=64, ch=3, seed=5):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = 90 + 1.2 * x + 0.8 * y + 25 * np.sin(x / 6.0)
    planes = [np.clip(base + 10 * c + rng.normal(0, 3, (h, w)), 0, 255) for c in range(ch)]
    out = np.stack(planes, axis=2).astype(np.uint8)
    return out[:, :, 0] if ch == 1 else out


@pytest.fixture
def files(tmp_path):
    img = _img()
    orig = tmp_path / "orig.png"
    Image.fromarray(img).save(orig)
    digc = tmp_path / "v.digc"
    data, st = encode(img, (3, 3, 3))
    digc.write_bytes(data)
    jpg = tmp_path / "v.jpg"
    Image.fromarray(img).save(jpg, quality=60)
    return {"img": img, "orig": str(orig), "digc": str(digc), "jpg": str(jpg), "recon": st["recon"],
            "bytes": len(data), "dir": tmp_path}


def test_verbose_png_digc_jpg_sem_original(files, capsys, monkeypatch):
    monkeypatch.setattr(compare_view, "run_window", lambda *a, **k: pytest.fail("janela aberta com -verbose"))
    cli.main(["compare", files["orig"], files["digc"], files["jpg"], "-verbose"])
    out = capsys.readouterr().out
    assert "[ORIG]" in out and "orig.png" in out and "v.digc" in out and "v.jpg" in out
    assert "PSNR" in out and "SSIM" in out and "Linf" in out and "L1" in out
    assert "dR" in out and "dCg" in out and "pixels identicos" in out


def test_metricas_do_digc_batem_com_o_evaluator(files):
    e = cmp.build_entries([files["orig"], files["digc"]])
    assert [x.role for x in e] == ["ORIG", "var"]
    m = e[1].metrics
    ref = evaluate(files["img"], files["recon"], files["bytes"])
    assert m["linf"] == ref["linf"] <= 3
    assert m["psnr"] == pytest.approx(ref["psnr"])
    assert e[1].size == files["bytes"]
    assert e[1].bpp == pytest.approx(files["bytes"] * 8 / (64 * 48))
    assert e[1].ratio == pytest.approx(files["bytes"] / e[0].size)
    assert 0.9 < m["ssim"] <= 1.0
    assert e[0].metrics["psnr"] == float("inf") and e[0].metrics["ssim"] == pytest.approx(1.0)


def test_com_original_a_referencia_e_o_path(files, capsys):
    cli.main(["compare", files["digc"], files["jpg"], "--original", files["orig"], "--verbose"])
    out = capsys.readouterr().out
    e = cmp.build_entries([files["digc"], files["jpg"]], files["orig"])
    assert [x.name for x in e] == ["orig.png", "v.digc", "v.jpg"]
    assert e[0].role == "ORIG" and e[1].role == e[2].role == "var"
    assert "referencia: orig.png" in out and out.index("orig.png") < out.index("v.digc")


def test_sem_original_a_primeira_e_a_referencia(files):
    e = cmp.build_entries([files["digc"], files["orig"]])
    assert e[0].name == "v.digc" and e[0].role == "ORIG"
    assert e[1].metrics["linf"] == cmp.build_entries([files["orig"], files["digc"]])[1].metrics["linf"]


def test_dimensoes_diferentes_sao_recusadas(files, tmp_path):
    other = tmp_path / "small.png"
    Image.fromarray(_img(40, 64)).save(other)
    with pytest.raises(SystemExit, match="Dimensoes"):
        cli.main(["compare", files["orig"], str(other), "--verbose"])
    with pytest.raises(cmp.CompareError, match="small.png"):
        cmp.build_entries([str(other)], files["orig"])


def test_extensao_e_arquivo_invalidos(files, tmp_path):
    txt = tmp_path / "x.txt"
    txt.write_text("x")
    with pytest.raises(SystemExit, match="Extensao"):
        cli.main(["compare", files["orig"], str(txt), "--verbose"])
    with pytest.raises(SystemExit, match="nao encontrado"):
        cli.main(["compare", files["orig"], str(tmp_path / "nao.png"), "--verbose"])


def test_cinza_digc_contra_png_cinza(tmp_path):
    img = _img(33, 50, 1)
    src = tmp_path / "g.png"
    Image.fromarray(img).save(src)
    data, _ = encode(img, (0, 0, 0))
    (tmp_path / "g.digc").write_bytes(data)
    e = cmp.build_entries([str(tmp_path / "g.digc")], str(src))
    assert e[1].metrics["linf"] == 0 and e[1].metrics["psnr"] == float("inf")
    assert e[1].metrics["equal_pct"] == 100.0


def test_vies_positivo_quando_a_variante_e_mais_clara():
    ref = _img()
    img = np.clip(ref.astype(int) + 3, 0, 255).astype(np.uint8)
    img[:, :, 0] = ref[:, :, 0]  # R sem vies
    m = cmp.compute_metrics(ref, img)
    assert m["bias_rgb"][0] == 0 and m["bias_rgb"][1] > 2.5 and m["bias_rgb"][2] > 2.5
    assert m["bias_ycocg"][0] > 0 and m["linf"] >= 3


def test_ssim_decai_com_ruido_e_funciona_em_imagem_pequena():
    ref = _img(64, 64)
    noisy = np.clip(ref.astype(int) + np.random.default_rng(1).integers(-20, 21, ref.shape), 0, 255).astype(np.uint8)
    assert cmp.ssim(ref, ref) == pytest.approx(1.0)
    assert cmp.ssim(ref, noisy) < 0.9
    small = _img(4, 5)
    assert cmp.ssim(small, small) == pytest.approx(1.0)
    assert cmp.ssim(small, 255 - small) < 1.0


def test_sem_verbose_abre_a_janela_com_todas_as_imagens(files, monkeypatch):
    seen = {}
    monkeypatch.setattr(compare_view, "run_window", lambda entries, auto_close=0: seen.update(n=len(entries)))
    cli.main(["compare", files["orig"], files["digc"], files["jpg"]])
    assert seen["n"] == 3


# ---- estado/renderizacao da janela (sem display) ----
@pytest.fixture
def state(files):
    return compare_view.ViewState(cmp.build_entries([files["orig"], files["digc"], files["jpg"]]))


def test_render_tem_o_tamanho_da_janela_e_o_hud_aparece(state):
    state.fit(320, 240)
    with_hud = np.asarray(state.render(320, 240))
    state.toggle_hud()
    without = np.asarray(state.render(320, 240))
    assert with_hud.shape == without.shape == (240, 320, 3)
    assert not np.array_equal(with_hud[:60, :200], without[:60, :200])  # HUD no canto superior esquerdo
    assert any("PSNR" in s for s in state.hud_lines()) and state.hud_lines()[0].startswith("[0/2] ORIG")


def test_zoom_e_pan_sao_preservados_ao_trocar_de_imagem(state):
    state.fit(320, 240)
    state.zoom_at(2.0, 100, 80, 320, 240)
    state.pan(15, -7)
    before = (state.zoom, state.cx, state.cy)
    for act in (lambda: state.step(1), lambda: state.step(1), lambda: state.step(1), lambda: state.select(2),
                lambda: state.select(99)):
        act()
        assert (state.zoom, state.cx, state.cy) == before
    assert state.idx == 2  # select(99) ignorado; step volta ciclicamente


def test_zoom_mantem_fixo_o_ponto_sob_o_cursor(state):
    state.fit(320, 240)
    px, py, cw, ch = 100, 80, 320, 240
    ix = state.cx + (px - cw / 2) / state.zoom
    iy = state.cy + (py - ch / 2) / state.zoom
    state.zoom_at(3.0, px, py, cw, ch)
    assert state.cx + (px - cw / 2) / state.zoom == pytest.approx(ix)
    assert state.cy + (py - ch / 2) / state.zoom == pytest.approx(iy)


def test_pixel_a_pixel_em_zoom_alto_mostra_a_imagem_ativa(state, files):
    state.toggle_hud()
    state.zoom, state.cx, state.cy = 8.0, 4.0, 3.0  # janela 64x48 cobre os pixels 0..8 x 0..6
    frame = np.asarray(state.render(64, 48))
    assert np.array_equal(frame[0, 0], files["img"][0, 0])  # 1 pixel da imagem = bloco 8x8
    assert np.array_equal(frame[7, 7], files["img"][0, 0])
    state.select(1)
    frame = np.asarray(state.render(64, 48))
    assert np.array_equal(frame[0, 0], files["recon"][0, 0])


def test_mapa_de_erro_so_nas_variantes(state):
    state.toggle_hud()
    state.fit(64, 48)
    orig = np.asarray(state.render(64, 48))
    state.toggle_err()
    assert np.array_equal(np.asarray(state.render(64, 48)), orig)  # original continua igual
    state.select(1)
    err = np.asarray(state.render(64, 48))
    assert err.max() > 0 and err.mean() < 120
    assert any("mapa de erro" in s for s in state.hud_lines())


def test_janela_tk_abre_e_fecha(files):
    tk = pytest.importorskip("tkinter")
    try:
        tk.Tk().destroy()
    except tk.TclError:
        pytest.skip("sem display")
    compare_view.run_window(cmp.build_entries([files["orig"], files["digc"]]), auto_close=150)
