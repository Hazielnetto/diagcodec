"""Janela do `diagcodec compare`: alterna entre original e variantes com zoom/pan sincronizados e HUD de metricas.

ViewState concentra estado e renderizacao (PIL puro, testavel sem display); run_window liga isso ao Tk.
Teclas: 0..9 escolhem a imagem (0 = original/referencia), Espaco/setas alternam, M ou H = HUD, D = mapa de erro
(|variante - original| x8), F = ajustar a janela, 1:1 com a tecla 'Z', roda do mouse = zoom, arrastar = pan, Esc/Q = sair."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_RES = getattr(Image, "Resampling", Image)
_FONT_NAMES = ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf", "LiberationMono-Regular.ttf")
ERR_GAIN = 8
MIN_ZOOM, MAX_ZOOM = 0.02, 64.0
HELP = "0-9/Espaco/setas: imagem | M: HUD | D: erro x8 | F: ajustar | Z: 1:1 | roda: zoom | arrastar: pan"


def _font(size=14):
    for name in _FONT_NAMES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class ViewState:
    def __init__(self, entries):
        if not entries:
            raise ValueError("Sem imagens para exibir")
        self.entries = entries
        self.idx = 0
        self.hud = True
        self.err = False
        h, w = entries[0].img.shape[:2]
        self.w, self.h = w, h
        self.zoom = 1.0
        self.cx, self.cy = w / 2, h / 2
        self._pil = {}
        self._font = None

    # ---- navegacao (zoom e posicao nunca mudam ao trocar de imagem) ----
    def select(self, i):
        if 0 <= i < len(self.entries):
            self.idx = i

    def step(self, d):
        self.idx = (self.idx + d) % len(self.entries)

    def fit(self, cw, ch):
        self.zoom = max(MIN_ZOOM, min(MAX_ZOOM, cw / self.w, ch / self.h))
        self.cx, self.cy = self.w / 2, self.h / 2

    def actual_size(self):
        self.zoom = 1.0

    def zoom_at(self, factor, px, py, cw, ch):
        """Zoom mantendo fixo o ponto da imagem sob o cursor (px, py em pixels da janela)."""
        ix = self.cx + (px - cw / 2) / self.zoom
        iy = self.cy + (py - ch / 2) / self.zoom
        self.zoom = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom * factor))
        self.cx = ix - (px - cw / 2) / self.zoom
        self.cy = iy - (py - ch / 2) / self.zoom

    def pan(self, dx, dy):
        self.cx -= dx / self.zoom
        self.cy -= dy / self.zoom

    def toggle_hud(self):
        self.hud = not self.hud

    def toggle_err(self):
        self.err = not self.err

    # ---- imagens ----
    def _image(self):
        key = (self.idx, self.err and self.idx > 0)
        if key not in self._pil:
            a = self.entries[self.idx].img
            if key[1]:
                ref = self.entries[0].img.astype(np.int16)
                a = np.clip(np.abs(a.astype(np.int16) - ref) * ERR_GAIN, 0, 255).astype(np.uint8)
            self._pil[key] = Image.fromarray(a)
        return self._pil[key]

    def hud_lines(self):
        e, n = self.entries[self.idx], len(self.entries)
        m = e.metrics
        psnr = "inf" if m["psnr"] == float("inf") else f"{m['psnr']:.2f}"
        lines = [f"[{self.idx}/{n - 1}] {'ORIG' if self.idx == 0 else 'variante'}: {e.name}",
                 f"{e.size} B | {e.bpp:.3f} bpp | {e.ratio:.3f}x da original",
                 f"PSNR {psnr} dB | SSIM {m['ssim']:.4f}",
                 f"Linf {m['linf']} | L1 {m['l1']:.3f}",
                 "vies R/G/B: " + " ".join(f"{v:+.2f}" for v in m["bias_rgb"]),
                 "vies Y/Co/Cg: " + " ".join(f"{v:+.2f}" for v in m["bias_ycocg"])]
        if self.err and self.idx > 0:
            lines.append(f"mapa de erro x{ERR_GAIN} ativo")
        return lines

    # ---- renderizacao ----
    def render(self, cw, ch) -> Image.Image:
        pil = self._image()
        z = self.zoom
        left, top = self.cx - cw / (2 * z), self.cy - ch / (2 * z)
        right, bottom = left + cw / z, top + ch / z
        cl, ct, cr, cb = max(left, 0.0), max(top, 0.0), min(right, float(self.w)), min(bottom, float(self.h))
        frame = Image.new("RGB", (cw, ch), (28, 28, 28))
        if cr > cl and cb > ct:
            x0, y0 = int(round((cl - left) * z)), int(round((ct - top) * z))
            x1, y1 = int(round((cr - left) * z)), int(round((cb - top) * z))
            part = pil.resize((max(1, x1 - x0), max(1, y1 - y0)), _RES.NEAREST if z >= 1 else _RES.BOX,
                              box=(cl, ct, cr, cb))
            frame.paste(part, (x0, y0))
        return self._overlay(frame)

    def _overlay(self, frame):
        if self._font is None:
            self._font = _font()
        over = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        foot = f"zoom {self.zoom * 100:.0f}% | {HELP}"
        fb = d.textbbox((0, 0), foot, font=self._font)
        d.rectangle((0, frame.height - (fb[3] + 10), fb[2] + 12, frame.height), fill=(0, 0, 0, 150))
        d.text((6, frame.height - (fb[3] + 5)), foot, font=self._font, fill=(255, 255, 255, 255))
        if self.hud:
            text = "\n".join(self.hud_lines())
            bb = d.multiline_textbbox((0, 0), text, font=self._font, spacing=3)
            d.rectangle((6, 6, bb[2] + 18, bb[3] + 18), fill=(0, 0, 0, 160))
            d.multiline_text((12, 12), text, font=self._font, fill=(255, 255, 255, 255), spacing=3)
        return Image.alpha_composite(frame.convert("RGBA"), over).convert("RGB")


def run_window(entries, auto_close=0):
    import os
    import tkinter as tk

    from PIL import ImageTk

    st = ViewState(entries)
    root = tk.Tk()
    k0 = min(1.0, root.winfo_screenwidth() * 0.9 / st.w, root.winfo_screenheight() * 0.85 / st.h)
    root.geometry(f"{max(480, int(st.w * k0))}x{max(320, int(st.h * k0))}")
    canvas = tk.Canvas(root, bd=0, highlightthickness=0, bg="#1c1c1c")
    canvas.pack(fill="both", expand=True)
    state = {"photo": None, "fitted": False, "drag": None}

    def size():
        return max(1, canvas.winfo_width()), max(1, canvas.winfo_height())

    def redraw(_event=None):
        cw, ch = size()
        if not state["fitted"]:
            st.fit(cw, ch)
            state["fitted"] = True
        state["photo"] = ImageTk.PhotoImage(st.render(cw, ch))
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=state["photo"])
        e = st.entries[st.idx]
        root.title(f"diagcodec compare - [{st.idx}/{len(st.entries) - 1}] {os.path.basename(e.path)}")

    def act(fn, *a):
        fn(*a)
        redraw()

    def on_wheel(ev):
        up = (ev.delta > 0) if hasattr(ev, "delta") and ev.delta else (ev.num == 4)
        cw, ch = size()
        act(st.zoom_at, 1.25 if up else 0.8, ev.x, ev.y, cw, ch)

    def on_press(ev):
        state["drag"] = (ev.x, ev.y)

    def on_drag(ev):
        if state["drag"]:
            x, y = state["drag"]
            state["drag"] = (ev.x, ev.y)
            act(st.pan, ev.x - x, ev.y - y)

    def on_key(ev):
        k = ev.keysym.lower()
        if ev.char and ev.char.isdigit():
            act(st.select, int(ev.char))
        elif k in ("space", "right"):
            act(st.step, 1)
        elif k == "left":
            act(st.step, -1)
        elif k in ("m", "h"):
            act(st.toggle_hud)
        elif k == "d":
            act(st.toggle_err)
        elif k == "f":
            act(lambda: st.fit(*size()))
        elif k == "z":
            act(st.actual_size)
        elif k in ("escape", "q"):
            root.destroy()

    canvas.bind("<Configure>", redraw)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-4>", on_wheel)
    canvas.bind("<Button-5>", on_wheel)
    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    root.bind("<Key>", on_key)
    if auto_close:
        root.after(auto_close, root.destroy)
    root.mainloop()
