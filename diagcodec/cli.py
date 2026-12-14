import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

from .core.codec import backend_info, backend_of, decode, encode
from .core.topology import TOPOLOGIES
from .metrics.evaluator import evaluate

DEFAULT_EXT = ".digc"
OUTPUT_DIR = "output"  # saida sem diretorio vai para ./output (ignorada pelo git)

# nivel -> (tolerancia T, usa YCoCg-R, opcoes do encoder). Medidos em fotos: cada degrau reduz o arquivo ~9-14%.
# ultra: com T alto na croma as formulas constantes achatavam o plano Cg (faixa ~40 niveis < janela de 2T+1),
# o que deixava a rocha vermelha oliva e criava listras. A correcao limita o vies das formulas e usa T na croma.
# ultra-legacy mantem o comportamento anterior para comparacao (politica do repositorio: nada e removido).
_ULTRA_FIX = {"curve_bias": 1, "chroma_tol_1x": True}
LEVELS = {
    "lossless": (0, False, {}),
    "light-1": (1, False, {}), "light-2": (2, False, {}), "light-3": (3, False, {}),
    "mid-1": (4, False, {}), "mid-2": (5, False, {}), "mid-3": (6, False, {}),
    "high-1": (8, False, {}), "high-2": (10, False, {}), "high-3": (12, False, {}),
    "ultra": (16, True, _ULTRA_FIX),  # YCoCg-R: sem garantia de L_inf em RGB
    "ultra-legacy": (16, True, {}),  # ultra anterior a correcao (desvio de cor e listras)
}
ALIASES = {"light": "light-1", "mid": "mid-1", "high": "high-1"}
DEFAULT_LEVEL = "light-1"


def resolve_level(name: str) -> str:
    return ALIASES.get(name, name)


def is_level(name: str) -> bool:
    return resolve_level(name) in LEVELS


def log(msg: str) -> None:
    print(f"[diagcodec] {msg}", file=sys.stderr, flush=True)


class Progress:
    """Barra de andamento por canal no stderr: atualiza a cada ~1% dos raios."""

    def __init__(self):
        self.key = None
        self.last = -10
        self.t0 = time.time()

    def __call__(self, stage, name, done, total, elapsed=None):
        """elapsed: tempo real do canal, quando o backend so avisa no fim (nativo, canais em paralelo)."""
        if self.key != (stage, name):
            self.key, self.t0, self.last = (stage, name), time.time(), -10
        pct = 100 * done // max(total, 1)
        tty = sys.stderr.isatty()
        if not tty and done < total and pct // 10 == self.last // 10:
            return  # sem terminal (pipe/arquivo): uma linha a cada 10%
        self.last = pct
        bar = "#" * (pct // 5) + "." * (20 - pct // 5)
        end = "\n" if done >= total or not tty else ""
        cr = "\r" if tty else ""
        print(f"{cr}[diagcodec] {stage} canal {name:<2} [{bar}] {pct:3d}% ({done}/{total})",
              end=end, file=sys.stderr, flush=True)
        if done >= total:
            took = time.time() - self.t0 if elapsed is None else elapsed
            log(f"canal {name} concluido em {took:.1f}s")


def load_image(path: str) -> np.ndarray:
    im = Image.open(path)
    if im.mode not in ("L", "RGB"):
        raise SystemExit(f"Modo '{im.mode}' nao suportado: use imagens 8-bit L ou RGB.")
    return np.asarray(im, dtype=np.uint8)


def parse_encode_paths(paths):
    """[nivel] entrada saida -> (nivel, entrada, saida). Sem nivel vale o padrao (light-1)."""
    if len(paths) == 3:
        if not is_level(paths[0]):
            raise SystemExit(f"Nivel desconhecido '{paths[0]}'. Validos: "
                             f"{', '.join(list(LEVELS) + list(ALIASES))}")
        return resolve_level(paths[0]), paths[1], paths[2]
    if len(paths) == 2:
        return DEFAULT_LEVEL, paths[0], paths[1]
    raise SystemExit("Uso: diagcodec encode [nivel] entrada saida [opcoes]")


def cmd_encode(args):
    t_start = time.time()
    level, src, dst = parse_encode_paths(args.paths)
    tol, level_ycocg, level_opts = LEVELS[level]
    curve_tol = args.exp_curve_tol if args.exp_curve_tol is not None else level_opts.get("curve_tol")
    curve_bias = args.exp_curve_bias if args.exp_curve_bias is not None else level_opts.get("curve_bias")
    chroma_1x = args.exp_chroma_tol_1x or level_opts.get("chroma_tol_1x", False)
    if args.tolerance is not None:
        tol = args.tolerance
    ycocg = args.ycocg or level_ycocg
    if not os.path.splitext(dst)[1]:
        dst += DEFAULT_EXT
    if not os.path.dirname(dst):
        dst = os.path.join(OUTPUT_DIR, dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    img = load_image(src)
    h, w = img.shape[:2]
    mode = "L" if img.ndim == 2 else "RGB"
    log(f"lendo {src}: {w}x{h} {mode} ({img.size} bytes)")
    if ycocg and img.ndim == 2:
        log("aviso: YCoCg-R nao se aplica a imagens em cinza; ignorado")
    log(f"nivel {level} -> T={tol} | grau={args.degree} | ycocg={'sim' if ycocg and img.ndim == 3 and tol > 0 else 'nao'}"
        f" | inter-canal={'nao' if args.no_interch else 'sim'}")
    if ycocg and img.ndim == 3 and tol > 0:
        log("aviso: com YCoCg-R o erro maximo por pixel em RGB pode passar de T")

    t0 = time.time()
    if args.inter and args.topology != "lscan":
        raise SystemExit("--inter so e suportado com --topology lscan")
    if args.exp_quadtree and (args.inter or args.topology != "lscan"):
        raise SystemExit("--exp-quadtree so e suportado com --topology lscan e sem --inter")
    log(f"backend: {backend_info(w, h, args.inter, TOPOLOGIES.index(args.topology), args.exp_quadtree)}")
    exps = [f"{k}={v}" for k, v in (("curve-tol", curve_tol), ("curve-bias", curve_bias)) if v is not None]
    exps += ["chroma-tol-1x"] if chroma_1x and ycocg else []
    exps += ["quadtree"] if args.exp_quadtree else []
    if exps:
        log(f"opcoes do encoder: {', '.join(exps)}")
    data, st = encode(img, (tol,) * 3, args.degree, args.inter, ycocg, not args.no_interch,
                      progress=Progress(), topology=args.topology, curve_tol=curve_tol,
                      curve_bias=curve_bias, chroma_tol_1x=chroma_1x, exp_quadtree=args.exp_quadtree)
    log(f"codificado em {time.time() - t0:.1f}s | stream A {st['bytes_a']} B | stream B {st['bytes_b']} B")
    with open(dst, "wb") as f:
        f.write(data)
    log(f"gravado {dst}: {len(data)} bytes ({img.size / len(data):.2f}x) em {time.time() - t_start:.1f}s")

    if args.stats:
        m = evaluate(img, st["recon"][:, :, 0] if img.ndim == 2 else st["recon"], len(data))
        s = min(w, h)
        print(f"Resolucao: {w}x{h} (Nucleo: {s}x{s} | Residual: {abs(w - h)}x{s})")
        print(f"Nivel: {level} | Tolerancia (L_inf): {tol} | Grau Max: {args.degree}")
        print(f"Segmentos de formula: {st['segments']} | Pixels por residuo 2D: {st['residual_px']} "
              f"({100 * st['residual_px'] // max(img.size, 1)}%) | Stream A: {st['bytes_a']} B | Stream B: {st['bytes_b']} B")
        print(f"Tamanho Original: {img.size} bytes -> Comprimido: {len(data)} bytes "
              f"({m['ratio']:.2f}x | {m['bpp']:.2f} bpp)")
        print(f"Raios em modo delta: {st['delta_rays']}/{st['rays']}")
        if args.exp_quadtree:
            print(f"Quadtree: {st['surface_px']} px em SURFACE ({100 * st['surface_px'] // max(img.size, 1)}%) | "
                  f"payload da quadtree: {st['quadtree_bytes']} B")
        print(f"Qualidade: PSNR {m['psnr']:.2f} dB | Erro Maximo Real: {m['linf']}")


def cmd_decode(args):
    t_start = time.time()
    with open(args.input, "rb") as f:
        data = f.read()
    log(f"lendo {args.input}: {len(data)} bytes")
    log(f"backend: {backend_of(data)}")
    img = decode(data, progress=Progress())
    h, w = img.shape[:2]
    log(f"decodificado em {time.time() - t_start:.1f}s: {w}x{h} {'L' if img.ndim == 2 else 'RGB'}")
    Image.fromarray(img).save(args.output)
    log(f"gravado {args.output} em {time.time() - t_start:.1f}s")
    if args.stats:
        print(f"Resolucao: {w}x{h}")
        print(f"Comprimido: {len(data)} bytes -> Reconstruido: {img.size} bytes "
              f"({img.size / len(data):.2f}x | {len(data) * 8 / (w * h):.2f} bpp)")
        print(f"Tempo total: {time.time() - t_start:.1f}s")


def cmd_view(args):
    """Abre o .digc direto em uma janela: decodifica em memoria, sem gravar outro formato."""
    import os
    with open(args.input, "rb") as f:
        data = f.read()
    t_start = time.time()
    log(f"backend: {backend_of(data)}")
    img = decode(data, progress=Progress())
    h, w = img.shape[:2]
    log(f"decodificado em {time.time() - t_start:.1f}s: {w}x{h} {'L' if img.ndim == 2 else 'RGB'}")
    pil = Image.fromarray(img)
    try:
        import tkinter as tk

        from PIL import ImageTk
    except ImportError:  # sem Tk: usa o visualizador padrao do sistema (grava um temporario)
        pil.show()
        return
    root = tk.Tk()
    root.title(f"{os.path.basename(args.input)} - {w}x{h}")
    k0 = min(1.0, root.winfo_screenwidth() * 0.9 / w, root.winfo_screenheight() * 0.85 / h)
    root.geometry(f"{max(1, int(w * k0))}x{max(1, int(h * k0))}")
    label = tk.Label(root, bd=0, highlightthickness=0)
    label.pack(fill="both", expand=True)
    state = {"size": None, "photo": None}
    box = getattr(Image, "Resampling", Image).BOX

    def render(_event=None):
        k = min(max(1, label.winfo_width()) / w, max(1, label.winfo_height()) / h)
        size = (max(1, int(w * k)), max(1, int(h * k)))
        if size == state["size"]:
            return
        state["size"] = size
        state["photo"] = ImageTk.PhotoImage(pil if size == (w, h) else pil.resize(size, box))
        label.configure(image=state["photo"])

    label.bind("<Configure>", render)
    for key in ("<Escape>", "q"):
        root.bind(key, lambda _e: root.destroy())
    if args.auto_close:
        root.after(args.auto_close, root.destroy)
    root.mainloop()


def cmd_compare(args):
    """Tabela de metricas no terminal; sem --verbose abre tambem a janela com HUD e navegacao sincronizada."""
    from .metrics.compare import CompareError, build_entries, format_table, format_verbose
    try:
        entries = build_entries(args.images, args.original)
    except CompareError as exc:
        raise SystemExit(f"Erro: {exc}")
    print(format_table(entries))
    if args.verbose:
        print()
        print(format_verbose(entries))
        return
    try:
        from .compare_view import run_window
        run_window(entries, auto_close=args.auto_close)
    except ImportError:
        log("aviso: sem Tk/Pillow ImageTk; use --verbose para so ver as metricas no terminal")


def main(argv=None):
    p = argparse.ArgumentParser(prog="diagcodec")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser(
        "encode", help="comprime uma imagem", usage="diagcodec encode [nivel] entrada saida [opcoes]",
        description="Niveis: lossless, light[-1..3] (padrao: light-1), mid[-1..3], high[-1..3], ultra "
                    "(ultra usa YCoCg-R e nao garante o erro maximo em RGB), ultra-legacy (ultra anterior a "
                    "correcao de cor e listras, mantido para comparacao).")
    e.add_argument("paths", nargs="+", metavar="caminhos",
                   help="nivel opcional logo apos 'encode'; saida sem extensao recebe .digc")
    e.add_argument("--tolerance", type=int, default=None,
                   help="erro maximo por pixel T (0 = lossless); sobrescreve o nivel")
    e.add_argument("--degree", type=int, choices=(0, 1, 2), default=2, help="grau maximo das curvas")
    e.add_argument("--inter", action="store_true", help="habilita modo delta inter-esquadro")
    e.add_argument("--ycocg", action="store_true", help="RGB lossy via YCoCg-R (sem garantia de L_inf)")
    e.add_argument("--no-interch", action="store_true", help="desliga predicao inter-canal G->R,B")
    e.add_argument("--topology", choices=TOPOLOGIES, default="lscan",
                   help="percurso da imagem (padrao: lscan, estavel). fib, lscan_ext e bresenham_ext sao "
                        "(experimental): gravam DIGC (id nos bits 2..4 do byte de canais) e nao usam --inter")
    e.add_argument("--stats", action="store_true", help="resumo final (tamanhos, PSNR, erro maximo)")
    e.add_argument("--exp-curve-tol", type=int, default=None, metavar="N",
                   help="(experimental) erro maximo das formulas, limitado a T de cada canal (padrao: T); "
                        "valores menores reduzem listras e deriva com T alto")
    e.add_argument("--exp-curve-bias", type=int, default=None, metavar="N",
                   help="(experimental) rejeita formulas com erro medio acima de N no segmento (padrao: sem limite)")
    e.add_argument("--exp-chroma-tol-1x", action="store_true",
                   help="(experimental) com YCoCg-R, Co e Cg usam T em vez de 2*T")
    e.add_argument("--exp-quadtree", action=argparse.BooleanOptionalAction, default=False,
                   help="(experimental) quadtree de superficies polinomiais 2D (blocos 128..16) por canal; o lscan so "
                        "codifica os pixels RESIDUAL. Flag no header DIGC; so com --topology lscan e sem --inter; "
                        "roda no backend Numba/Python")
    e.set_defaults(fn=cmd_encode)
    d = sub.add_parser("decode", help="reconstrói a imagem")
    d.add_argument("input")
    d.add_argument("output")
    d.add_argument("--stats", action="store_true", help="resumo final da decodificacao")
    d.set_defaults(fn=cmd_decode)
    v = sub.add_parser("view", help="abre um .digc direto em uma janela (sem gravar outro formato)")
    v.add_argument("input")
    v.add_argument("--auto-close", type=int, default=0, help=argparse.SUPPRESS)
    v.set_defaults(fn=cmd_view)
    c = sub.add_parser(
        "compare", help="compara imagens (.digc ou raster) com a original: tabela de metricas e janela com HUD",
        usage="diagcodec compare img1 [img2 ... imgn] [--original PATH] [-verbose]",
        description="Sem --original, img1 e a referencia [ORIG] e as demais sao avaliadas contra ela. Com "
                    "--original PATH, a referencia e PATH e img1..imgn sao as variantes. Aceita .digc "
                    "(decodificado em memoria), .png, .jpg, .jpeg, .bmp e .webp, todos com as mesmas dimensoes. "
                    "Janela: 0-9/Espaco/setas trocam de imagem (0 = referencia) mantendo zoom e posicao; "
                    "M ou H alterna o HUD; D alterna o mapa de erro x8; F ajusta; Z = 1:1.")
    c.add_argument("images", nargs="+", metavar="img", help="imagens a avaliar (.digc ou raster)")
    c.add_argument("--original", default=None, metavar="PATH", help="referencia (padrao: a primeira imagem)")
    c.add_argument("-verbose", "--verbose", action="store_true",
                   help="so terminal: metricas detalhadas por canal, sem abrir a janela")
    c.add_argument("--auto-close", type=int, default=0, help=argparse.SUPPRESS)
    c.set_defaults(fn=cmd_compare)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
