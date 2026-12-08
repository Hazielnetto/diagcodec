# diagcodec

Codec de imagem 8 bits (grayscale `L` ou `RGB`) no dom├¡nio espacial, com dois modos:

- **Lossless** (`T = 0`): reconstru├º├úo bit-exata.
- **Near-lossless** (`T > 0`): erro m├íximo por pixel e por canal estritamente `LÔê× Ôëñ T`.

Formato de sa├¡da: `.dgc` (magic `DGC1`).

## Instala├º├úo

```bash
pip install -e .          # numpy, Pillow, numba
pip install -e ".[dev]"   # + pytest
diagcodec --help
```

Sem `numba` o n├║cleo roda em Python puro, com resultado id├¬ntico e cerca de 100x mais lento.
`DGC_NO_JIT=1` for├ºa esse caminho. Ao editar `core/*.py`, apague `*.nbi`/`*.nbc` em
`diagcodec/core/__pycache__`: o cache do Numba n├úo detecta mudan├ºas em fun├º├Áes chamadas de outro m├│dulo.

## Arquitetura

1. **Varredura em esquadro** (`core/topology.py`). No n├║cleo quadrado `min(W,H) ├ù min(W,H)`, cada
   esquadro `k` tem uma ├óncora `[k,k]` (1 byte), o raio horizontal `[k, k+1..S-1]` e o raio vertical
   `[k+1..S-1, k]`. A faixa residual `|W-H| ├ù min(W,H)` ├® percorrida em serpentina ├║nica, ancorada
   no pixel adjacente do quadrado. `build_tables` gera uma vez por resolu├º├úo os ├¡ndices planos
   (`r*W+c`) usados pelo n├║cleo compilado.
2. **Preditor 2D de 4 vizinhos** (`core/predictor.py`). Para cada pixel do raio, `P` ├® o pixel
   anterior no raio, `A` o vizinho do esquadro anterior, `AP` o anterior de `A` e `AN` o seguinte de `A`
   (NE no raio horizontal, SW no vertical). Como o esquadro `k-1` j├í est├í todo reconstru├¡do,
   `AN` est├í dispon├¡vel:
   `pred = (3┬ÀMED(P,A,AP) + ((P+AN) >> 1)) >> 2`.
3. **Sele├º├úo MDL** (`core/synthesizer.py`). Em cada posi├º├úo, o encoder compara o custo estimado em bytes
   de codificar o trecho por res├¡duo com o custo real de um pacote de curva (constante, linear ou
   quadr├ítica, at├® `MAX_CURVE_LEN = 128` pixels, coeficientes inteiros Q8/Q16). A curva s├│ ├® usada se
   economizar bytes.
   - **Stream A:** ├óncoras e pacotes (header de 1 ou 2 bytes: tipo, comprimento, coeficientes), comprimidos
     com LZMA2 raw. Pixels fora de curvas viram pacotes `LIT` que levam s├│ o comprimento.
   - **Stream B:** res├¡duos dos pixels fora de curvas. Com `T = 0`, o res├¡duo ├® modular (exato). Com
     `T > 0`, `eq = (e + T) // (2T+1)` e `rec = clip(pred + eq┬À(2T+1))`, o que garante `|erro| Ôëñ T`.
     Os res├¡duos s├úo mapeados por zigzag.
4. **Predi├º├úo inter-canal** (RGB, padr├úo). O canal G ├® codificado primeiro. Para R e B, a predi├º├úo vira
   `clip(P2D + e_G)`, onde `e_G = ─£ ÔêÆ P2D(─£)` ├® o erro de predi├º├úo total de G naquela posi├º├úo (vindo de
   curva ou de res├¡duo).
5. **Coder aritm├®tico adaptativo** (`core/entropy.py`) para o stream B: 8 contextos pelo gradiente local
   `|PÔêÆAP| + |AÔêÆAP| + |AÔêÆAN|` e alfabeto de 32 s├¡mbolos (0..30 = valor zigzag, 31 = escape + byte). Por
   canal, o encoder guarda o menor entre o coder aritm├®tico e LZMA2 (byte de modo). Em streams B grandes,
   o LZMA s├│ ├® tentado se uma amostra indicar que pode vencer.
6. **N├║cleo Numba** (`core/jit.py`). As fun├º├Áes de ajuste, predi├º├úo, segmenta├º├úo, decodifica├º├úo e do
   range coder rodam compiladas com `@njit`, em aritm├®tica `int64`.

Layout do arquivo: header de 12 bytes (`DGC1`, `W` u16, `H` u16, canais+flags u8, `T` por canal u8├ù3),
seguido, por canal (ordem G, R, B no modo inter-canal), de `len(A) u32, len(B) u32, modo_B u8, A, B`.

### Op├º├Áes que mudam o formato ou a garantia

| Op├º├úo | Efeito |
| --- | --- |
| `--ycocg` | RGB com `T > 0` via YCoCg-R de 8 bits; croma com `2T`. **Sem garantia `LÔê× Ôëñ T` em RGB.** Desliga o inter-canal. |
| `--no-interch` | Desliga a predi├º├úo G ÔåÆ R,B. |
| `--inter` | Modo delta inter-esquadro por raio (1 bit por raio). Ganho de cerca de 1% em fotos; desligado por padr├úo. |

## CLI

```bash
# Lossless estrito (T = 0)
diagcodec encode entrada.png saida.dgc --tolerance 0

# Near-lossless, erro m├íximo 4 por pixel, curvas at├® grau 2, com relat├│rio
diagcodec encode entrada.png saida.dgc --tolerance 4 --degree 2 --stats

# RGB via YCoCg-R (sem garantia LÔê× em RGB), sem predi├º├úo inter-canal
diagcodec encode entrada.png saida.dgc --tolerance 4 --ycocg
diagcodec encode entrada.png saida.dgc --tolerance 0 --no-interch

# Decodifica├º├úo
diagcodec decode saida.dgc reconstruida.png
```

Entradas aceitas: 8 bits por canal, modos `L` e `RGB`. Outros modos (`RGBA`, `P`, `CMYK`, 16 bits) s├úo
rejeitados com mensagem de erro. Dimens├Áes at├® 65535 ├ù 65535. Tamb├®m funciona como
`python -m diagcodec.cli ...`.

## Benchmarks

Tamanhos em bytes. PNG da Lena e do 960├ù720: `optimize=True`. PNG das imagens grandes: `compress_level=6`.
`T=4` usa o padr├úo (RGB direto, inter-canal ligado); todos os resultados com `T=0` foram verificados bit a
bit, e com `T=4` o erro m├íximo medido foi 4.

| Imagem | Resolu├º├úo | PNG | `.dgc` T=0 | T=0 / PNG | `.dgc` T=4 | PSNR (T=4) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lena (cinza) | 512├ù512 | 150.733 | 143.744 | 0,95 | 53.254 | 40,3 dB |
| Foto reduzida | 960├ù720 | 1.189.275 | 1.055.103 | 0,89 | 419.222 | 40,7 dB |
| Foto (1) | 4608├ù2963 (13,7 MP) | 12.644.229 | 9.128.196 | 0,72 | 5.677.157 | 40,6 dB |
| Foto (2) | 4368├ù2457 (10,7 MP) | 7.832.975 | 6.247.498 | 0,80 | 2.870.741 | 41,6 dB |
| Foto (3) | 6000├ù4000 (24 MP) | 25.625.545 | 19.391.422 | 0,76 | 9.505.447 | 41,0 dB |
| Foto (4) | 6000├ù4000 (24 MP) | 24.960.275 | 17.190.983 | 0,69 | 11.952.373 | 40,0 dB |
| Foto (5) | 7680├ù4320 (33,2 MP) | 31.378.059 | 24.949.827 | 0,80 | 10.114.660 | 41,2 dB |
| Foto (6) | 7680├ù4320 (33,2 MP) | 18.333.123 | 15.510.769 | 0,85 | 8.112.821 | 41,7 dB |
| Foto (7) | 8192├ù5464 (44,7 MP) | 45.365.182 | 33.288.835 | 0,73 | 14.766.029 | 41,3 dB |

Tempos de encode em uma m├íquina Windows com Python 3.14 e Numba 0.68 (depois da compila├º├úo em cache):

| Imagem | T=0 | T=4 |
| --- | ---: | ---: |
| Lena | 1,1 s | 1,0 s |
| 960├ù720 | 1,8 s | 1,6 s |
| Foto (5), 33,2 MP | 31 s | 22 s |
| Foto (7), 44,7 MP | 84 s | 26 s |

O decode leva 1 s (960├ù720) a 16 s (33 MP). Para compara├º├úo, a vers├úo em Python puro levava ~200 s no 960├ù720.

Para fotos com `T=4`, o JPEG com perda de qualidade compar├ível ├® 3x a 6x menor, mas n├úo garante o erro m├íximo por
pixel. Este codec ├® near-lossless, n├úo um codec de transformada.

## Testes

```bash
pytest
```

A su├¡te cobre roundtrip lossless (formas quadradas, retangulares e de 1 pixel de largura ou altura),
toler├óncia `LÔê×`, curvas quadr├íticas, o coder aritm├®tico, as op├º├Áes `--inter` e `--ycocg`, o teto de
`MAX_CURVE_LEN` e a igualdade byte a byte entre os caminhos Numba e Python puro.
