# diagcodec

Codec de imagem 8 bits (grayscale `L` ou `RGB`) no domínio espacial, com dois modos:

- **Lossless** (`T = 0`): reconstrução bit-exata.
- **Near-lossless** (`T > 0`): erro máximo por pixel e por canal estritamente `L∞ ≤ T`.

Formato de saída: `.digc` (magic `DIGC`, sem numero de versao).

## Instalação

```bash
pip install -e .          # numpy, Pillow, numba
pip install -e ".[dev]"   # + pytest
diagcodec --help
```

Sem `numba` o núcleo roda em Python puro, com resultado idêntico e cerca de 100x mais lento.
`DGC_NO_JIT=1` força esse caminho. Ao editar `core/*.py`, apague `*.nbi`/`*.nbc` em
`diagcodec/core/__pycache__`: o cache do Numba não detecta mudanças em funções chamadas de outro módulo.

### Backend nativo (opcional)

Um núcleo em C11 com AVX2 acelera o encode e o decode de 5x a 9x (sem `--inter`). Para compilar:

```bash
pip install -e ".[build]"          # instala o ziglang (clang) se não houver cl/gcc/clang
python -m diagcodec.native.build   # gera diagcodec/native/lib/diagcodec_native.{dll,so}
```

O `build` usa, nesta ordem: `DC_CC`, `cl`, `gcc`, `clang`, `python -m ziglang cc`. Sem a biblioteca
compilada (ou com ABI diferente) o codec cai sozinho no Numba/Python, com saída byte a byte idêntica.

| Variável | Efeito |
| --- | --- |
| `DGC_NO_NATIVE=1` | não carrega a biblioteca nativa (Numba/Python) |
| `DGC_NO_AVX2=1` | usa os kernels C escalares em vez dos AVX2 |
| `DGC_NATIVE_VT=0` | raios verticais no percurso direto, sem transposição (variante anterior à v3, mesma saída) |

`--inter` e imagens com 2³¹ pixels ou mais sempre usam o caminho Python.

## Arquitetura

1. **Varredura em esquadro** (`core/topology.py`). No núcleo quadrado `min(W,H) × min(W,H)`, cada
   esquadro `k` tem uma âncora `[k,k]` (1 byte), o raio horizontal `[k, k+1..S-1]` e o raio vertical
   `[k+1..S-1, k]`. A faixa residual `|W-H| × min(W,H)` é percorrida em serpentina única, ancorada
   no pixel adjacente do quadrado. `build_tables` gera uma vez por resolução os índices planos
   (`r*W+c`) usados pelo núcleo compilado.
2. **Preditor 2D de 4 vizinhos** (`core/predictor.py`). Para cada pixel do raio, `P` é o pixel
   anterior no raio, `A` o vizinho do esquadro anterior, `AP` o anterior de `A` e `AN` o seguinte de `A`
   (NE no raio horizontal, SW no vertical). Como o esquadro `k-1` já está todo reconstruído,
   `AN` está disponível:
   `pred = (3·MED(P,A,AP) + ((P+AN) >> 1)) >> 2`.
3. **Seleção MDL** (`core/synthesizer.py`). Em cada posição, o encoder compara o custo estimado em bytes
   de codificar o trecho por resíduo com o custo real de um pacote de curva (constante, linear ou
   quadrática, até `MAX_CURVE_LEN = 128` pixels, coeficientes inteiros Q8/Q16). A curva só é usada se
   economizar bytes.
   - **Stream A:** âncoras e pacotes (header de 1 ou 2 bytes: tipo, comprimento, coeficientes), comprimidos
     com LZMA2 raw. Pixels fora de curvas viram pacotes `LIT` que levam só o comprimento.
   - **Stream B:** resíduos dos pixels fora de curvas. Com `T = 0`, o resíduo é modular (exato). Com
     `T > 0`, `eq = (e + T) // (2T+1)` e `rec = clip(pred + eq·(2T+1))`, o que garante `|erro| ≤ T`.
     Os resíduos são mapeados por zigzag.
4. **Predição inter-canal** (RGB, padrão). O canal G é codificado primeiro. Para R e B, a predição vira
   `clip(P2D + e_G)`, onde `e_G = Ĝ − P2D(Ĝ)` é o erro de predição total de G naquela posição (vindo de
   curva ou de resíduo).
5. **Coder aritmético adaptativo** (`core/entropy.py`) para o stream B: 8 contextos pelo gradiente local
   `|P−AP| + |A−AP| + |A−AN|` e alfabeto de 32 símbolos (0..30 = valor zigzag, 31 = escape + byte). Por
   canal, o encoder guarda o menor entre o coder aritmético e LZMA2 (byte de modo). Em streams B grandes,
   o LZMA só é tentado se uma amostra indicar que pode vencer.
6. **Núcleo Numba** (`core/jit.py`). As funções de ajuste, predição, segmentação, decodificação e do
   range coder rodam compiladas com `@njit`, em aritmética `int64`.

Layout do arquivo: header de 12 bytes (`DIGC`, `W` u16, `H` u16, canais+flags u8, `T` por canal u8×3),
seguido, por canal (ordem G, R, B no modo inter-canal), de `len(A) u32, len(B) u32, modo_B u8, A, B`.

### Opções que mudam o formato ou a garantia

| Opção | Efeito |
| --- | --- |
| `--ycocg` | RGB com `T > 0` via YCoCg-R de 8 bits; croma com `2T`. **Sem garantia `L∞ ≤ T` em RGB.** Desliga o inter-canal. |
| `--no-interch` | Desliga a predição G → R,B. |
| `--inter` | Modo delta inter-esquadro por raio (1 bit por raio). Ganho de cerca de 1% em fotos; desligado por padrão. |
| `--exp-curve-tol N` | (experimental) erro máximo das fórmulas, limitado a `T`; o resto vai para resíduo 2D. Só muda o encoder. |
| `--exp-curve-bias N` | (experimental) rejeita fórmulas com erro médio acima de `N` no segmento. Só muda o encoder. |
| `--exp-chroma-tol-1x` | (experimental) com YCoCg-R, croma com `T` em vez de `2T`. |
| `--exp-quadtree` | (experimental) quadtree de superfícies polinomiais 2D por canal + `lscan` nos pixels residuais. Ver abaixo. |

### Níveis `ultra` e `ultra-legacy`

O `ultra` usa YCoCg-R com `T=16`. Na versão anterior, hoje `ultra-legacy`, a croma usava `2T` e as fórmulas
constantes atravessavam a imagem inteira no plano Cg: a faixa desse plano numa foto (~40 níveis) cabe na janela
de `±32`. O Cg reconstruído ficava quase plano, o vermelho virava oliva (viés RGB de −7,7/+6,5/−5,4) e apareciam
listras ao longo dos raios. O `ultra` atual usa `--exp-curve-bias 1 --exp-chroma-tol-1x`, só no encoder: o
formato e o decoder não mudaram, e arquivos antigos continuam abrindo.

Medido contra o JPG original de uma foto de 7024×12480 (87,7 MP):

| Nível | Tamanho | PSNR | Viés R/G/B | Erro máx. |
| --- | ---: | ---: | ---: | ---: |
| `high-1` (RGB, `T=8`) | 16,3 MB | 37,0 dB | +0,2/+0,1/0,0 | 8 |
| `ultra` | 5,3 MB | 32,2 dB | −0,4/−0,4/+0,1 | 47 |
| `ultra-legacy` | 3,8 MB | 24,7 dB | −7,7/+6,5/−5,4 | 77 |

Outras combinações medidas (variantes experimentais): `--exp-curve-bias 1 --exp-curve-tol 8` dá 7,1 MB e 33,8 dB;
`--exp-curve-tol 4 --exp-curve-bias 1 --exp-chroma-tol-1x` dá 9,7 MB e 33,9 dB, com menos listras finas.

## CLI

```bash
# Lossless estrito (T = 0)
diagcodec encode entrada.png saida.digc --tolerance 0

# Near-lossless, erro máximo 4 por pixel, curvas até grau 2, com relatório
diagcodec encode entrada.png saida.digc --tolerance 4 --degree 2 --stats

# RGB via YCoCg-R (sem garantia L∞ em RGB), sem predição inter-canal
diagcodec encode entrada.png saida.digc --tolerance 4 --ycocg
diagcodec encode entrada.png saida.digc --tolerance 0 --no-interch

# Decodificação
diagcodec decode saida.digc reconstruida.png

# Abrir direto em uma janela, sem gravar outro formato (Esc ou q fecha)
diagcodec view saida.digc
```

Entradas aceitas: 8 bits por canal, modos `L` e `RGB`. Outros modos (`RGBA`, `P`, `CMYK`, 16 bits) são
rejeitados com mensagem de erro. Dimensões até 65535 × 65535. Também funciona como
`python -m diagcodec.cli ...`.

## Comparar imagens: `diagcodec compare`

```
diagcodec compare img1 [img2 ... imgn] [--original PATH] [-verbose | --verbose]
```

Compara `.digc` (decodificado em memória) e imagens raster (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) com uma
referência. Sem `--original`, `img1` é a referência `[ORIG]` e as demais são avaliadas contra ela; com
`--original PATH`, a referência é `PATH` e `img1..imgn` são as variantes. Todas precisam ter as mesmas dimensões
(`W x H`); imagens em cinza ou com alfa são promovidas a RGB.

- **Terminal (sempre):** tabela com papel, arquivo, bytes em disco, bpp, `tam/orig` (bytes da imagem / bytes da
  referência), PSNR, SSIM (janela uniforme 7x7, média dos canais), `Linf` e `L1` (erro médio absoluto), mais o
  viés por canal em RGB (`dR dG dB`) e YCoCg (`dY dCo dCg`). Viés = média(variante − referência); positivo
  significa variante mais clara naquele canal.
- **`-verbose`/`--verbose`:** não abre janela; acrescenta MSE, RMSE, % de pixels idênticos e PSNR, `Linf`, `L1` e
  viés de cada canal RGB.
- **Janela (padrão):** alterna entre a referência e as variantes mantendo zoom e posição. `0` = referência,
  `1..9` = imagem de mesmo índice da tabela (`#`), `Espaço`/`→` próxima, `←` anterior, roda do mouse = zoom no
  cursor, arrastar = pan, `F` ajusta à janela, `Z` volta a 1:1. O HUD semitransparente mostra índice, nome,
  tamanho/bpp, PSNR, SSIM, `Linf`, `L1` e vieses; `M` ou `H` o alterna e `D` mostra o mapa de erro
  `|variante − referência|` ×8. `Esc` ou `Q` fecha.

Exemplo: `diagcodec compare --original foto.png output/foto_t4.digc output/foto_t8.digc output/foto_quad.digc`.

## Quadtree de superfícies `--exp-quadtree` (experimental)

Variante lado a lado, desligada por padrão; o `lscan` padrão não muda. Por canal, a imagem é coberta top-down por
blocos de 128, 64, 32 e 16 pixels. Um bloco inteiro dentro da imagem vira `SURFACE` se um polinômio 2D de grau 0, 1
ou 2 (o menor que servir, em coordenadas normalizadas [-1, 1]²) reconstrói o bloco com `|orig - recon| <= T` no
interior e `<= T // 2` na borda de 1 pixel. Blocos de 16x16 que não fecham, blocos parciais e as sobras de `W`/`H`
não múltiplos de 16 ficam `RESIDUAL`. O `lscan` só percorre os pixels `RESIDUAL` e usa os `SURFACE` já
reconstruídos como vizinhos causais.

- Formato: o magic continua `DIGC`; o bit 4 do byte de canais sinaliza o payload da quadtree (por canal: `u32` de
  tamanho + LZMA2 de `u32 n_simbolos | estrutura 2 bits/simbolo | coeficientes int16 (Q5)`), logo após o header e antes
  dos streams do `lscan`. O `decode` e o `view` detectam o flag sozinhos.
- Só com `--topology lscan` e sem `--inter`. Roda no backend Numba/Python (o nativo não tem esta variante).
- `T = 0` só aceita blocos que o polinômio reproduz exatamente.
- Cobertura: `diagcodec/tests/test_exp_quadtree.py` (roundtrip lossless, `L_inf <= T`, dimensões não múltiplas de 16,
  RGB, cinza, YCoCg-R, decoder idêntico à reconstrução do encoder, header).
- Benchmark (bytes e tempo contra o `lscan` puro): pendente.

## Topologias de percurso

`--topology` escolhe como a imagem é percorrida. O `lscan` é o padrão estável e grava `DIGC` com id 0; as demais são
variantes **(experimental)**, rodam no backend Numba/Python, tambem gravam `DIGC` (id da topologia nos bits 2..4 do byte de canais),
não aceitam `--inter` e são cobertas pelos testes de roundtrip. O `decode` e o `view` leem a topologia do header.

| `--topology` | Percurso | Status |
| --- | --- | --- |
| `lscan` | diagonal a 45°, "L"s até `min(W, H)`, serpentina na sobra | padrão, estável, nativo C/AVX2 |
| `fib` | partição recursiva em blocos de Fibonacci | (experimental) |
| `lscan_ext` | diagonal a 45°, braços do "L" até a borda real, sem serpentina | (experimental) |
| `bresenham_ext` | diagonal de canto a canto (Bresenham), braços até a borda, micro-raios nos degraus | (experimental) |

Tamanho em relação ao `lscan` (Numba para todos, T=0 / T=4):

| Imagem | `fib` | `lscan_ext` | `bresenham_ext` |
| --- | ---: | ---: | ---: |
| 960×720 | −0,74% / −2,34% | +0,33% / +0,09% | +0,35% / +0,77% |
| 4368×2457 | −3,42% / −2,75% | −0,00% / +0,22% | +2,70% / +2,82% |
| 8192×5464 | −2,32% / −1,72% | −0,01% / +0,09% | +0,77% / +0,53% |

O tempo não tem diferença consistente. Eliminar a serpentina não muda o tamanho, a diagonal inclinada o piora, e o
`fib` ganha de 1,7% a 3,4% nas imagens grandes. Os três ficaram abaixo do corte de 3% para o port em C e continuam
disponíveis só no Numba/Python.

## Convenções do projeto

O diagcodec é um laboratório de experimentos: ideias novas entram como variantes selecionáveis, lado a lado com o
original, e nunca são removidas, mesmo que percam no benchmark (ficam marcadas como "(experimental)"). A política
completa, para colaboradores e agentes, está em [`AGENTS.md`](AGENTS.md).

## Benchmarks

Tamanhos em bytes. PNG da Lena e do 960×720: `optimize=True`. PNG das imagens grandes: `compress_level=6`.
`T=4` usa o padrão (RGB direto, inter-canal ligado); todos os resultados com `T=0` foram verificados bit a
bit, e com `T=4` o erro máximo medido foi 4.

| Imagem | Resolução | PNG | `.digc` T=0 | T=0 / PNG | `.digc` T=4 | PSNR (T=4) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lena (cinza) | 512×512 | 150.733 | 143.744 | 0,95 | 53.254 | 40,3 dB |
| Foto reduzida | 960×720 | 1.189.275 | 1.055.103 | 0,89 | 419.222 | 40,7 dB |
| Foto (1) | 4608×2963 (13,7 MP) | 12.644.229 | 9.128.196 | 0,72 | 5.677.157 | 40,6 dB |
| Foto (2) | 4368×2457 (10,7 MP) | 7.832.975 | 6.247.498 | 0,80 | 2.870.741 | 41,6 dB |
| Foto (3) | 6000×4000 (24 MP) | 25.625.545 | 19.391.422 | 0,76 | 9.505.447 | 41,0 dB |
| Foto (4) | 6000×4000 (24 MP) | 24.960.275 | 17.190.983 | 0,69 | 11.952.373 | 40,0 dB |
| Foto (5) | 7680×4320 (33,2 MP) | 31.378.059 | 24.949.827 | 0,80 | 10.114.660 | 41,2 dB |
| Foto (6) | 7680×4320 (33,2 MP) | 18.333.123 | 15.510.769 | 0,85 | 8.112.821 | 41,7 dB |
| Foto (7) | 8192×5464 (44,7 MP) | 45.365.182 | 33.288.835 | 0,73 | 14.766.029 | 41,3 dB |

Tempos de encode em uma máquina Windows com Python 3.14 e Numba 0.68 (depois da compilação em cache):

| Imagem | T=0 | T=4 |
| --- | ---: | ---: |
| Lena | 1,1 s | 1,0 s |
| 960×720 | 1,8 s | 1,6 s |
| Foto (5), 33,2 MP | 31 s | 22 s |
| Foto (7), 44,7 MP | 84 s | 26 s |

O decode leva 1 s (960×720) a 16 s (33 MP). Para comparação, a versão em Python puro levava ~200 s no 960×720.

Com o backend nativo (C + AVX2, três threads: G primeiro, depois R e B em paralelo), medido na Foto (7), 44,7 MP,
em um Intel Core Ultra 7 265. Na v3 os raios verticais passaram a rodar em espaço transposto (VT, padrão);
`DGC_NATIVE_VT=0` mede o percurso direto anterior. Os arquivos são byte a byte iguais nos três caminhos:

| Foto (7) | Numba | Nativo v2 (`DGC_NATIVE_VT=0`) | Nativo v3 (padrão) |
| --- | ---: | ---: | ---: |
| Encode T=0 | 68,9 s | 10,7–13,7 s | 10,7–13,4 s |
| Encode T=4 | 23,3 s | 5,1 s | 3,9 s |
| Decode T=0 | 12,5 s | 2,0 s | 1,8 s |
| Decode T=4 | 11,5 s | 1,4 s | 1,2 s |

O encode `T=0` é limitado pelo LZMA do stream B do canal G (7 a 10 s, conforme a carga da máquina), por isso não
muda com a VT.

Os tamanhos de `T=0` da tabela anterior foram medidos antes do preset 4 do LZMA para streams B maiores que 1 MB
(encoder mais rápido, só altera o encoder): na Foto (7) o arquivo ficou em 33.389.937 B (+0,30%).

Para fotos com `T=4`, o JPEG com perda de qualidade comparável é 3x a 6x menor, mas não garante o erro máximo por
pixel. Este codec é near-lossless, não um codec de transformada.

## Testes

```bash
pytest
```

A suíte cobre roundtrip lossless (formas quadradas, retangulares e de 1 pixel de largura ou altura),
tolerância `L∞`, curvas quadráticas, o coder aritmético, as opções `--inter` e `--ycocg`, o teto de
`MAX_CURVE_LEN` e a igualdade byte a byte entre os caminhos Numba e Python puro. Os testes de
`test_native_parity.py` comparam o backend nativo (kernels escalares e AVX2) com o Numba: streams, arquivo
final, decode cruzado e L∞. Eles são ignorados se a biblioteca nativa não estiver compilada.
