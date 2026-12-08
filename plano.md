### 1. Estrutura de Diretórios do Projeto

Uma organização modular separa a geometria de varredura (topologia) do motor matemático (ajuste de curvas) e da serialização binária (empacotamento):

```text
diagcodec/
├── cli.py                  # Interface de linha de comando (argparse/click)
├── core/
│   ├── topology.py         # Varredura em esquadro [k,k] + zigue-zague residual
│   ├── predictor.py        # Ajuste de curvas (Camada 1) e critério de parada (T)
│   ├── synthesizer.py      # Agrupamento/meta-função (Camada 2) e fallback literal
│   └── bitstream.py        # Serialização binária e cabeçalho do arquivo customizado
├── metrics/
│   └── evaluator.py        # Cálculo de PSNR, MSE, erro máximo L_inf e taxa bpp
└── tests/
    └── test_roundtrip.py   # Validação bit-a-bit (T=0) e limites de tolerância

```

---

### 2. Especificação do Formato Binário (`.dgc`)

Para que a avaliação de tamanho real (em bytes) seja precisa desde o primeiro teste, o arquivo gerado precisa de um layout binário enxuto, sem overhead de JSON ou texto:

| Bloco | Tamanho | Descrição |
| --- | --- | --- |
| **Magic Bytes** | 4 bytes | Identificador do formato (ex: `DGC1`) |
| **Dimensões ($W, H$)** | 4 bytes | `uint16` para largura, `uint16` para altura |
| **Canais & Tolerância ($T$)** | 2 bytes | `uint8` para canais (1=Gray, 3=RGB/YCbCr), `uint8` para erro máximo $T$ |
| **Stream Principal** | Variável | Sequência de pacotes do núcleo quadrado ($\min(W,H)$ esquadros) |
| **Stream Residual** | Variável | Sequência de pacotes do zigue-zague ($\vert{}W-H\vert{} \times \min(W,H)$) |

**Estrutura de cada Pacote de Segmento:**

* **Header do Pacote (1 byte):** Bits `7..6` indicam o tipo de curva (`00` = Constante/RLE, `01` = Linear, `10` = Quadrática, `11` = Fallback Literal); Bits `5..0` (ou byte extra) indicam o comprimento $L$ do segmento até a ruptura.
* **Payload:** Coeficientes quantizados da função (ex: `int16` para inclinação/curvatura) ou os $L$ bytes literais caso o modo fallback seja acionado.

---

### 3. Pipeline de Execução (Encode e Decode)

1. **Pré-processamento de Cor (`cli.py`):**
* Carregar a imagem de entrada (PNG/BMP) como array NumPy (`uint8`).
* Se for RGB, converter para espaço **YCbCr** (separando luminância $Y$ de crominância $Cb, Cr$), permitindo aplicar tolerância $T$ mais rigorosa no canal $Y$ e mais flexível nos canais de cor.


2. **Extração Topológica (`core/topology.py`):**
* Determinar $S = \min(W, H)$.
* Gerar um gerador (*yield*) que entrega sequencialmente:
* Para $k$ de $0$ até $S-1$: âncora $[k, k]$, raio horizontal $[k, k+1 \dots S-1]$ e raio vertical $[k+1 \dots S-1, k]$.
* Para a área residual (se $W \neq H$): vetor 1D percorrido em serpentina horizontal (se $W > H$) ou vertical (se $H > W$), ancorado no último pixel da borda adjacente do quadrado.




3. **Ajuste de Curvas e Parada (`core/predictor.py`):**
* Receber o vetor 1D do raio atual e o valor inicial $y_0$.
* Testar progressivamente o avanço pixel a pixel ($x = 1, 2, \dots, L$):
* Ajustar modelo candidato (grau 0, grau 1: $y_0 + a x$, grau 2: $y_0 + a x + b x^2$).
* Verificar a condição de parada: $\max_{i \le L} \vert{}I[i] - \text{round}(\hat{I}[i])\vert{} > T$.


* Ao estourar $T$, recuar 1 pixel ($L-1$), registrar os coeficientes e reiniciar o processo a partir do pixel de ruptura.


4. **Síntese e Fallback MDL (`core/synthesizer.py`):**
* **Regra de Custo Mínimo:** Calcular `custo_formula` (bytes dos coeficientes + header) versus `custo_literal` ($L$ bytes brutos). Se $L \le \text{custo\_formula}$, descartar a equação e emitir um pacote de **Fallback Literal** (evita que ruído de alta frequência infle o arquivo).
* **Camada 2 (Meta-função):** Comparar os coeficientes do esquadro $k$ com o esquadro $k-1$. Se a variação dos coeficientes entre camadas adjacentes estiver dentro de $T$, codificar apenas o delta ($\Delta a, \Delta b$) ou fundir a superfície 2D.


5. **Reconstrução (`decode`):**
* Ler cabeçalho $\rightarrow$ alocar matriz vazia $(H, W)$ $\rightarrow$ executar as funções sequencialmente preenchendo os esquadros $[k, k]$ e depois o zigue-zague residual $\rightarrow$ salvar imagem reconstruída.



---

### 4. Interface CLI Alvo

A ferramenta deve expor comandos diretos para experimentação rápida em terminal:

```bash
# Compressão Lossless estrita (T = 0)
python cli.py encode entrada.png saida.dgc --tolerance 0

# Compressão Lossy controlada (erro máximo de 4 níveis por pixel) + relatório de métricas
python cli.py encode entrada.png saida.dgc --tolerance 4 --degree 2 --stats

# Descompressão e validação visual
python cli.py decode saida.dgc reconstruida.png

```

**Saída esperada com a flag `--stats`:**

```text
Resolução: 960x720 (Núcleo: 720x720 | Residual: 240x720)
Tolerância (L_inf): 4 | Grau Máx: 2
Segmentos: 18.420 (82% Polinomial | 18% Fallback Literal)
Tamanho Original: 2.073.600 bytes -> Comprimido: 314.880 bytes (6.58x | 3.64 bpp)
Qualidade: PSNR 44.12 dB | Erro Máximo Real: 4

```

---

### 5. Roadmap de Implementação em 4 Marcos

* **Marco 1 (Esqueleto + Roundtrip Lossless):** Implementar `topology.py` e `bitstream.py` apenas com modo constante/linear e fallback literal. Garantir que `encode --tolerance 0` seguido de `decode` produza um hash SHA-256 idêntico à matriz original para resoluções quadradas e retangulares.
* **Marco 2 (Polinômios e Tolerância $T$):** Adicionar ajuste incremental de grau 1 e grau 2 em `predictor.py` com quantização inteira dos coeficientes (ponto fixo em vez de `float32`, economizando 50% a 75% nos metadados).
* **Marco 3 (Meta-função da Camada 2):** Implementar a correlação entre esquadros adjacentes ($k$ e $k-1$) em `synthesizer.py` para fundir gradientes 2D contínuos.
* **Marco 4 (Otimização de Velocidade):** Migrar o loop interno de `predictor.py` (que testa pixel a pixel) para **Numba (`@njit`)** ou **Cython**, reduzindo o tempo de codificação de segundos para milissegundos.