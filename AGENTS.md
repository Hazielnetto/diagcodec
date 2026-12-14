# diagcodec: instruções permanentes para agentes e colaboradores

O diagcodec é um **laboratório de experimentos**, não um produto com releases lineares. Cada ideia nova é uma
**variante experimental** para comparar lado a lado (bytes e tempo), nunca uma atualização que substitui a anterior.

## Fluxo para qualquer pedido novo

1. **Nunca substitua nem sobrescreva** algoritmo, preditor, topologia ou padrão existente. O original fica intacto,
   mesmo que a ideia nova pareça melhor na teoria.
2. **Antes de codar, procure algo parecido no código:**
   - inédito: adicione como nova opção, flag ou modo paralelo na CLI;
   - já existe algo parecido: crie uma variante nomeada lado a lado (ex: `modo_v2`, `preditor_b`, `--exp-...`) que rode
     no mesmo benchmark que o original;
   - não implementável ou conflita com a arquitetura (ex: quebra a causalidade do bitstream): **pare e pergunte**
     antes de improvisar ou descartar.
3. **Nunca remova ou esconda uma variante**, mesmo que perca feio no benchmark. Marque como `(experimental)` no help da
   CLI e no README, e mantenha os testes de roundtrip e decodificação funcionando.
4. Otimizações do backend nativo (C/AVX2) também são variantes: entram selecionáveis, com o comportamento atual
   preservado, até o dono do projeto promovê-las a padrão.

## Convenções

- Extensão do arquivo codificado: **`.digc`** (`.dgc` é outro tipo de arquivo). O container `.digc` grava exclusivamente os magic bytes `DIGC` (sem número de versão). Nunca crie `DGC1`, `DGC2`, `DGC3` ou versionamento de formato no header; toda extensão ou experimento entra via bits reservados no byte de flags do próprio `DIGC`. Topologia nos bits 2..4 do byte de canais (`DGC1`/`DGC2` só são lidos, de arquivos antigos). `lscan` = padrão estável,
  bitstream que não muda.
- Todo modo novo precisa de teste de roundtrip: lossless bit a bit e `T > 0` com `L_inf <= T`.
- O backend nativo deve gerar arquivos **byte a byte idênticos** aos do Numba (testes em `tests/test_native_parity.py`).
- Resultados de benchmark, critérios de corte e decisões ficam no `README.md` e em `.kiro/plano-*.md`.
- Ambiente: `.venv` na raiz. Build nativo: `python -m diagcodec.native.build` (profile: `DC_PROFILE=1`).
  Testes: `.venv\Scripts\python.exe -m pytest diagcodec/tests`.
- Política completa também em `.kiro/steering/politica-engenharia.md`.
