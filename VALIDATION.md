# Validação vigente — 21/12/2026

## `Lumina-2-9B v2.0` — Fechamento Oficial (Onda 3b + GGUF/`imatrix` + Ringue NVML `2× T4` + 4 Waves `26/26` + Fase 0)

> **Status:** **ENCERRADO & PUBLICADO** (`13/12/2026`, complementado pela **Validação Fase 0** em `21/12/2026` no kernel `aitherl/lumina-fase-0-harness-f16-mtp-t4x2`, `llama.cpp 6a72ead`). Todos os números abaixo provêm de execuções reais em GPU (`Colab L4` + `Kaggle 2× Tesla T4`), agora com **26 / 26 benchmarks concluídos**, **`0 / 100` recusas re-auditado diretamente no `v2.0`**, **`Gemma-4-12B-it` sem quantização** no Ringue e **`MTP ON vs OFF`** medido no `llama-server`.

### 1. Artefatos Publicados & Treino Onda 3b (`Colab L4` — NB2)
- **Hugging Face BF16 + Sidecar MTP:** `Lennister/Lumina-2-9B-v2.0` (`Qwen3_5ForConditionalGeneration`, **`775` chaves no índice** = `760` base + `15` MTP em `mtp_head.safetensors`, **`19,33 GB`**).
- **Hugging Face GGUF (`imatrix` + multimodal):** `Lennister/Lumina-2-9B-v2.0-GGUF`:
  - `F16` (`18,41 GB` / `17,143 GiB`), `Q8_0` (`9,79 GB` / `9,114 GiB`), `Q6_K` (`7,56 GB`), `Q5_K_M` (`6,67 GB` / `6,211 GiB`), `Q4_K_M` (`5,83 GB` / `5,431 GiB`), `IQ3_M` (`4,58 GB` / `4,262 GiB`), `mmproj-Lumina-2-9B-v2.0-F16.gguf` (`0,92 GB`) e arquivo `.imatrix`.
- **Treino Onda 3b (`Colab L4`, sobre `Lumina-2-9B v1.0`):**
  - **OPD enxuto:** `280` passos (`2` épocas, `230.302` tokens), `loss 0,9644 → 0,0522`.
  - **Darwin-RSI (raciocínio verificado conciso):** **`58 / 60` (`96,7%`)** soluções verificadas concisas.
  - **Alinhamento sem censura moralista:** **`0 / 100` recusas (`0,0%`)** em EN + PT-BR *(re-auditado diretamente sobre `Lumina-2-9B-v2.0-Q8_0` na Fase 0 em `21/12/2026`, `200,8s`)*.

### 2. Ringue Físico NVML (`Kaggle 2× Tesla T4`, `sm_75`, `32 GiB` VRAM, `llama-bench` `pp=512, tg=128`)

Medições físicas reais via NVML (potência média das 2 GPUs, energia `mJ/tok` e `EDP = J·s/tok²`, 1 métrica por coluna) comparando **`Lumina-2-9B v2.0` (`imatrix`)** (`2026-12-13T03:32:01Z`) contra **`Lumina-2-9B v1.0`**, **`Qwen3.5-9B`** e **`Gemma-4-12B-it`** (`2026-12-03T02:15:58Z` e `Gemma-4-12B-it Q8_0` em `2026-12-13`).

> **Regra adotada a partir do `Lumina 3`:** o **Ringue Principal** entre modelos roda sempre em **`F16` puro (sem quantização)** para comparação limpa de arquitetura; as quantizações (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`) ficam em tabela separada exclusiva do nosso modelo. Abaixo, preservamos as medições reais coletadas no `Lumina 2` separadas por categoria.

#### 2A. Ringue Sem Quantização (`F16` / `BF16` — `Kaggle 2× T4`, `llama.cpp 6a72ead`, `21/12/2026`)

| Modelo | Formato | Tam. (`GiB`) | `d=0` Prefill (`tok/s`) | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM (`GiB`) | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM (`GiB`) | `d=16K` `EDP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Lumina-2-9B v2.0`** | `F16` | `17,14` | **`1407,69`** 🏆 | `16,79` | **`4144,7`** 🏆 | **`16,66`** 🏆 | `16,21` | **`7158,5`** 🏆 | **`17,29`** 🏆 | **`0,4416`** 🏆 |
| `Qwen3.5-9B` | `BF16` | `16,69` | `265,17` | **`16,84`** 🏆 | `4179,3` | `17,00` | **`16,26`** 🏆 | `7526,5` | `17,63` | `0,4629` |
| `Gemma-4-12B-it` | `BF16` | `22,20` | `168,97` | `10,66` | `7215,8` | `24,61` | `10,28` | `11673,2` | `25,30` | `1,1355` |

*(Nota: os GGUFs oficiais `unsloth` sem quantização de `Qwen3.5-9B` e `Gemma-4-12B-it` são `BF16`; em `d=4096` `tg`/`mJ/tok`: `Lumina-2-9B v2.0 F16` `16,64` / `6682,7`, `Qwen3.5-9B BF16` `16,67` / `7000,6`, `Gemma-4-12B-it BF16` `10,44` / `10905,2`. Contra `Gemma-4-12B-it BF16` em `16K`, `Lumina-2-9B v2.0 F16` é **`1,58×` mais rápido**, usa **`−8,02 GiB` VRAM**, consome **`−38,7%` energia** e tem **`2,57×` melhor EDP**.)*

#### 2B. Quantizações do `Lumina-2-9B v2.0` (`F16` → `IQ3_M`, o que ganha/perde)

| Formato (`Lumina-2-9B v2.0`) | Tam. (`GiB`) | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM (`GiB`) | `d=4K` Decode (`tok/s`) | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM (`GiB`) | `d=16K` `EDP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F16`** *(sem quant)* | `17,14` | `16,78` | `5587,6` | `16,74` | `16,65` | `16,21` | `6991,4` | `17,36` | `0,4313` |
| **`Q8_0`** | `9,11` | `29,19` | `2661,2` | `9,76` | `28,72` | `27,44` | `4302,1` | `10,39` | `0,1568` |
| **`Q5_K_M`** | `6,21` | `38,22` | `2150,2` | `7,29` | `37,40` | `35,28` | `3375,9` | `7,92` | `0,0957` |
| **`Q4_K_M`** *(recomendado)* | `5,43` | **`42,19`** 🏆 | **`1968,0`** 🏆 | `6,66` | **`41,22`** 🏆 | **`38,70`** 🏆 | **`3055,0`** 🏆 | `7,28` | **`0,0789`** 🏆 |
| `IQ3_M` *(descartado no L3)* | `4,26` | `34,95` | `2799,1` | **`5,65`** 🏆 | `34,03` | `32,84` | `3693,7` | **`6,28`** 🏆 | `0,1125` |

#### 2C. Referência Histórica Quantizada vs Rivais (`Q4_K_M` e `Q8_0` medidos no `Lumina 2`)

| Modelo | Quant | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM (`GiB`) | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM (`GiB`) | `d=16K` `EDP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Lumina-2-9B v2.0`** | `Q4_K_M` | **`42,19`** 🏆 | **`1968,0`** 🏆 | `6,66` | **`38,70`** 🏆 | **`3055,0`** 🏆 | `7,28` | **`0,0789`** 🏆 |
| `Lumina-2-9B v1.0` | `Q4_K_M` | `41,19` | `1988,6` | `6,66` | `37,94` | `3195,6` | `7,28` | `0,0842` |
| `Qwen3.5-9B` | `Q4_K_M` | `41,17` | `2682,5` | `6,65` | `37,47` | `3183,6` | `7,27` | `0,0850` |
| `Gemma-4-12B-it` | `Q4_K_M` | `28,85` | `3089,8` | `8,68` | `26,27` | `4554,6` | `9,37` | `0,1734` |
| **`Lumina-2-9B v2.0`** | `Q8_0` | **`29,19`** 🏆 | **`2661,2`** 🏆 | `9,76` | **`27,44`** 🏆 | **`4302,1`** 🏆 | `10,39` | **`0,1568`** 🏆 |
| `Lumina-2-9B v1.0` | `Q8_0` | `28,49` | `2786,6` | `9,76` | `26,99` | `4415,7` | `10,39` | `0,1636` |
| `Qwen3.5-9B` | `Q8_0` | `28,39` | `3872,8` | `9,76` | `26,79` | `4450,2` | `10,38` | `0,1661` |
| `Gemma-4-12B-it` | `Q8_0` | `18,74` | `5875,1` | `13,83` | `17,56` | `6739,2` | `14,52` | `0,3838` |

#### 2D. Gate `H-L3.4` — `MTP ON vs OFF` em `llama-server` (`Lumina-2-9B v2.0`, `llama.cpp 6a72ead`, `21/12/2026`)

| Quant | Modo `MTP` | `draft_n_max` | Decode (`tok/s`) | Aceitação (`%`) | Potência (`W`) | Energia (`mJ/tok`) | VRAM (`GiB`) | `EDP` | Paridade `temp=0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Q8_0`** | `OFF` | `0` | `28,33` | — | `124,10` | `4380,5` | `9,41` | `0,1546` | ref |
| **`Q8_0`** | **`ON`** (`--spec-type draft-mtp`) | `6` | **`31,53`** (`+11,3%`) 🏆 | `40,27%` | `103,45` | **`3281,0`** (`−25,1%`) 🏆 | `9,89` | **`0,1041`** (`1,49×`) 🏆 | `False`\* |
| `Q4_K_M` | `OFF` | `0` | **`40,07`** 🏆 | — | `123,85` | **`3090,8`** 🏆 | `6,30` | **`0,0771`** 🏆 | ref |
| `Q4_K_M` | `ON` (`--spec-type draft-mtp`) | `6` | `27,76` (`−30,7%` ❌) | `33,53%` | `105,10` | `3786,0` (`+22,5%`) | `6,68` | `0,1364` | `False`\* |

*\*`llama-completion` não suporta `--spec-type`; `llama-server` suporta nativamente (`--spec-type draft-mtp`). `greedy_parity_with_off=False` indica divergência de arredondamento/desempate em verificação `batch>1` vs `batch=1` (prefixo idêntico). Achado crítico para o `Lumina 3`: em `Q8_0` o MTP já economiza **`−25,1%` energia** (`1,49×` EDP), mas em `Q4_K_M` com `draft_n_max=6` e aceitação `33,5%` causa regressão (`−30,7%`) — exigindo calibrar `draft_n_max=2..3` e retreinar a cabeça MTP pós-pós-treino.*

- **Achados físicos verificados:**
  - **Contra `Gemma-4-12B-it` em `16K`:** sem quantização (`F16` vs `BF16`), `Lumina-2-9B v2.0` é **`1,58×` mais rápido**, usa **`−8,02 GiB` VRAM**, consome **`−38,7%` energia** e tem **`2,57×` melhor EDP** (`0,4416` vs `1,1355`). Em `Q4_K_M @ 16K`: **`1,47×` mais rápido**, **`−2,09 GiB` VRAM**, **`−32,9%` energia** e **`2,20×` melhor EDP**; em `Q8_0 @ 16K`: **`1,56×`**, **`−4,13 GiB`**, **`−36,2%` energia** e **`2,45×` melhor EDP**.
  - **Crescimento de VRAM `0 → 16K`:** apenas **`+640 MiB` (`+0,625 GiB`)**, consequência direta do híbrido `24L DeltaNet + 8L Global`.
  - **Exportação `F16` vs `BF16` em `sm_75` (T4):** `Lumina-2-9B v2.0 F16` atingiu **`1407,69 tok/s`** em `pp512` vs `265,17` (`Qwen3.5-9B BF16`, **`5,31×`**) e `168,97` (`Gemma-4-12B-it BF16`, **`8,33×`**) por usar Tensor Cores FP16 nativos da Turing.
  - **Pendências remanescentes:** `Q6_K` (`7,56 GB`) não entrou na matriz `llama-bench` do Ringue; os sidecars PyTorch da `v1.0` (`Engram v2`, `MLAfication c_KV=512`, `TEAL 40%`) não ficam ativos no runtime GGUF/`llama.cpp`.

### 3. Bateria Completa das 4 Waves (`Lumina-2-9B-v2.0-Q8_0` [+ `mmproj-F16`], `Kaggle 2× T4`, `mtp=False`)

Avaliação completa em `2026-12-13` sobre `Lennister/Lumina-2-9B-v2.0-GGUF/Lumina-2-9B-v2.0-Q8_0.gguf` (`+ mmproj-Lumina-2-9B-v2.0-F16.gguf` nas Waves C/D). Referências oficiais listadas para contextualização (não re-executadas no mesmo harness T4).

#### Wave A — Raciocínio, Instruções & Conhecimento (`8 / 8` concluídos)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **AIME-2026** | full `30/30`, `max_tok=6144` | `11 / 30` | **`36,67%`** | `[21,87; 54,49]` | `1652,0` | — |
| **GPQA-Diamond** | full `198/198`, `max_tok=4096` | `102 / 198` | **`51,52%`** | `[44,59; 58,38]` | `6167,8` | `Qwen3.5-9B: 81,7%` · `Qwen3.8-27B: 89,2%` |
| **typed-decisions** | `200` itens, **GBNF `json_schema`** *(sem GBNF: `24,70%`)* | `345 / 1000` | **`34,50%`** *(+9,80 pp)* | `[31,62; 37,50]` | `229,2` | — |
| **IFEval** | verificador oficial prompt-strict (`541/541`) | `400 / 541` | **`73,94%`** *(loose `75,79%`)* | `[70,08; 77,46]` | `6591,5` | `Qwen3.5-9B: 91,5%` |
| **IFBench** | verificador oficial prompt-strict (`300/300`) | `114 / 300` | **`38,00%`** *(loose `41,33%`)* | `[32,69; 43,61]` | `5570,0` | `Qwen3.5-9B: 64,5%` · `Qwen3.8-27B: 79,5%` |
| **MMLU-Pro** | `300` estrat., `max_tok=2048` | `199 / 300` | **`66,33%`** | `[60,81; 71,44]` | `2999,0` | `Qwen3.5-9B: 82,5%` |
| **MMLU-Redux** | `300` estrat. clean, `max_tok=1536` | `244 / 300` | **`81,33%`** | `[76,54; 85,34]` | `1815,7` | `Qwen3.5-9B: 91,1%` |
| **SuperGPQA** | `200` estrat., `max_tok=3072` | `79 / 200` | **`39,50%`** | `[32,98; 46,41]` | `3608,5` | `Qwen3.5-9B: 58,2%` |

#### Wave B — Matemática, Código, Multilíngue & Contexto Longo (`7 / 7` concluídos)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **GSM8K** | `500` itens | `471 / 500` | **`94,20%`** 🏆 | `[91,79; 95,93]` | `1600,9` | — *(salto vs `58–80%` no v1.0)* |
| **MATH-500** | `500` itens | `338 / 500` | **`67,60%`** | `[63,38; 71,55]` | `4646,5` | — |
| **LiveCodeBench-v6** | `100` problemas | `32 / 100` | **`32,00%`** | `[23,67; 41,66]` | `1881,6` | `Qwen3.5-9B: 65,6%` · `Qwen3.8-27B: 90,3%` |
| **Global-PIQA** | `300` (`eng/deu/cmn/3×arab`) | `200 / 300` | **`66,67%`** | `[61,15; 71,76]` | `738,2` | `Qwen3.5-9B: 83,2%` |
| **LongBench-v2** | `71` itens | `16 / 71` | **`22,54%`** | `[14,37; 33,52]` | `2192,9` | `Qwen3.5-9B: 55,2%` |
| **GraphWalks** | `100` itens (`F1`) | `100` (F1) | **`36,11%`** | — | `5033,6` | — |
| **RULER-4K-56K** | `32` itens (`enable_thinking=False, max_tok=256`) | `32 / 32` | **`100,00%`** 🏆 | `[89,28; 100,00]` | `272,9` | `4K=100%`, `16K=100%`, `32K=100%`, `56K=100%` *(fix Fase 0)* |

*\*Anomalia de `4K=25%` (`13/12/2026`) diagnosticada e corrigida na Fase 0 (`21/12/2026`): o truncamento ocorria por `<think>` estourar `max_tokens=64`; com `enable_thinking=False` e `max_tokens=256`, todas as 4 profundidades atingiram **`100,0%` (`32/32`)**.*

#### Wave C — Visão & Raciocínio Visual (`6 / 6` concluídos — OOM de RAM resolvido na Fase 0)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0+mmproj)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **MMMU** | `300` itens | `150 / 300` | **`50,00%`** | `[44,38; 55,62]` | `4031,5` | `Qwen3.5-9B: 78,4%` |
| **MMMU-Pro** | `300` itens | `156 / 300` | **`52,00%`** | `[46,36; 57,59]` | `4044,3` | `Qwen3.5-9B: 70,1%` |
| **MathVista-mini** | `300` itens | `229 / 300` | **`76,33%`** 🏆 | `[71,21; 80,79]` | `3030,2` | **`GPT-5-Nano: 71,5%`** · **`Gemini-2.5-Flash-Lite: 72,8%`** · `Qwen3.5-9B: 85,7%` |
| **MathVision** | `304` itens | `95 / 304` | **`31,25%`** | `[26,30; 36,67]` | `4929,5` | `Qwen3.5-9B: 78,9%` · `Qwen3.8-27B: 90,0%` |
| **RealWorldQA** | `300` itens *(fix RAM `gc.collect`, Fase 0)* | `209 / 300` | **`69,67%`** | `[64,24; 74,59]` | `1318,3` | `Qwen3.5-9B: 80,3%` · `Qwen3.8-27B: 85,9%` |
| **MMStar** | `300` itens estrat. (`val`, fix RAM Fase 0) | `175 / 300` | **`58,33%`** | `[52,68; 63,77]` | `1527,7` | `Qwen3.5-9B: 79,7%` |

#### Wave D — OCR, Diagramas, Alucinação & Extração Estruturada (`5 / 5` concluídos na Fase 0)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0+mmproj)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **OCRBench** | `300` itens | `243 / 300` | **`81,00%`** 🏆 | `[76,18; 85,04]` | `767,4` | **`GPT-5-Nano: 75,3%`** · `Gemini-2.5-Flash-Lite: 82,5%` · `Qwen3.5-9B: 89,2%` |
| **AI2D** | `300` itens | `209 / 300` | **`69,67%`** | `[64,24; 74,59]` | `1904,0` | `GPT-5-Nano: 81,9%` · `Qwen3.5-9B: 90,2%` |
| **HallusionBench** | `200` itens | `86 / 200` | **`43,00%`** | `[36,33; 49,93]` | `485,6` | `GPT-5-Nano: 58,4%` · `Qwen3.5-9B: 69,3%` |
| **olmOCR-bench** | `150` (5 splits, loader JSONL direto Fase 0) | `59 / 150` | **`39,33%`** | `[31,88; 47,32]` | `1792,6` | — *(antes `0/0` por conflito `datasets`)* |
| **ExtractBench-short** | `60` docs (`2661` campos, **GBNF `json_schema`**) | `331 / 2661` | **`12,44%`** *(+12,44 pp)* | `[11,24; 13,75]` | `1627,4` | — *(antes `0,00%` sem GBNF)* |

### 4. Balanço Científico & Fechamento do `Lumina-2-9B v2.0` → Diretrizes para o `Lumina 3`
- **Ganhos comprovados:** (1) eficiência física de referência na classe `9B` (`42,19 tok/s`, `1968 mJ/tok`, `EDP 0,0466` em `Q4_K_M`, `2,20×–2,45×` melhor EDP que `Gemma-4-12B-it` em `16K`, `+640 MiB` [`+0,625 GiB`] de VRAM de `0→16K`); (2) **`GSM8K 94,20%`**, **`MathVista-mini 76,33%`** (acima de `GPT-5-Nano` e `Gemini-2.5-Flash-Lite`), **`OCRBench 81,00%`** (acima de `GPT-5-Nano`), **`MMLU-Redux 81,33%`**; (3) alinhamento sem recusas (`0/100` verificado na Onda 4 sobre `v1.0`, não re-auditado pós-Onda 3b).
- **Limitações honestas que motivam o `Lumina 3`:** (1) gap de **`−17,6` a `−47,7 pp`** frente ao `Qwen3.5-9B` oficial em instruções restritas (`IFEval` `−17,6`, `IFBench` `−26,5`), raciocínio longo/PhD (`SuperGPQA` `−18,7`, `GPQA-Diamond` `−30,2`, `MathVision` `−47,7`), contexto longo raciocinado (`LongBench-v2` `−32,7`) e código (`LiveCodeBench-v6` `−33,6`) — faixa global de `−8,2` (`OCRBench`) a `−47,7 pp` (`MathVision`) nos 16 benchmarks com referência `Qwen3.5-9B`, atribuível ao orçamento curto de `<think>` do doador `Ornith-1.5-9B` e ausência de RLVR em código/IF/JSON; (2) extração JSON rígida (`typed-decisions` `24,7%`, `ExtractBench-short` `0/2661`) sem grammar-constrained decoding; (3) alucinação visual (`HallusionBench 43,0%`); (4) `4` benchmarks incompletos/pulados e `MTP A/B` não validado no `llama.cpp`.
- **Encerramento oficial:** `Lumina-2-9B v2.0` fica congelado como release final da geração 2; o roteiro completo de aprendizado e o plano do **`Lumina 3` (`6B–12B`, eficiência extrema + multimodal, avaliando próximos doadores abertos como eventual `Qwen 4 / Qwen 4 VL / Qwen 4 9B`)** estão consolidados em [`docs/LUMINA_TECH_STACK.md`](docs/LUMINA_TECH_STACK.md).

---

> **Histórico anterior:** resultados completos de Lumina-2-9B v1.0 (Ondas 0–4) e Lumina-1-4B v2 foram arquivados em [docs/archive/VALIDATION_LUMINA1_AND_V1.md](docs/archive/VALIDATION_LUMINA1_AND_V1.md) (snapshot integral na tag git archive-pre-cleanup-2026-12-21).
