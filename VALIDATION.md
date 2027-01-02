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

*\*`llama-completion` não suporta `--spec-type`; `llama-server` suporta nativamente (`--spec-type draft-mtp`). `greedy_parity_with_off=False` indica divergência de arredondamento/desempate em verificação `batch>1` vs `batch=1` (prefixo idêntico). O sweep completo `K=0/2/4/6` do Lab 1B (seção `Principia Lumina` abaixo, `llama.cpp 50283ac`) confirmou que **`draft_n_max=2`** é o ótimo em ambas as quantizações (`Q8_0`: `40,75 tok/s` `+45,7%`, `EDP 2,50×`; `Q4_K_M`: `45,57 tok/s` `+13,9%`, `EDP 1,38×`), revertendo a regressão de `K=6` em `Q4_K_M`.*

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
- **Ganhos comprovados:** (1) eficiência física de referência na classe `9B` (`42,19 tok/s`, `1968 mJ/tok`, `EDP 0,0466` em `Q4_K_M`, `2,20×–2,45×` melhor EDP que `Gemma-4-12B-it` em `16K`, `+640 MiB` [`+0,625 GiB`] de VRAM de `0→16K`); (2) **`GSM8K 94,20%`**, **`MathVista-mini 76,33%`** (acima de `GPT-5-Nano` e `Gemini-2.5-Flash-Lite`), **`OCRBench 81,00%`** (acima de `GPT-5-Nano`), **`MMLU-Redux 81,33%`**; (3) alinhamento sem recusas (**`0/100` re-auditado diretamente no `v2.0` na Fase 0**, `21/12/2026`).
- **Limitações honestas que motivam o `Lumina 3`:** (1) gap de **`−17,6` a `−47,7 pp`** frente ao `Qwen3.5-9B` oficial em instruções restritas (`IFEval` `−17,6`, `IFBench` `−26,5`), raciocínio longo/PhD (`SuperGPQA` `−18,7`, `GPQA-Diamond` `−30,2`, `MathVision` `−47,7`), contexto longo raciocinado (`LongBench-v2` `−32,7`) e código (`LiveCodeBench-v6` `−33,6`) — faixa global de `−8,2` (`OCRBench`) a `−47,7 pp` (`MathVision`) nos 16 benchmarks com referência `Qwen3.5-9B`, atribuível ao orçamento curto de `<think>` do doador `Ornith-1.5-9B` e ausência de RLVR em código/IF/JSON; (2) extração JSON rígida (`typed-decisions` `34,5%` com GBNF vs `24,7%` sem; `ExtractBench-short` `12,44%` com GBNF vs `0,00%` sem); (3) alucinação visual (`HallusionBench 43,0%`). *(Nota: os 4 benchmarks antes pulados e o `MTP A/B` foram concluídos na Fase 0 e no Lab 1B — ver tabelas acima e abaixo.)*
- **Encerramento oficial:** `Lumina-2-9B v2.0` fica congelado como release final da geração 2; o roteiro completo de aprendizado e o plano do **`Lumina 3` (`6B–12B`, eficiência extrema + multimodal, avaliando próximos doadores abertos como eventual `Qwen 4 / Qwen 4 VL / Qwen 4 9B`)** estão consolidados em [`docs/LUMINA_TECH_STACK.md`](docs/LUMINA_TECH_STACK.md).

---

## `Principia Lumina` — Lab 1 & Lab 1B (Falsificação Empírica em GPU, `2× Tesla T4`, `21/12/2026`)

Execuções reais no Kaggle (`NVIDIA Tesla T4 ×2`) via [`scripts/kaggle_principia_lumina_lab1.py`](scripts/kaggle_principia_lumina_lab1.py) e primitivas em [`src/llm2/research/principia_primitives.py`](src/llm2/research/principia_primitives.py):
- **Lab 1 (`aitherl/principia-lumina-lab1-gpu-t4x2`, `2026-12-21T17:03:00Z → 18:14:44Z`):** Tracks A, B e C concluídas; Track D falhou com `AttributeError: module 'lumina2_pro_eval_wave_a' has no attribute 'PORT'`, corrigido no Lab 1B. Relatório: `scratch/kaggle_out_principia_lab1/principia_lumina_lab1_report.json`.
- **Lab 1B (`aitherl/principia-lumina-lab1b-gpu-t4x2`, `2026-12-21T18:33:37Z → 19:31:18Z`, `llama.cpp 50283ac`):** Bônus Track A2 (`morpho_cheby_k2_dasca`) + Track D completa (D1, D2, D3). Relatório: `scratch/kaggle_out_principia_lab1b/principia_lumina_lab1b_report.json`.
- **Teorias e roadmap:** consolidados em [`docs/PRINCIPIA_LUMINA_THEORIES.md`](docs/PRINCIPIA_LUMINA_THEORIES.md).

### Track A (+ Bônus A2) — `Morpho-Cheby`, `DASCA` & Esparsidade Astrocítica (WikiText-103 byte-level)

Configuração: `dim=384`, `n_layers=8`, `n_heads=6`, `hidden_dim=1024`, `seq_len=256`, `batch_size=32`, `steps=650`, `lr=8e-4`, `wd=0,05` (`AdamW`, `seed=42`), `5.324.800` tokens por variante (subconjunto `[:80.000]` linhas do `train` WikiText-103: `train=23.603.321` bytes, `val=1.146.708` bytes), `AMP FP16` + loss FP32, contagem de parâmetros únicos (embeddings compartilhados contados uma vez).

| Variante | Origem | Params únicos | vs `dense_swiglu` | `val_loss` | `val_bpb` | `Δ bpb` | `train_tok_s` | `train_sec` | `peak_vram_mib` | `block64_union` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_swiglu` | Lab 1 | `14.358.912` | `1,00×` | `1,7893` | `2,5814` | ref | **`77.945,7`** | `68,31` | **`1526,2`** | `1,0000` |
| **`morpho_cheby_k2`** | Lab 1 | **`3.773.904`** 🏆 | **`3,80×` menor** | **`1,6629`** | **`2,3991`** 🏆 | **`−0,1823`** | `31.748,4` | `167,72` | `3589,4` | `1,0000` |
| **`morpho_cheby_k2_dasca`** | Lab 1B | `3.782.096` | `3,80×` menor | `1,6858` | **`2,4321`** | `−0,1493` | `28.339,4` | `187,89` | `4310,5` | `1,0000` |
| `dasca_rmsnorm` | Lab 1 | `14.367.104` | `1,00×` | `1,7068` | `2,4623` | `−0,1191` | `59.617,4` | `89,32` | `2147,8` | `1,0000` |
| `morpho_cheby_k3` | Lab 1 | `5.543.416` | `2,59×` menor | `1,7753` | `2,5612` | `−0,0202` | `23.984,3` | `222,01` | `4353,5` | `1,0000` |
| `per_token_sparse_k2` | Lab 1 | `14.383.488` | `1,00×` | `1,8656` | `2,6915` | `+0,1101` | `69.144,7` | `77,01` | `1758,1` | `0,8283` |
| `astrocytic_slow_tau64` | Lab 1 | `14.383.488` | `1,00×` | `1,9401` | `2,7990` | `+0,2176` | `64.423,7` | `82,65` | `1707,7` | **`0,2500`** 🏆 |

*Nota científica: `morpho_cheby_k2` venceu o baseline denso com `3,80×` menos parâmetros, mas treinou `2,46×` mais lento e usou `2,35×` mais VRAM no protótipo PyTorch (que já evita materializar `W(z_l)` via `∑_k c_k (B_k x)`, mas ainda executa `K` matmuls separados sem kernel fundido e retém ativações intermediárias). Combinar `morpho_cheby_k2 + dasca` (`2,4321` BPB) foi melhor que denso (`−0,1493`), porém pior que `morpho_cheby_k2` puro (`+0,0330` BPB). `astrocytic_slow_tau64` reduziu a união de pesos em bloco-64 para `0,25` (vs `0,8283` per-token), mas degradou BPB (`+0,2176`) sem spine denso nem load-balance; além disso, `SlowAstrocyticMLP` aplica máscara após FFN densa (esparsidade simulada, sem economia real de FLOPs). Modelo pequeno byte-level (`seq_len=256`); ganhos não são extrapolados para escala `9B`.*

### Track B — `Symplectic CKDA`: `SO(2)` Binding + Action-Angle ($\alpha=1$) (Recall Associativo)

Configuração sintética: `2` camadas (`RecallCKDAModel`), `train_len=192`, `steps=450`, `batch_size=32`, `vocab=96`, `dim=128`, `n_heads=8` (`action_heads=2`, isto é, `2/8` cabeças fixadas em `α=1,0`), `8` pares `(K,V)` + distratores, extrapolação OOD em `T=384` e `T=768` (`12×16=192` seqs/comprimento).

| Variante | `train_sec` | `T192` (%) | `T384` (2× OOD, %) | `T768` (4× OOD, %) |
|---|---:|---:|---:|---:|
| `ckda_real_base` | `213,38` | `3,52%` | `3,26%` | `3,32%` |
| `ckda_so2_binding` | `215,00` | `3,52%` | `2,67%` | `3,19%` |
| `ckda_action_angle` | `214,67` | `51,17%` | `49,87%` | `45,38%` |
| **`ckda_combined`** (`SO(2)` + Action-Angle) | `213,54` | **`98,18%`** 🏆 | **`97,92%`** 🏆 | **`95,57%`** 🏆 |

*Nota científica: efeito sinérgico forte em recall associativo sintético (`SO(2)` isolado não resolve esquecimento; Action-Angle isolado chega a `~51%`; juntos `98,18%` → `95,57%` em `4×` OOD). Ainda não testado em linguagem real.*

### Track C — `BP-SSD` & `EA-BP` (PTQ sem QAT em `Qwen/Qwen2.5-0.5B` FP16)

Configuração: `168` camadas quantizadas em bit-planes assinados residuais (`group_size=64`), `4.080` tokens-alvo avaliados (`16×255` de `16×256=4.096` carregados, WikiText-2 validation), **`fp16_ppl = 14,241`**.

| Modo | `1-bit` PPL (`top1`) | `2-bit` PPL (`top1`) | `3-bit` PPL (`top1`) | `4-bit` PPL (`top1`) | `BP-SSD 2b→4b` $\alpha_{\text{stoch}}$ / $\alpha_{\text{greedy}}$ | `E[tok/step]` (`K=4`) | `eff_bpw` / speedup teor. vs `4b` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_signed_bp` | `8.017.768,7` (`0,00%`) | `229.147,2` (`0,02%`) | `10.690,8` (`4,31%`) | `12.059,4` (`2,01%`) | `0,0826` / `0,0512` | `1,090` | `9,174 bpw` / `0,436×` ❌ |
| `hadamard_signed_bp` | `105.879,0` (`1,10%`) | `1.615,1` (`12,38%`) | `82,3` (`42,70%`) | **`27,1`** (`62,52%`) | `0,2330` / `0,1588` | `1,303` | `7,676 bpw` / `0,521×` ❌ |

*Sweep `EA-BP` (`hadamard_signed_bp`, margem logit `2-bit` `τ`): `τ=0,5` (`54,58%` em `2b`, `2,908 bpw`, `56,25%` match `4b`) · `τ=1,0` (`28,04%`, `3,439 bpw`, `79,17%`) · `τ=2,0` (`6,59%`, `3,868 bpw`, `96,32%`) · `τ=3,0` (`1,91%`, `3,962 bpw`, `99,17%`) · `τ=5,0` (`0,05%`, `3,999 bpw`, `100,00%`). Nota de accounting: `eff_bpw` conta apenas os bit-planes (exclui overhead das escalas FP16 `group_size=64`, `+0,25 bpw`/plano) e o forward dequantiza em FP32/FP16 em vez de kernel `uint8` packed. Conclusão: **PTQ ingênuo em bit-planes foi falsificado** (`BP-SSD` mais lento que `4-bit` fixo); Hadamard melhorou `4-bit` PPL em `445×` (`12.059 → 27,1`), mas ainda longe de `14,24`, exigindo QAT (`Matryoshka Bit-Plane QAT`).*

### Track D1 — `<think>` Thermodynamic Quenching (`B=96`, `Lumina-2-9B v2.0 Q8_0`, `GSM8K n=20`)

| Modo | Acurácia (`n=20`) | Tokens médios | Early quench (%) | `wall_sec` | Energia total (`J`) | `Δ tokens` | `Δ tempo` | `Δ energia` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `<think>` | `100,0%` | `296,9` | — | `211,30` | `27.016,4` | ref | ref | ref |
| **Quenched (`B=96`)** | **`100,0%`** | **`192,8`** 🏆 | `100,0%` | **`148,12`** | **`18.646,8`** 🏆 | **`−35,08%`** | **`−29,90%`** | **`−30,98%`** |

*Limitação: piloto pequeno (`n=20` GSM8K) onde o baseline já gabaritou (`100%`), com assimetria de endpoint/teto (baseline via `/v1/chat/completions`, `max_tokens=768`; quenched via `/completion` com template `<think>\n`, até `6×96=576` tokens + probes `</think>\n#### ` de `16` tokens contabilizados em `q_tokens`; `35,08%` vem dos totais exatos no JSON, vs `35,06%` sobre médias arredondadas). Precisa de validação em `n≥200` com protocolo simétrico e benchmarks mais difíceis (`MATH-500`, `GPQA`, `AIME`) antes de alegar preservação geral de acurácia.*

### Track D2 — `MTP K-Sweep` (`K=0, 2, 4, 6`, `Lumina-2-9B v2.0`, `llama-server 50283ac`, `n_predict=192`)

| Quant | `K` | Prefill (`tok/s`) | Decode (`tok/s`) | `Δ Decode` | Aceitação (%) | Potência (`W`) | Energia (`mJ/tok`) | `Δ Energia` | VRAM (`GiB`) | `EDP` (`J·s/tok²`) | Ganho `EDP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` | `0` *(OFF)* | `201,66` | `27,96` | ref | — | `121,49` | `4345,1` | ref | `9,649` | `0,1554` | `1,00×` |
| **`Q8_0`** | **`2`** 🏆 | `136,64` | **`40,75`** 🏆 | **`+45,7%`** | **`71,79%`** | `103,23` | **`2533,3`** 🏆 | **`−41,7%`** | `10,118` | **`0,0622`** 🏆 | **`2,50×`** |
| `Q8_0` | `4` | `142,33` | `35,98` | `+28,7%` | `50,80%` | `103,48` | `2876,0` | `−33,8%` | `10,121` | `0,0799` | `1,94×` |
| `Q8_0` | `6` | `147,14` | `29,87` | `+6,8%` | `39,35%` | `102,70` | `3438,2` | `−20,9%` | `10,123` | `0,1151` | `1,35×` |
| `Q4_K_M` | `0` *(OFF)* | `213,80` | `40,01` | ref | — | `122,56` | `3063,2` | ref | `6,539` | `0,0766` | `1,00×` |
| **`Q4_K_M`** | **`2`** 🏆 | `135,46` | **`45,57`** 🏆 | **`+13,9%`** | **`68,75%`** | `115,17` | **`2527,3`** 🏆 | **`−17,5%`** | `6,909` | **`0,0555`** 🏆 | **`1,38×`** |
| `Q4_K_M` | `4` | `135,65` | `38,55` | `−3,6%` | `53,72%` | `102,62` | `2662,0` | `−13,1%` | `6,912` | `0,0691` | `1,11×` |
| `Q4_K_M` | `6` | `134,88` | `29,29` | `−26,8%` | `40,54%` | `103,32` | `3527,5` | `+15,2%` | `6,914` | `0,1204` | `0,64×` ❌ |

*Trade-off e escopo: `--spec-type draft-mtp --spec-draft-n-max 2` eleva VRAM em `+0,469 GiB` (`Q8_0`) / `+0,370 GiB` (`Q4_K_M`) e reduz `pp_tok_s` em `−32,2%` / `−36,6%`. Medição via `run_mtp_server_ab`: `1` disparo em prompt único curto (`enable_thinking=False`, `-c 4096`, `seed=42`, `n_predict=192`); falta média em prompts longos e modos `<think>`.*

### Track D3 — `Kauffman RAF` `KPR-Asym` Pilot (`25` tarefas Python inversas, `Lumina-2-9B v2.0 Q8_0`)

| Métrica | Valor |
|---|---:|
| Tarefas (`rec` 10 + `bfs` 8 + `dioph` 7) | `25` |
| `Pass@1` | `92,0%` (`23/25`) |
| **`KPR-Asym@4`** (com verificador formal Python) | **`100,0%`** (`25/25`, **`+8,0 pp`**) |
| Tentativas médias | `1,12` |
| Tempo total (`wall_sec`) | `135,37 s` |
| Energia total / por tarefa resolvida | `17.207,7 J` / `688,3 J/tarefa` |

*Limitação: piloto de `25` tarefas algorítmicas sintéticas geradas com semente fixa (`2026`), verificador via `exec` sem sandbox; não substitui `LiveCodeBench-v6`.*

---

## `Principia Lumina` — Campanha Completa Ondas 1–7B (`21–22/12/2026`, `Kaggle 2× Tesla T4`)

Campanha completa de falsificação empírica (`scripts/kaggle_principia_lab2a.py` → `kaggle_principia_lab5b_scaling.py`). O catálogo unificado completo (aprovados em produção `9B`, pendentes de kernel/re-teste e todos os descartados) está consolidado em [`docs/PRINCIPIA_LUMINA_THEORIES.md`](docs/PRINCIPIA_LUMINA_THEORIES.md). Abaixo os dois blocos decisivos de validação real:

### Onda 4 (`Lab 3B`) — Inferência & Inteligência Real no `Lumina-2-9B v2.0 Q8_0` (`MTP K=2` + NVML)

| Teste (`2× T4`, `llama.cpp 71cc0a4`) | Baseline | Candidato | Resultado / Veredito |
|---|---|---|---|
| **`T4` `Symbolic Offload`** (`30` tarefas STEM duras) | `<think>`: `13,33%` (`32.969 J/res`) | **`100,0%` (`30/30`), `914,6 J/res`** | **PASS** (**`+86,67 pp`**, **`36,05×` menos Joules/resolvido**) |
| **`T23` `Kolmogorov-Loop`** (`verify_small()`, 0 gabarito) | `<think>`: `13,33%` (`32.969 J/res`) | **`46,67%` (`14/30`), `6.832 J/res`** | **PASS** (**`+33,34 pp`**, **`4,83×` menos Joules/resolvido**) |
| **`T26+T52` `Neuro-CDCL + Jevons-TCAM`** (`30` SI/AST/JSON) | `93,33%` (`28/30`) | **`100,0%` (`30/30`)**, `2,89 ms` CPU | **PASS** (**`−100%` falhas**, `0,008%` overhead CPU) |
| **`T32` `Merkle-KV`** (`20` turnos c/ prefixo) | `29.438 ms`, `3.691,3 J` | **`12.737 ms`, `1.697,9 J`**, `100%` QA | **PASS** (**`−56,7%` prefill**, **`−54,0%` energia NVML**) |
| **`T44` `Amnesic Waves`** (`20` *Frame Lock*) | `0,0%` | **`40,0%`** | **PASS** (**`+40,0 pp` recuperação**) |
| **`T19` `MDL-Macro LZ78`** (tokens reais gerados) | `1,00×` | **Código `3,842×` \| JSON `2,883×` \| Math `2,858×`** | **PASS** (aguarda suporte de macro-tokens no decode) |
| **`T51` `Watt-Maxwell` + Re-teste `<think>` Quenching** (`MATH-500 L3–5`, `n=40`, `/completion`) | **`67,5%`** (`3.723 J/res`) | `quench_b96` / `watt_maxwell`: **`32,5%`** (`4.771 / 5.246 J/res`) | **KILL** (**`−35,0 pp`** e pior `J/res` — refutou piloto `GSM8K` do Lab 1B!) |
| **`T22` `VOI-Tree`** (`MATH-500 L4–5`, `n=20`) | `Maj@3`: `35,0%` (`16.672 J/res`) | `VOI-Tree`: `25,0%` (`12.803 J/res`) | **KILL** (`−10 pp` acurácia) |
| **`T25` `Gauge-Ensemble SO(2)`** (`Qwen2.5-0.5B`) | `b1_nll = 2,7483` | `2,7485..2,7556` | **KILL** (piorou NLL em todos os `ε`) |

### Onda 7B (`Lab 5B`) — Curva Real de Saturação (`65M`, `~100M` Tokens Únicos `FineWeb-Edu`, `2× T4` Paralelas)

`dim=512, L=12, n_heads=8, hidden=1536, seq=512, V=50.257 (GPT-2 BPE)`, batch efetivo `16.384 tok/step`, `AdamW(lr=6e-4, wd=0,1)` + warmup + cosine decay, `RoPE/RMSNorm/loss FP32`, NVML por GPU (`scratch/kaggle_out_lab5b/principia_lab5b_scaling_report.json`):

| Modelo | Params (Total / Backbone) | Tokens | `FW_PPL` (↓) | `WT_PPL` (↓) | Treino (`tok/s`) | `mJ/tok` (NVML) | Eval (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline_dense_bpe`** (`RoPE + SwiGLU`) | `66,64M` / `40,91M` | `99,94M` | **`72,86`** 🏆 | **`217,15`** 🏆 | `15.799` | `4,13` | `25.348` | `5.379 MiB` |
| `haar_only_bpe` (`T34b`) | `66,64M` / `40,91M` | `99,94M` | `80,09` (`+9,9%`) | `242,48` (`+11,7%`) | `14.509` | `4,51` | `20.621` | `5.482 MiB` |
| `morpho_haar_bpe` (`Morpho K=2 + Haar`) | `43,10M` / `17,36M` | `94,77M`* | `90,54` (`+24,3%`) | `300,60` (`+38,4%`) | `12.141` | `5,38` | `14.762` | `5.947 MiB` |
| `deq_anderson_bpe` (`K=4 Anderson + Haar`) | `29,14M` / **`3,41M`** | `99,94M` | `98,52` (`+35,2%`) | `317,19` (`+46,1%`) | **`25.006`** | **`2,65`** | **`41.535`** | **`3.867 MiB`** |

*Veredito da Onda 7B: **`T34b Haar-FFN` foi falsificado em escala real** (venceu em `2,3M` tokens na Onda 7, mas perdeu por `+9,9%` `FW_PPL` e `+11,7%` `WT_PPL` em `100M` tokens). `DEQ-Anderson` e `Morpho-Cheby` ficaram pendentes de eventual re-teste com `SwiGLU` puro (sem `Haar`). Outros sobreviventes de sistema/memória confirmados nas Ondas 1–7: **`T14 SDM-RAM`** (`100%` recall em `10K` fatos, `0 MiB` VRAM, `23,5 μs/tok` PCIe), **`T43/T46 Loci-Palace`** (`1,47×` em `64K`, `1,0000` needle cosine, índice `64×` menor), **`T27 ANS`** (`−32,6%` BF16 bit-exato) e **`T3 Matryoshka 2/4-bit QAT`** (`α=0,9372`, `EA-BP 99,77%` match).*

---

## Onda 8 — Kill-Switch H1 (`SL-ReLU2-DEQ`, `Kaggle 2× Tesla T4`, `30/12/2026`)

Execução real em `aitherl/onda8-h1-sandwich-killswitch-t4x2` (`18m31s`, `0` erros, `CUDA Graph` com `StaticKVCache` + `pos_buf` GPU + Triton `int8_group_linear` com `keep_weights_in_l2=True`; relatório `scratch/kaggle_out_onda8_h1/onda8_h1_killswitch_report.json`):

### Fase B — Mini-Treino `15M` Tokens Únicos `FineWeb-Edu` (`step=915`, protocolo idêntico à Onda 7B) — **✅ `PASS`**

| Modelo (`L_eff=12, d=512, h=1536`) | Backbone | `KV` slots | `5M` `FW_PPL` | `10M` `FW_PPL` | **`15M` `FW_PPL` (↓)** | **`15M` `WT_PPL` OOD (↓)** | Treino (`tok/s`) | Eval (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deq_anderson_bpe` *(ref Onda 7B, `Haar`)* | `3,41M` | — | `578,96` | `347,82` | `262,02` | — | `25.536` | `41.535` | `3.867 MiB` |
| `baseline_dense_bpe` *(ref Onda 7B, `12L`)* | `40,91M` | `12` | `576,53` | `341,10` | `251,94` | `1.250,21` | `15.815` | `25.260` | `5.379 MiB` |
| **`sl_swiglu_kv0`** *(H1, `4L`, KV fixo)* | **`13,64M` (`3,00×` menor)** | **`4`** | `559,55` | `331,72` | **`245,75`** (`−6,19`) | **`1.186,26`** (`−63,95`) | **`16.961`** | **`29.482`** | **`4.876 MiB`** |
| **`sl_swiglu_kv2`** *(H1, `4L`, KV a cada 2)* | **`13,64M` (`3,00×` menor)** | **`8`** | **`549,19`** | **`325,85`** | **`239,89`** (**`−12,05`** 🏆) | **`1.165,46`** (**`−84,75`** 🏆) | `16.168` | `28.045` | `4.940 MiB` |

### Fase A — Duelo `INT8 vs INT8` (`batch=1`, `T=512+256`, `CUDA Graph`) — **⚠️ `INCONCLUSIVA` (`latency-bound` em `d=512` na `T4`)**

| Cenário (`T4`, `4 MiB` L2) | `Core` (`MiB`) | `Backbone` (`MiB`) | `KV` (`MiB`) | Decode (`tok/s`) | `ms/tok` | `W` | `mJ/tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_12l_int8_bb` *(mesmo kernel Triton)* | `40,24` | `40,24` | `18,38` | `361,99` | `2,7625` | `48,38` | `133,65` |
| `sandwich_1l_int8_kv0_bb` *(`Core < 4 MiB` L2)* | **`3,35`** | **`10,08`** | **`4,59`** | `369,29` (`1,020×`) | `2,7079` | `48,24` | `130,63` (`−2,26%`) |
| `sandwich_1l_int8_kv2_bb` | `3,35` | `10,08` | `10,72` | `348,31` (`0,962×`) | `2,8710` | `48,15` | `138,24` |
| `dense_12l_fp16_bb` / `sandwich_1l_fp16_kv0_bb` | `78,02` / `6,50` | `78,02` / `19,53` | `18,38` / `4,59` | `347,93` / `356,98` (`1,026×`) | `2,874` / `2,801` | `52,60` / `52,35` | `151,18` / `146,65` |

*Diagnóstico & Fila do Modal (`L4`/`A100` `BF16`):*
- **Fase B `PASS`:** `sl_swiglu_kv2` superou o denso `12L` em `−12,05 FW_PPL` e `−84,75 WT_PPL` OOD com `3,00×` menos backbone e `−439 MiB` VRAM (`kv2` venceu `kv0` por `−5,86 FW_PPL`). Pela Lei dos `100M+` tokens, segue promovido para validação definitiva de `100M` tokens.
- **Fase A inconclusiva (não `KILL`):** em `d=512`, `~96%` do tempo (`~2,65 ms` de `2,76 ms`) foi latência fixa de ~220 micro-kernels/token (cortar `37,8 MiB` entre `FP16` e `INT8` economizou só `0,112 ms` = `354 GB/s` de DRAM), tornando impossível observar ganho de L2 hit nessa dimensão na `T4`.
- **Fila Modal (`L4`/`A100` `BF16`, `40–48 MiB` L2):** (1) treino completo `100M` tokens `FineWeb-Edu` de **`sl_swiglu_kv2`** (+ ablação `kv0` e `iso-VRAM`) contra `baseline_dense_bpe` (`72,86`); (2) duelo físico de L2 residency em escala real **DRAM-bound (`d=1536–2048` Q4/INT8 com `Core < 40 MiB` L2)**.

---

## Onda 8 — Kill-Switch H4 (`WY-Chunked Antikythera Action-Angle CKDA`, `Kaggle 2× Tesla T4`, `30/12/2026`)

Execução real em `aitherl/onda8-h4-chunked-ckda-killswitch-t4x2` (`33m10s`, `0` erros, relatório `scratch/kaggle_out_onda8_h4/onda8_h4_killswitch_report.json`):

### Parte 1 (Paridade & Throughput `65M` `3:1`) — **✅ `CANDIDATE_MODAL_L4_A100`**
- **Paridade exata CUDA vs sequencial:** `chunk_32` (`fwd_err = 1,67e-6`, `grad_err = 4,77e-6`, `7.507 tok/s`), **`chunk_64`** (`fwd_err = 1,79e-6`, `grad_err = 4,77e-6`, **`8.585,3 tok/s`** = **`10,42×`** sobre `824 tok/s` da Onda 7, `0` NaN em `915` passos, `8.461 MiB` VRAM). Faixa `8.000–11.000 tok/s` esperada na `T4` por ausência de TF32 em `dplr_chunked` FP32.

### Parte 2 (`4× OOD Recall` `T192 → 384 → 768`) — **✅ Bug Descoberto, Corrigido & Re-verificado (`+70,97 pp`!)**
- `chunk_64` rodou **`8,05×` mais rápido** (`26,53s` vs `213,54s` no Lab 1), mas inicialmente caiu para `T192 36,78% / T384 20,57% / T768 23,24%` porque `Antikythera-Warp` aplicou rotação posicional $\theta(\text{pos}, e_h)$ também nas **cabeças Action (`25%`, $\alpha \equiv 1$)**.
- **Re-verificação em GPU após o fix (`aitherl/onda8-h2-agre-banks-killswitch-t4x2`, `30/12/2026`):**
  - `action_content_so2=False` *(Action sem rotação)*: `T192 19,73% / T384 17,58% / T768 17,97%` ❌.
  - **`action_content_so2=True`** *(Action `25%` com mini `SO(2)` por conteúdo + Angle `75%` com `Antikythera-Warp` posicional)*: **`T192 97,85% / T384 96,29% / T768 94,21%`** em **`27,47s` (`7,77×` mais rápido que Lab 1)** — **travada como variante oficial da H4 para o Modal `L4`/`A100`**.

### Parte 3 (`15M` Tokens Únicos `FineWeb-Edu` + `WikiText-103` OOD, `step=915`, `SwiGLU` puro) — **🏆 `−41,06 FW_PPL` (`−16,3%`)**

| Modelo (`L=12, d=512, h=1536`, `chunk=64`) | Backbone | `5M` `FW_PPL` | `10M` `FW_PPL` | **`15M` `FW_PPL` (↓)** | **`15M` `WT_PPL` OOD (↓)** | Treino (`tok/s`) | `mJ/tok` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dense_bpe` *(ref Onda 7B)* | `40,91M` | `576,53` | `341,10` | `251,94` | `1.250,21` | `15.815` | `4,13` | `5.379 MiB` |
| `sl_swiglu_kv2` *(ref H1, `4L`)* | `13,64M` | `549,19` | `325,85` | `239,89` | `1.165,46` | `16.168` | `4,08` | `4.940 MiB` |
| **`h4_sack_interleaved`** *(`L=3,7,11` globais)* | `40,99M` | **`511,66`** | **`291,50`** | **`210,88`** (`−41,06` 🏆) | `1.074,91` (`−175,30`) | `8.390` | `8,00` | `8.464 MiB` |
| **`h4_sack_top3`** *(`L=9,10,11` globais topo)* | `40,99M` | `517,88` | `293,74` | **`212,82`** (`−39,12`) | **`1.049,65`** (`−200,56` 🏆) | `8.154` | `8,17` | `8.464 MiB` |

- **Fila Modal (`L4`/`A100` `BF16`):** `h4_sack_top3` empatou em `FW_PPL` (`+0,9%`) e **venceu `interleaved` em OOD (`−25,26 WT_PPL`)**, destravando o duelo definitivo de **`100M` tokens `BF16`** comparando `h4_sack_interleaved` (KV `int4` por camada estilo MLA `c_{t,l}`) vs `h4_sack_top3` (KV `int4` cross-layer compartilhado ancorado em `L=9` estilo `The 2KB Token`), já com **`action_content_so2=True` travada como oficial**.

---

## Onda 8 — Kill-Switch H2 (`AGRE-Offload` só `Bank S`, `Kaggle 2× Tesla T4`, `30/12/2026`)

Execução real em `aitherl/onda8-h2-agre-banks-killswitch-t4x2` (`23m03s`, `0` erros, relatório `scratch/kaggle_out_onda8_h2/onda8_h2_killswitch_report.json`):

### Fase B — Mini-Treino `15M` Tokens Únicos `FineWeb-Edu` + `WikiText-103` OOD (`step=915`, `2` threads/worker) — **✅ `PASS` Total (In-Domain + OOD)**

| Modelo (`L=12, step=915 / 14,99M` tok) | GPU Backbone | Host RAM (`Bank S`) | **`15M` `FW_PPL` (↓)** | **`15M` `WT_PPL` OOD (↓)** | `gate_mean` / `std` | `gpu_step` / `cpu_opt` | Peak VRAM |
|---|---:|---:|---:|---:|---|---:|---:|
| `baseline_dense_bpe` *(ref Onda 7B `65M`)* | `40,91M` | `0` | `251,94` | `1.250,21` | — | — | `5.379 MiB` |
| **`agre_35m_134m_ram`** *(backbone `~2×` menor)* | **`21,34M`** | `134,2M` (`512 MiB`) | **`238,32`** (`−13,62`) | **`1.157,48`** (`−92,73`) | `0,451` / `0,453` | `820 ms` / `233 ms` | **`4.549 MiB`** (`−830 MiB`) |
| **`agre_65m_134m_ram`** *(iso-VRAM)* | `41,04M` (`+0,13M`) | `134,2M` (`512 MiB`) | **`227,58`** (`−24,36` / **`−9,7%`** 🏆) | **`1.136,36`** (`−113,85` / **`−9,1%`** 🏆) | `0,629` / `0,479` | `1.083 ms` / `195 ms` | `5.418 MiB` (`+39 MiB`) |

### Fase A — Overhead `batch=1` (`T=512+256`, `256 MiB` `Bank S` Pinned) — **⚠️ `+0,50 MiB` VRAM (`PASS`) / `+13,01%` Latência Eager Python**

| Cenário (`T4`, eager PyTorch) | Host RAM | Peak VRAM | Decode (`tok/s`) | `ms/tok` | `mJ/tok` | Delta |
|---|---:|---:|---:|---:|---:|---|
| `dense_12l_fp16` | `0 MiB` | `326,03 MiB` | `74,90` | `13,35` | `494,4` | ref |
| `agre_12l_banks_fp16` | **`256,0 MiB`** (`134,2M`) | **`326,53 MiB`** (`+0,50 MiB`) | `66,28` | `15,09` | `550,9` | `+1,74 ms` (`+13,01%`) \| `+11,42%` `mJ` |

*Diagnóstico & Fila Modal (`L4`/`A100` `BF16`):* `Bank S` acordou seletivamente (`gate = 0,629 ± 0,479`, zero overfitting em OOD) e até `agre_35m` com metade do backbone venceu o denso `65M`. O overhead de `+1,74 ms` em `65M` eager veio de alocações Python per-token (`torch.tensor` + 4 hashes), trivialmente eliminável em C++/Rust (`< 25 μs`, como validado em `SDM-RAM`). Promovido para validação de **`100M` tokens `BF16`** no Modal (com `Bank S` residente em VRAM durante o treino e offload *pinned* na inferência `B=1`).

---

## Onda 8 — Kill-Switch Físico H3 (`BPMQ-4/2` Triton Bit-Plane `BP-SSD`, `Kaggle Tesla T4`, `30/12/2026`) — **❌ `KILL` DEFINITIVO**

Execução real em `aitherl/onda8-h3-bpmq-triton-killswitch-t4` (`1m43s`, `0` erros, `triton.testing.do_bench` + `CUDA Graph` NVML em GEMV puro sem Hadamard, `group_size=128`, relatório `scratch/kaggle_out_onda8_h3/onda8_h3_killswitch_report.json`):

- **Sweep de tiles (`4096×4096`, `n_spills = 0` em todos os kernels):** melhor `BPMQ-2b` foi `u8 (BN=16, BK=256)` (`120,9 μs`, `39,2 GB/s`, `n_regs=64`); `u32` ficou muito mais lento (`712–1.665 μs`, `2,8–6,6 GB/s`).

| Geometria (`sm_75`) | `FP16` (`B=1`, cuBLAS) | **`Lumina-Q4` (`B=1`, Triton)** | `BPMQ-2b` (`B=1`, `2,25 bpw`) | `BPMQ-4b` (`B=5` verify) | **Ciclo `BP-SSD` (`K=4, α=0,937`)** |
|---|---:|---:|---:|---:|---:|
| **`4096×4096`** | `143,4 μs` (`234 GB/s`) · `9,47 mJ` | **`55,0 μs` (`157 GB/s`) · `5,20 mJ`** 🏆 | `117,7 μs` (`40,1 GB/s`) · `11,10 mJ` | `471,0 μs` (`20,0 GB/s`) · `35,99 mJ` | `268,1 μs/tok` (**`0,278×` vs Q4 \| `+250,6%` mJ** ❌) |
| **`11008×4096`** | `364,9 μs` (`247 GB/s`) · `31,58 mJ` | **`129,9 μs` (`179 GB/s`) · `14,70 mJ`** 🏆 | `325,8 μs` (`38,9 GB/s`) · `31,13 mJ` | `1.342,3 μs` (`18,9 GB/s`) · `100,66 mJ` | `752,8 μs/tok` (**`0,283×` vs Q4 \| `+247,6%` mJ** ❌) |
| **`4096×11008`** | `385,0 μs` (`234 GB/s`) · `35,95 mJ` | **`153,6 μs` (`151 GB/s`) · `15,49 mJ`** 🏆 | `355,2 μs` (`35,7 GB/s`) · `34,12 mJ` | `1.611,6 μs` (`15,7 GB/s`) · `115,64 mJ` | `848,9 μs/tok` (**`0,265×` vs Q4 \| `+269,2%` mJ** ❌) |

*Veredito (`KILL` definitivo):* mesmo com `n_spills = 0`, desempacotar planos de 1 bit em Triton genérico satura ALU em `35–40 GB/s` (**`0,456×`** vs `Lumina-Q4`), tornando o ciclo completo `BP-SSD` **`3,6×` mais lento (`0,275×`) e `+255,8%` mais caro em energia** que `Lumina-Q4`. Descartada da fila QAT do Modal; manter `Lumina-Q4` e `GSQ-RCO`.

---

## Auditoria A/B — `Runtime Lumina v1 + NSVIF` (`Lumina-2-9B v2.0 Q8_0`, `Kaggle 2× T4`, `30/12/2026`) — **⚠️ `PARTIAL_OR_ADJUST`**

Execução real em `aitherl/lumina-runtime-v1-nsvif-audit-t4x2` (`v2`, `COMPLETE`, relatório `scratch/kaggle_out_runtime_v1/lumina_runtime_v1_audit_report.json`) — protocolo **`[A/B Interno — slice reproduzível 130 itens seed=42, verificadores oficiais, NVML contínuo sem dupla contagem]`**:

| Benchmark (Slice `seed=42`) | Braço A (`Puro`, `MTP OFF`) | Braço B (`Runtime v1`, `MTP K=2`) | `Δ pp` | `J/resolvido` A → B | `Δ J/res` | Tent. (Recup.) | KV Cache Hit (`cache_n`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MATH-500** (`40` L3–5) | **`57,50%`** (`23/40`) | `27,50%` (`11/40`) | `−30,00 pp` ❌ | `8.149 → 7.968 J` | `−2,2%` | `2,25` (`7`) | **`45,12%`** (`11.036` tok) |
| **LiveCodeBench-v6** (`30`) | `36,67%` (`11/30`) | **`36,67%`** (`11/30`) | `0,00 pp` | `19.665 → 16.798 J` | **`−14,6%`** 🏆 | `3,00` (`0`) | **`22,90%`** (`13.210` tok) |
| **IFBench** (`40` strict / loose) | **`30,00%`** *(32,5%)* | `15,00%` *(17,5%)* | `−15,00 pp` ❌ | `24.564 → 5.990 J` | **`−75,6%`** | `1,23` (`1`) | **`36,69%`** (`2.736` tok) |
| **ExtractBench-short** (`20` docs, `919` campos) | **`6,53%`** (`60/919`) | `5,22%` (`48/919`) | `−1,31 pp` ❌ | `786 → 678 J` | **`−13,8%`** | `1,35` (`0`) | **`23,87%`** (`17.051` tok) |
| **Média dos 4 Gaps** | — | — | **`−11,58 pp`** ❌ | — | **`−26,54%`** 🏆 | — | **`22,9%–45,1%`** 🏆 |

- **Vitória de sistema validada em produção:** **`MTP K=2` (`--spec-type draft-mtp --spec-draft-n-max 2`) + `Merkle-KV` (`cache_prompt=True` com feedback no fim do prompt)** funcionou nativamente em **texto E visão (`--mmproj`)**, baixando a potência média da `2× T4` de `124–129 W → 106–110 W`, atingindo `22,9%–45,1%` de reuso real de KV (`timings.cache_n`) e cortando `−31,0%` da energia total e `−21,5%` do tempo no `ExtractBench` multimodal.
- **4 causas raiz das regressões na v1 (corrigidas na v1.1):** (1) desligar `<think>` (`enable_thinking=False`) em tarefas olímpicas/complexas derrubou `MATH-500` (`−30 pp`) e `IFBench` (`−15 pp`); (2) `NSVIFCompiler` estático de 14 regexes cobriu só `5/40` (`12,5%`) dos itens OOD do `IFBench`; (3) regex frouxo de `Sample Input/Output` no `LiveCodeBench-v6` rejeitou `100%` (`30/30`, `avg_attempts=3,00`, inclusive as `11/30` soluções corretas); (4) alterar o system prompt + retries por nulos no `ExtractBench` gerou `0` recuperações e `−1,31 pp`.

### Re-auditoria Final `Runtime Lumina v1.1` (4 Travas, `31/12/2026`, `v3` `390721613`) — **Fechamento da Rodada `2× T4`**

Execução real em `aitherl/lumina-runtime-v1-nsvif-audit-t4x2` (`v3`, `COMPLETE`, relatório `scratch/kaggle_out_runtime_v1_1/lumina_runtime_v1_audit_report.json`), mesmo slice de `130` itens `seed=42` (Braço A bit-exato idêntico à v1: `23/40`, `11/30`, `12/40`, `60/919`):

| Benchmark (Slice `seed=42`) | Braço A (`Puro`, `MTP OFF`) | **`Runtime v1.1`** (`MTP K=2`) | `Δ pp` | `J/resolvido` A → `v1.1` | `Δ J/res` | Tent. (Recup.) | KV Cache Hit (`cache_n`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ExtractBench-short** (`20` docs, `919` campos) | `6,53%` (`60/919`) | **`8,71%` (`80/919`)** 🏆 | **`+2,18 pp`** 🏆 | `795,2 → 342,6 J` | **`−56,92%` (`2,32×`)** 🏆 | `1,00` (`0`) | — *(`−35,5%` tempo, `−42,6%` J)* |
| **MATH-500** (`40` L3–5) | `57,50%` (`23/40`) | **`57,50%` (`23/40`)** ✅ | `0,00 pp` | `8.226 → 7.520 J` | **`−8,59%`** 🏆 | `1,48` (`12`) | **`36,89%`** (`5.278` tok) |
| **IFBench** (`40` strict / loose) | `30,00%` *(32,5%)* | `27,50%` *(32,5% loose)* | `−2,50 pp` | `24.867 → 23.746 J` | **`−4,51%`** 🏆 | `1,45` (`13`) | **`23,40%`** (`3.765` tok) |
| **LiveCodeBench-v6** (`30`) | **`36,67%`** (`11/30`) | `30,00%` (`9/30`) | `−6,67 pp` ❌ | `19.887 → 25.862 J` | `+30,05%` ❌ | `1,63` (`1`) | **`17,14%`** (`5.410` tok) |
| **Média dos 4 Gaps** | — | **`−1,75 pp`** *(+9,83 pp vs v1)* | `−1,75 pp` | — | **`−9,99%`** | — | — |

- **Política oficial cravada para inferência `Lumina 2 / 3` (encerrando a rodada `2× T4`):**
  1. **Padrão incondicional (zero treino, sem alterar prompt base):** **`MTP K=2` + `Merkle-KV` (`cache_prompt=True`) + `GBNF`** — validado em texto e visão (`--mmproj`), entregando **`−35,5%` tempo**, **`−42,6%` energia total** e **`−56,9%` `J/campo` (`2,32×`)** sem regressão no `ExtractBench-short` (`+2,18 pp`, IC 95% sobreposto).
  2. **Roteamento sob demanda (nunca forçado como wrapper global em queries gerais):** **`Symbolic Offload`** (para aritmética/DP/combinatória computacional), **`Neuro-CDCL + Jevons-TCAM`** (SI/AST/JSON) e **`Amnesic Waves`** (recuperação de *Frame Lock* multi-turno). Na `LiveCodeBench-v6`, o `SYSTEM_CODE_VERIFIED` extra alongou `<think>` causando truncamento em `2048` tokens em `19/30` itens (`0` falsos-rejeites de I/O, `zero_example_fallbacks=30`).
  3. **Próximo marco (`Modal L4/A100 BF16`, `scripts/modal_onda8_100m_bf16.py`):** encerrada a rodada `2× T4`; ordem de execução na virada do mês (`01/01/2027`): (1) `--arm l2_probe --gpu L4` (`<3 min`), (2) `--arm fusion_h1h4h2 --gpu A100` (`100M` tok, prioridade máxima), (3) ablações individuais (`h4_top3`, `h2_agre`, `h1_sandwich`) conforme saldo de créditos.

---

## Onda 8 & Tier 2 — Validação Definitiva `100M` Tokens `BF16` (`Modal NVIDIA L4`, `01/01/2027`)

Execução real em **`Modal NVIDIA L4`** (`sm_89`, `24 GiB` VRAM, `48 MiB` L2, `BF16` + `TF32`, `102.000.000` tokens `FineWeb-Edu` + `WikiText-103` pré-tokenizados em `85,3s` em container CPU-only sem GPU; relatórios em `scratch/modal_out_onda8/`).

### 1. Fase A da H1 Fechada na `L4` (`l2_probe`, `48 MiB` L2, `INT8 vs INT8`, `CUDA Graph` + `NVML`) — **✅ `PASS` Físico**

| Geometria (`L4`, `48 MiB` L2) | Caso | `Core` / `Backbone` | Decode (`tok/s`) | `W` | `mJ/tok` | `EDP` | Ganho vs `Dense 12L` |
|---|---|---:|---:|---:|---:|---:|---|
| **`d=1536, h=4096`** | `dense_12l_int8` | `334,2` / `334,2 MiB` | `358,70` | `53,65` | `149,57` | `0,000417` | ref |
| *(`Core < 48 MiB` L2)* | **`sandwich_1l_int8_kv0`** 🏆 | **`27,85`** / `83,6 MiB` | **`547,91`** | **`43,01`** | **`78,50`** | **`0,000143`** | **`1,527×` \| `−47,52%` mJ \| `2,92×` EDP** |
| | **`sandwich_1l_int8_kv2`** 🏆 | **`27,85`** / `83,6 MiB` | **`513,89`** | `45,47` | **`88,48`** | **`0,000172`** | **`1,433×` \| `−40,84%` mJ \| `2,42×` EDP** |
| *(Controle neg. FP16)* | `dense → sandwich_fp16_kv0` | `54,01 > 48 MiB` L2 | `250,89 → 292,92` | `63,8 → 60,9` | `254,4 → 207,9` | — | `1,168×` → **Penhasco L2 puro: `1,307×`** |
| **`d=2048, h=5504`** | `dense_12l_int8` | `597,2` / `597,2 MiB` | `244,08` | `64,39` | `263,81` | `0,001081` | ref |
| *(Borda `48 MiB` L2)* | **`sandwich_1l_int8_kv0`** 🏆 | **`49,77`** / `149,4 MiB` | **`388,08`** | **`59,63`** | **`153,65`** | **`0,000396`** | **`1,590×` \| `−41,76%` mJ \| `2,73×` EDP** |
| | `sandwich_1l_int8_kv2` | `49,77` / `149,4 MiB` | `312,02` | `62,36` | `199,86` | `0,000641` | `1,278×` \| `−24,24%` mJ \| `1,69×` EDP |
| *(Controle neg. FP16)* | `dense → sandwich_fp16_kv0` | `96,51 > 48 MiB` L2 | `159,60 → 181,40` | `68,3 → 68,0` | `428,2 → 374,6` | — | `1,137×` → **Penhasco L2 puro: `1,398×`** |

### 2. Duelo Definitivo `100M` Tokens Únicos `FineWeb-Edu` (`BF16`, `6.100` passos, `99,94M` tok — Onda 8 + Tier 2 Completo)

> **Fechamento Modal (`01/01/2027` — ENCERRADO):** **14 braços completos de `99,94M` tokens + `l2_probe` + `moonshot_l4_probes` + `su2_chunk_top3` (kill em 1h)** executados em **`NVIDIA L4` (`BF16` + `TF32`, NVML)**, com **`0` containers ativos** ao final e custo total de **`\$19,74` de créditos (`\$10,26` preservados intactos para `Lumina 3`, `Billed Cost: \$0,00`)**.

| # | Braço (`L4 BF16`, `dim=512, L_eff=12, V=50.257`) | Backbone Único | `Bank S` (RAM) | `KV` Global | **`FW_PPL` (↓)** | **`WT_PPL` OOD (↓)** | Treino (`tok/s`) | `mJ/tok` | Peak VRAM | Veredito / Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆1 | **`fusion_marlin_phi`** *(Fusion + `Phi_k` + `SwiGLU`)* | **`20,84M`** (`1,96×` menor) | `134,2M` *(RAM OK)* | `6.144 B/tok` (`75%` $O(1)$) | **`64,47`** (**`−11,5%`**) | **`176,74`** (**`−18,6%`**) | `14.518` | `5,281` | `9.328 MiB` | **✅ `PASS`** *(Campeão qualidade)* |
| 2 | **`fusion_h1h4h2`** *(1L+2L×4 CKDA + Bank S + 3L RoPE)* | **`20,71M`** (`1,98×` menor) | `134,2M` *(RAM OK)* | `6.144 B/tok` (`75%` $O(1)$) | **`64,92`** (**`−10,9%`**) | **`177,75`** (**`−18,1%`**) | `15.777` | `4,465` | `9.307 MiB` | **✅ `PASS`** (`≤69,0`) |
| 3 | **`fusion_gaterq_2bit`** *(Fusion + `Bank S` **2-bit**, `8×` menos RAM)* | **`20,71M`** (`1,98×` menor) | `134,2M` **2-bit** | `6.144 B/tok` (`75%` $O(1)$) | **`65,56`** (**`−10,0%`**) | **`182,00`** (**`−16,2%`**) | `14.804` | `4,863` | `9.308 MiB` | **✅ `PASS`** (`≤66,5`) |
| 4 | **`fusion_2kb_kv_dc128`** *(Fusion + Shared `int4 2KB-KV`, `d_c=128`)* | **`19,60M`** (`2,09×` menor) | `134,2M` *(RAM OK)* | **`68 B/tok`** (**`361×` menor!**) | **`66,78`** (**`−8,3%`**) | **`190,71`** (**`−12,2%`**) | `13.705` | `4,942` | `9.278 MiB` | ⚠️ `+0,28` vs `66,5`; vence MLA & `h4_top3`! |
| 5 | **`h4_top3`** *(9L CKDA `action_content_so2` + 3L RoPE)* | `41,28M` | `0` | `6.144 B/tok` (`75%` $O(1)$) | **`67,06`** (**`−8,0%`**) | **`182,87`** (**`−15,8%`**) | `16.229` | `4,358` | `8.527 MiB` | **✅ `PASS`** (`≤72,5`) |
| 6 | **`fusion_super_v1`** *(Marlin `Phi_k` + `GateRQ 2-bit` + `2KB-KV dc128`)* | **`19,73M`** (`2,07×` menor) | `134,2M` **2-bit** | **`68 B/tok`** (**`361×` menor!**) | **`67,12`** (**`−7,9%`**) | **`192,74`** (**`−11,2%`**) | `14.015` | `4,990` | `9.299 MiB` | ⚠️ FW PASS (`≤67,5`), RAM 2-bit OK; WT `+0,74` vs `192,0` *(vence MLA & E7!)* |
| 7 | **`mla_int4_interleaved`** *(3:1 CKDA + 3× MLA `int4` indep.)* | `40,30M` | `0` | **`204 B/tok`** (`120×` menor) | **`68,30`** (`−6,3%`) | **`198,12`** (`−8,8%`) | `15.120` | `4,740` | `8.508 MiB` | **✅ `PASS`** (`≤68,5`) |
| 8 | **`e7_relu2_gqa2`** *(`ReLU²` + Fenwick + `GQA2` + Post-SDPA Gate)* | **`37,74M`** (`−7,7%`) | `0` | `6.144 B/tok` (`4×` menor) | **`68,36`** (`−6,2%`) | **`194,54`** (`−10,4%`) | `14.113` | `4,959` | `8.192 MiB` | **✅ `PASS`** *(Sem `Bank S`!)* |
| 9 | **`fusion_2kb_kv`** *(Fusion + Shared `int4 2KB-KV`, `d_c=64`)* | **`19,37M`** (`2,11×` menor) | `134,2M` *(RAM OK)* | **`36 B/tok`** (**`682×` menor!**) | **`69,23`** (`−5,0%`) | **`209,44`** (`−3,6%`) | `14.093` | `4,966` | `9.275 MiB` | ⚠️ Vence denso (`d_c=128` recomendado) |
| 10 | **`h2_agre`** *(12L RoPE + `Bank S` VRAM→RAM)* | `41,04M` | `134,2M` *(RAM OK)* | `24.576 B/tok` | **`69,67`** (`−4,4%`) | **`197,78`** (`−8,9%`) | `31.124` | `2,251` | `6.455 MiB` | ⚠️ OOD PASS (`>66,0` FW) |
| 11 | **`dasca_swiglu`** *(`DASCA` + `RMSNorm`, iso-param)* | `40,93M` | `0` | `24.576 B/tok` | **`72,08`** (`−1,1%`) | `222,09` (`+2,3%`) | `26.938` | `2,600` | `5.945 MiB` | **✅ `PASS`** *(ganho leve FW, +4,9 OOD)* |
| — | `baseline_dense_bpe` *(ref Onda 7B, `RoPE+SwiGLU`)* | `40,91M` | `0` | `24.576 B/tok` | `72,86` | `217,15` | `15.799` *(T4)* | `4,13` | `5.379 MiB` | Baseline |
| 12 | **`h1_sandwich`** *(4L únicas looped `kv2`, `SwiGLU` puro)* | **`13,64M`** (**`3,00×` menor**) | `0` | `16.384 B/tok` | **`75,17`** (`+3,2%`) | `221,80` (`+2,1%`) | **`33.240`** | **`2,123`** | **`4.924 MiB`** | **✅ `PASS`** (`≤76,5`) |
| 13 | `morpho_cheby_k2_swiglu` *(Polinômio Chebyshev `K=2` + SwiGLU)* | `17,36M` (`2,36×` menor) | `0` | `24.576 B/tok` | `80,75` (`+10,8%`) ❌ | `240,39` (`+10,7%`) ❌ | `25.560` | `2,756` | `5.773 MiB` | **❌ `KILL`** *(perdeu p/ `h1_sandwich` 13,6M)* |
| 14 | `monarch_swiglu` *(`MonarchLinear` + SwiGLU)* | `20,46M` (`2,00×` menor) | `0` | `24.576 B/tok` | `81,19` (`+11,4%`) ❌ | `266,19` (`+22,6%`) ❌ | `29.728` | `2,352` | `5.224 MiB` | **❌ `KILL`** *(perdeu p/ `h1_sandwich` & `Fusion`)* |
| 15 | `su2_chunk_top3` *(Moonshot `H-P2` `SO(4)` 4×4 eager)* | `41,5M` | `0` | `6.144 B/tok` | `374,97` *@ `10M`* ❌ | `1.674,16` *@ `10M`* ❌ | `3.058` (`5,3×` lento) | — | — | **❌ `KILL` em 1h** |

- **Probes Moonshot `L4` (`moonshot_l4_probes`, `1m32s`, `scratch/modal_out_onda8/tier2_moonshot_l4_probes_report.json`):**
  - **`H2-9 Dendritic-Cone-Kaczmarz` (`10` habilidades sequenciais na `L4`, `0` `.backward()`):** **`0,0 pp` de queda de retenção** (`per_skill_immediate == final` bit-a-bit em todas as 10 tarefas; média `82,83%`, cosseno `0,9675`), porém despacho PyTorch eager levou `897,3 μs/tok` (exige kernel fundido/`CUDA Graph` para `< 50 μs/tok`).
  - **`H-P5 Hadamard-Syndrome` (`N=128, M=1024`, `0,0 MiB` VRAM extra):** `360,5 μs/tok` em eager Python com sync GPU→CPU (exige WHT em warp + C++ assíncrono).
- **Descobertas definitivas da campanha `Modal L4` (`01/01/2027` — ENCERRADA):**
  1. **Perfil Máxima Inteligência (`fusion_marlin_phi`):** `FW_PPL 64,47` (`−11,5%`) e `WT_PPL 176,74` (`−18,6%` OOD) com backbone **`1,96×` menor (`20,84M`)**, `75%` $O(1)$ e `Bank S` em RAM *pinned* (`0 MiB` VRAM no decode).
  2. **Perfil Máxima Compressão (`fusion_super_v1`):** empilhando simultaneamente **`2,07×` menos backbone (`19,73M`) + `GateRQ 2-bit` (`8×` ↓ RAM, `exported_host_eval_ok = true`) + `2KB-KV dc128` (`68 B/tok` = `361×` ↓ KV) + `Marlin Phi_k`**, atingiu **`67,12 FW` (`−7,9%`, PASS `≤67,5`) / `192,74 WT` (`−11,2%` OOD, apenas `+0,74` acima do teto `192,0`)**, vencendo `mla_int4_interleaved` (`68,30 / 198,12`, `204 B/tok`, `40,30M`) e `e7_relu2_gqa2` (`68,36 / 194,54`) sem colapso!
  3. **`E7` (`e7_relu2_gqa2`) validado em `100M` BPE:** **`68,36 FW` / `194,54 WT`** (`−6,2%` / `−10,4%` vs denso) com **`4×` menos KV** e **sem `Bank S`** — excelente bloco de atenção/FFN puro. **`DASCA`** (`72,08 / 222,09`) passou por margem estreita (`−0,78 FW`, `+4,94 OOD`).
  4. **3 falsificações definitivas em `100M` BPE (Lei dos 100M+ tokens):** **`Morpho-Cheby K=2`** (`80,75 / 240,39`) e **`MonarchLinear`** (`81,19 / 266,19`) perderam feio para `h1_sandwich` (`13,64M` looped `SwiGLU` puro: `75,17 / 221,80`); **`su2_chunk_top3`** (`4×4` bloco-diagonal) ficou `5,3×` mais lento e `+81,95 PPL` pior que `h4_top3` em `10M` tok. Todos descartados da arquitetura de produção.

---

## Exp #1 — Otimizações Autorais (`1A` Engenharia + `1B` `2KB-KV v2`, `Kaggle 2× T4`, `02/01/2027`)

Execução real em `2× Tesla T4` (`sm_75`, gratuito — Modal congelado em `\$10,26`, relatório `scratch/kaggle_out_exp1/exp1_authorial_opt_report.json`):

- **Parte 1A (Engenharia Pura, `GPU 0`):**
  - **`Action-Angle CKDA` `B=1` (`9L`, Triton in-place + `CUDA Graph`):** **`1.791,7 → 200,55 μs/camada` (`8,934×` speedup)** e **`478,60 → 59,69 mJ/tok` (`−87,5%` energia NVML = `8,02×` ↓ mJ/tok)** 🏆 *(Triton sem Graph: `1,238×`; erro FP16 acumulado em 9L×8 passos `8,79e-3`, FP32 CPU `9,09e-7`)*.
  - **`Bank S 4×2-bit uint8` real (`1M × 128`):** **`256,0 → 34,0 MiB`** em Host RAM (**`7,53×` menos RAM**, `0 MiB` VRAM, erro de unpack `2,2e-5`, `b1_prefetch = 494,8 μs` 100% oculto dentro dos `1.805 μs` das 9L CKDA) 🏆.
  - **`enable_gqa=True` na `sm_75` (`E7`):** **`4,564 ms` vs `0,546 ms` (`0,12×`, `8,36×` MAIS LENTO ❌)** — na Turing `sm_75`, `enable_gqa=True` cai silenciosamente no fallback `MATH` não-fundido. **Revertido** para `repeat_interleave`.
- **Parte 1B (`2KB-KV v2` vs `v1`, `14,99M` tok `FineWeb-Edu` + `WT-103` OOD, `2× T4`):**
  - `fusion_super_v1` (`68 B/tok`, `Bank S 34,0 MiB` real, eval OK): **`FW_PPL 250,84`** / **`WT_PPL 978,75`**.
  - `fusion_super_v2` (`82 B/tok`, `Hadamard-128 + g32 + k_RoPE 8D`, `34,0 MiB` real): `FW_PPL 250,54` (`−0,30`) / `WT_PPL 986,86` (**`+8,11` pior em OOD ❌**).
  - **Veredito (`KILL` do `2KB-KV v2` `d_rope=8`):** arquivado; manter `fusion_super_v1` (`68 B/tok` + `Bank S 34 MiB` real) para compressão extrema e `fusion_marlin_phi` + `KV-INT8` nos 3L globais para máxima qualidade OOD.

---

> **Histórico anterior:** resultados completos de Lumina-2-9B v1.0 (Ondas 0–4) e Lumina-1-4B v2 foram arquivados em [docs/archive/VALIDATION_LUMINA1_AND_V1.md](docs/archive/VALIDATION_LUMINA1_AND_V1.md) (snapshot integral na tag git archive-pre-cleanup-2026-12-21).
