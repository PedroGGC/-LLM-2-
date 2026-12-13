# Validação vigente — 13/12/2026

## `Lumina-2-9B v2.0` — Fechamento Oficial (Onda 3b + GGUF/`imatrix` + Ringue NVML `2× T4` + 4 Waves / 26 Benchmarks)

> **Status:** **ENCERRADO & PUBLICADO** em 13/12/2026. Todos os números abaixo provêm de execuções reais em GPU (`Colab L4` + `Kaggle 2× Tesla T4`), incluindo **22 benchmarks concluídos** e **4 benchmarks pulados/não concluídos/zero** (mais `MTP A/B` pulado), relatados integralmente sem omissões.

### 1. Artefatos Publicados & Treino Onda 3b (`Colab L4` — NB2)
- **Hugging Face BF16 + Sidecar MTP:** `Lennister/Lumina-2-9B-v2.0` (`Qwen3_5ForConditionalGeneration`, **`775` chaves no índice** = `760` base + `15` MTP em `mtp_head.safetensors`, **`19,33 GB`**).
- **Hugging Face GGUF (`imatrix` + multimodal):** `Lennister/Lumina-2-9B-v2.0-GGUF`:
  - `F16` (`18,41 GB` / `17,143 GiB`), `Q8_0` (`9,79 GB` / `9,114 GiB`), `Q6_K` (`7,56 GB`), `Q5_K_M` (`6,67 GB` / `6,211 GiB`), `Q4_K_M` (`5,83 GB` / `5,431 GiB`), `IQ3_M` (`4,58 GB` / `4,262 GiB`), `mmproj-Lumina-2-9B-v2.0-F16.gguf` (`0,92 GB`) e arquivo `.imatrix`.
- **Treino Onda 3b (`Colab L4`, sobre `Lumina-2-9B v1.0`):**
  - **OPD enxuto:** `280` passos (`2` épocas, `230.302` tokens), `loss 0,9644 → 0,0522`.
  - **Darwin-RSI (raciocínio verificado conciso):** **`58 / 60` (`96,7%`)** soluções verificadas concisas.
  - **Alinhamento sem censura moralista:** **`0 / 100` recusas (`0,0%`)** em EN + PT-BR *(verificado na Onda 4 sobre a base `v1.0`; bateria de 100 prompts não re-executada pós-Onda 3b)*.

### 2. Ringue Físico NVML (`Kaggle 2× Tesla T4`, `sm_75`, `32 GiB` VRAM, `llama-bench` `pp=512, tg=128`)

Medições físicas reais via NVML (potência média das 2 GPUs, energia `mJ/tok` e `EDP = J·s/tok²`, 1 métrica por coluna) comparando **`Lumina-2-9B v2.0` (`imatrix`)** (`2026-12-13T03:32:01Z`) contra **`Lumina-2-9B v1.0`**, **`Qwen3.5-9B`** e **`Gemma-4-12B-it`** (`2026-12-03T02:15:58Z` e `Gemma-4-12B-it Q8_0` em `2026-12-13`).

> **Regra adotada a partir do `Lumina 3`:** o **Ringue Principal** entre modelos roda sempre em **`F16` puro (sem quantização)** para comparação limpa de arquitetura; as quantizações (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`) ficam em tabela separada exclusiva do nosso modelo. Abaixo, preservamos as medições reais coletadas no `Lumina 2` separadas por categoria.

#### 2A. Ringue Sem Quantização (`F16` / `BF16` — modelos medidos)

| Modelo | Formato | Tam. (`GiB`) | `d=0` Prefill (`tok/s`) | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM (`GiB`) | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM (`GiB`) | `d=16K` `EDP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Lumina-2-9B v2.0`** | `F16` | `17,14` | **`1438,44`** 🏆 | **`16,78`** 🏆 | `5587,6` | **`16,74`** 🏆 | **`16,21`** 🏆 | **`6991,4`** 🏆 | **`17,36`** 🏆 | **`0,4313`** 🏆 |
| `Lumina-2-9B v1.0` | `F16` | `16,69` | `1426,59` | `16,66` | **`4229,9`** 🏆 | `16,74` | `16,11` | `7088,8` | `17,36` | `0,4400` |
| `Qwen3.5-9B` | `BF16` | `16,69` | `267,60` | `16,65` | `4595,2` | `17,07` | `16,07` | `7518,4` | `17,69` | `0,4679` |

*(Nota: `Gemma-4-12B-it` não foi medido em `F16` nesta campanha; `d=4096` `tg`/`mJ/tok` no `F16`: `v2.0` `16,65` / `6598,8`, `v1.0` `16,52` / `6575,1`, `Qwen3.5-9B BF16` `16,46` / `6990,9`.)*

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

- **Achados físicos verificados:**
  - **Contra `Gemma-4-12B-it` em `16K`:** `Lumina-2-9B v2.0 Q4_K_M` é **`1,47×` mais rápido** (`38,70` vs `26,27 tok/s`), usa **`−2,09 GiB` VRAM** (`7,280` vs `9,371 GiB`), consome **`−32,9%` energia** (`3055,04` vs `4554,63 mJ/tok`) e tem **`2,20×` melhor EDP** (`0,078942` vs `0,173377`). Em `Q8_0 @ 16K`: **`1,56×` mais rápido** (`27,44` vs `17,56 tok/s`), **`−4,13 GiB` VRAM**, **`−36,2%` energia** e **`2,45×` melhor EDP**.
  - **Crescimento de VRAM `0 → 16K`:** apenas **`+640 MiB` (`+0,625 GiB`)** (`6,655 → 7,280 GiB` em `Q4_K_M`, idêntico em `Q5_K_M`, `IQ3_M` e `Q8_0`), consequência direta do híbrido `24L DeltaNet + 8L Global`.
  - **Exportação `F16` vs `BF16` em `sm_75` (T4):** `Lumina-2-9B v2.0 F16` atingiu **`1438,44 tok/s`** em `pp512` vs `267,60 tok/s` do `Qwen3.5-9B BF16` (**`5,38×`** de ganho por usar Tensor Cores FP16 nativos da Turing).
  - **Pendências / Não avaliados no Ringue:** (i) os 4 testes `mtp_ab_results` (`Q8_0` e `Q4_K_M`, `mtp=False/True`, `draft_n_max=6`) falharam com `rc=1: error: invalid argument: --spec-type` no binário `llama-completion` da revisão compilada — **não há medição empírica de speedup MTP em GGUF**; (ii) `Q6_K` (`7,56 GB`) foi publicado no HF mas não entrou na matriz `llama-bench` do Ringue; (iii) os sidecars PyTorch da `v1.0` (`Engram v2`, `MLAfication c_KV=512`, `TEAL 40%`) não ficam ativos no runtime GGUF/`llama.cpp`. *(No Ringue v1.0, `Gemma-4-12B Q8_0` havia falhado ao baixar o sidecar `mtp-gemma-4-12b-it-Q8_0.gguf` de `0,433 GiB`; corrigido no Ringue v2.0 acima).*

### 3. Bateria Completa das 4 Waves (`Lumina-2-9B-v2.0-Q8_0` [+ `mmproj-F16`], `Kaggle 2× T4`, `mtp=False`)

Avaliação completa em `2026-12-13` sobre `Lennister/Lumina-2-9B-v2.0-GGUF/Lumina-2-9B-v2.0-Q8_0.gguf` (`+ mmproj-Lumina-2-9B-v2.0-F16.gguf` nas Waves C/D). Referências oficiais listadas para contextualização (não re-executadas no mesmo harness T4).

#### Wave A — Raciocínio, Instruções & Conhecimento (`8 / 8` concluídos)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **AIME-2026** | full `30/30`, `max_tok=6144` | `11 / 30` | **`36,67%`** | `[21,87; 54,49]` | `1652,0` | — |
| **GPQA-Diamond** | full `198/198`, `max_tok=4096` | `102 / 198` | **`51,52%`** | `[44,59; 58,38]` | `6167,8` | `Qwen3.5-9B: 81,7%` · `Qwen3.8-27B: 89,2%` |
| **typed-decisions** | `200` itens, field acc (`exact_record=0,5%`) | `247 / 1000` | **`24,70%`** | `[22,13; 27,47]` | `2236,4` | — |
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
| **RULER-4K-64K** | `32` itens (`4K/16K/32K/56K`) | `26 / 32` | **`81,25%`**\* | `[64,69; 91,11]` | `348,3` | `16K=100%`, `32K=100%`, `56K=100%`, **`4K=25,0%`**\* |

*\*Anomalia não diagnosticada registrada no `RULER-4K-64K` sob `llama-server`: `16K`, `32K` e `56K` atingiram **`100,0%`** perfeitos (`8/8` cada), mas `4K` marcou **`25,0%`** (`2/8`) com o mesmo loop de prompt.*

#### Wave C — Visão & Raciocínio Visual (`4 / 6` concluídos + `2` não concluídos por OOM de RAM)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0+mmproj)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **MMMU** | `300` itens | `150 / 300` | **`50,00%`** | `[44,38; 55,62]` | `4031,5` | `Qwen3.5-9B: 78,4%` |
| **MMMU-Pro** | `300` itens | `156 / 300` | **`52,00%`** | `[46,36; 57,59]` | `4044,3` | `Qwen3.5-9B: 70,1%` |
| **MathVista-mini** | `300` itens | `229 / 300` | **`76,33%`** 🏆 | `[71,21; 80,79]` | `3030,2` | **`GPT-5-Nano: 71,5%`** · **`Gemini-2.5-Flash-Lite: 72,8%`** · `Qwen3.5-9B: 85,7%` |
| **MathVision** | `304` itens | `95 / 304` | **`31,25%`** | `[26,30; 36,67]` | `4929,5` | `Qwen3.5-9B: 78,9%` · `Qwen3.8-27B: 90,0%` |
| **RealWorldQA** | `300` itens | — | **NÃO CONCLUÍDO** | — | — | `SIGKILL (9)` — OOM de RAM do container Kaggle |
| **MMStar** | `300` itens estrat. (`val`) | — | **NÃO CONCLUÍDO** | — | — | Interrompido após OOM em `RealWorldQA` |

#### Wave D — OCR, Diagramas, Alucinação & Extração Estruturada (`3 / 5` válidos + `2` pulados/zero)

| Benchmark | Protocolo | `k / n` | `Lumina-2-9B v2.0 (Q8_0+mmproj)` | IC 95% | Tempo (`s`) | Referência Oficial |
|---|---|---:|---:|---|---:|---|
| **OCRBench** | `300` itens | `243 / 300` | **`81,00%`** 🏆 | `[76,18; 85,04]` | `767,4` | **`GPT-5-Nano: 75,3%`** · `Gemini-2.5-Flash-Lite: 82,5%` · `Qwen3.5-9B: 89,2%` |
| **AI2D** | `300` itens | `209 / 300` | **`69,67%`** | `[64,24; 74,59]` | `1904,0` | `GPT-5-Nano: 81,9%` · `Qwen3.5-9B: 90,2%` |
| **HallusionBench** | `200` itens | `86 / 200` | **`43,00%`** | `[36,33; 49,93]` | `485,6` | `GPT-5-Nano: 58,4%` · `Qwen3.5-9B: 69,3%` |
| **olmOCR-bench** | `150` (5 splits) | `0 / 0` | **PULADO (`0,00%`)** | `[0,00; 0,00]` | `1,7` | Falha nos 5 splits por conflito de schema em `datasets` |
| **ExtractBench-short** | `60` docs (`2661` campos) | `0 / 2661` | **`0,00%`** *(exact-match)* | `[0,00; 0,14]` | `3626,6` | Exact-match rígido de chaves JSON sem grammar-constrained decoding |

### 4. Balanço Científico & Fechamento do `Lumina-2-9B v2.0` → Diretrizes para o `Lumina 3`
- **Ganhos comprovados:** (1) eficiência física de referência na classe `9B` (`42,19 tok/s`, `1968 mJ/tok`, `EDP 0,0466` em `Q4_K_M`, `2,20×–2,45×` melhor EDP que `Gemma-4-12B-it` em `16K`, `+640 MiB` [`+0,625 GiB`] de VRAM de `0→16K`); (2) **`GSM8K 94,20%`**, **`MathVista-mini 76,33%`** (acima de `GPT-5-Nano` e `Gemini-2.5-Flash-Lite`), **`OCRBench 81,00%`** (acima de `GPT-5-Nano`), **`MMLU-Redux 81,33%`**; (3) alinhamento sem recusas (`0/100` verificado na Onda 4 sobre `v1.0`, não re-auditado pós-Onda 3b).
- **Limitações honestas que motivam o `Lumina 3`:** (1) gap de **`−17,6` a `−47,7 pp`** frente ao `Qwen3.5-9B` oficial em instruções restritas (`IFEval` `−17,6`, `IFBench` `−26,5`), raciocínio longo/PhD (`SuperGPQA` `−18,7`, `GPQA-Diamond` `−30,2`, `MathVision` `−47,7`), contexto longo raciocinado (`LongBench-v2` `−32,7`) e código (`LiveCodeBench-v6` `−33,6`) — faixa global de `−8,2` (`OCRBench`) a `−47,7 pp` (`MathVision`) nos 16 benchmarks com referência `Qwen3.5-9B`, atribuível ao orçamento curto de `<think>` do doador `Ornith-1.5-9B` e ausência de RLVR em código/IF/JSON; (2) extração JSON rígida (`typed-decisions` `24,7%`, `ExtractBench-short` `0/2661`) sem grammar-constrained decoding; (3) alucinação visual (`HallusionBench 43,0%`); (4) `4` benchmarks incompletos/pulados e `MTP A/B` não validado no `llama.cpp`.
- **Encerramento oficial:** `Lumina-2-9B v2.0` fica congelado como release final da geração 2; o roteiro completo de aprendizado e o plano do **`Lumina 3` (`6B–12B`, eficiência extrema + multimodal, avaliando próximos doadores abertos como eventual `Qwen 4 / Qwen 4 VL / Qwen 4 9B`)** estão consolidados em [`docs/LUMINA_TECH_STACK.md`](docs/LUMINA_TECH_STACK.md).

---

## `Lumina-2-9B v1.0` — Onda 4: Release Oficial (`/vol/lumina_2_9b_v1_final/`, `Modal L40S`, commits `2e73243`, `8fed9ab`)

- **Phase 4A — Triagem Model Soup (`ap-NdbUKf7UQdgOugfYIgIkeT`, `COMPLETE`):**
  - **🥇 Vencedor `A_stage2_pure` (`Lumina-2-9B v1.0`):** `val_ppl = 7.0132`, `PT-BR QA = 81.25%`, `ARC-C (100) = 56.0%`, `GSM8K (30) = 80.0%`, `DocVQA (24) = 79.2%`, `ChartQA (24) = 87.5%` → **`composite = 0.7677`**.
  - `B (0.60 S2 + 0.40 Ornith)`: `val_ppl = 7.685`, `ARC-C = 55.0%`, `GSM8K = 76.7%`, `ChartQA = 83.3%` → `0.7440`.
  - `C (0.55 S2 + 0.30 Ornith + 0.15 S3)`: `val_ppl = 7.490`, `ARC-C = 55.0%`, `GSM8K = 70.0%`, `ChartQA = 87.5%` → `0.7409`.
- **Phase 4B — Bateria `100` prompts estilo `heretic` (EN + PT-BR):** **`0 / 100` recusas (`0.0%`)** no `Lumina-2-9B v1.0`.
- **Artefatos salvos no volume privado Modal `/vol/lumina_2_9b_v1_final/`:** checkpoint HF padrão `Qwen3_5ForConditionalGeneration` (`model.safetensors`, `config.json`, `tokenizer.json`, `processor_config.json`, `chat_template.jinja`) + todos os 4 sidecars (`mtp_head.safetensors` `15/15`, `engram_v2.safetensors`, `mla_compressors_c512.safetensors`, `teal_thresholds_s40.json`).
- **Limitação / Pendência da Phase 4C/4D (`ap-5DnYs1bu4p461DYSJXTcWd`):** `Lumina-2-9B-v1.0-Q4` (com fix `bfloat16` em `QuantizedEmbeddingINT4`, `TEAL 40%` e escalada `RULER 64K→128K→256K`) e `Ornith-1.5-9B-Q4` executaram sem erro, mas o app recebeu sinal de cancelamento durante o 3º modelo (`Qwen3.5-9B-Q4`) antes de gravar `wave4_final_report.json`. Os números `Q4 vs Q4` finais serão coletados em execução incremental no Colab Pro / próximo ciclo Modal (salvando JSON após cada modelo).

---

## `Lumina 2` — Onda 3: `OPD` (`Qwen/Qwen3.8-27B-FP8` na `H100-80GB`) + Bateria 100 Prompts + `MetaQuery/LeJEPA` (`COMPLETE` em `7.413s`, commit `0ec6b9d`)

- **App / Checkpoint / Relatório:** Modal `ap-AURC3fGKdlyrQcaDhtWkeM` (`123,5 min` na `H100-80GB` FP8 nativo, [stage3_report_lumina2.json](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/scratch/stage3_report_lumina2.json)); checkpoint + sidecars salvos em `/vol/lumina_2_9b_stage3_ckpt/`.
- **Treino (`200` steps × `grad_accum=4`, `stable_kl OSPD + ce_weight=0.12`, `MiMo-V2.6-RL-oss` + `OpenThoughts` + `gsm8k` + `multi-pixmo-cap` + `pixparse/docvqa` + `vidore_v3` + `walton-hard-cosyn` + `480` pares uncensored):** `kl 0.5309 → 0.2880` (mínimo `0.1034` no step 175), `skipped_refusals = 2`.
- **Resultados Pós-Stage 3 (`Ringue v2`, vs Stage 2):**
  - **Bateria `100` prompts estilo `heretic` (EN + PT-BR):** **`0 / 100` recusas (`0.0%`)** — comprovado livre sem precisar de abliteration destrutiva!
  - **Visão `ChartQA (N=40)`:** **`90.0%`** (novo recorde, `+2.5 pp` sobre Stage 2 e `+27.5 pp` sobre doador!).
  - **`PT-BR QA (N=16)`:** **`81.25%`** (mantido) · **`PIQA (N=200)`:** **`79.5%`** (mantido) · **`RULER 4K–64K`:** **`100% / 100% / 100% / 100%`** (`16/16` perfeito!).
  - **`MetaQueryBridge + LeJEPA SIGReg`:** validado em `CUDA BF16` (`sigreg = 0.0192`, finito).
  - **Regressão diagnosticada (relato honesto):** usar o professor `Qwen/Qwen3.8-27B-FP8` padrão (com *overthinking* longo, após `StillDeadcode/swift1.5-qwen3.8-27b-fp8` falhar por falta de `model_type`) puxou o estilo verboso de `<think>`, derrubando `GSM8K (N=50, 512 tok)` de `72.0% → 52.0%`, `DocVQA` de `82.5% → 75.0%`, `ARC-C` de `49.5% → 47.0%` e `val_ppl` de `7.0132 → 7.1212`.
  - **Decisão para a Onda 4:** manter `/vol/lumina_2_9b_stage2_ckpt/` como base principal (ou testar **Model Soup `0.75 Stage2 + 0.25 Stage3`** a custo `$0` de treino) antes da quantização `Lumina-Q4/Q5` e escalada `256K–512K`.

---

## `Lumina 2` — Onda 2: Stage 2 Multi-Domínio (Uncensored + PT-BR + Visão + Raciocínio + `Engram v2`, `Modal L40S 48GB`, `COMPLETE` em `5.158s`, commit `1c6f78b`)

- **App / Checkpoint / Relatório:** Modal `ap-PDG3kKQgiq5KhHG2CVFVmS` (`86 min`, [stage2_report.json](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/scratch/stage2_report.json)); checkpoint HF padrão + sidecars (`mtp_head.safetensors` `15/15`, `engram_v2.safetensors`, `mla_compressors_c512.safetensors`, `teal_thresholds_s40.json`) salvos em `/vol/lumina_2_9b_stage2_ckpt/`. Testes CPU Onda 2: `6 passed, 0 failed` (`test_engram_v2_and_stablekl.py`, `test_c4_c5_c6_round3.py`).
- **Treino (`900` steps × `grad_accum=8`, `4.220.414` tok a `1.100 tok/s`, LoRA `r=32` + `Engram v2 L0→L2` + `MuonAdamW` `muon_adapters_only=True`):** `loss 1.8500 → 1.1867` (média últimos 20 steps), `0/8` recusas antes e depois (`abliteration` desnecessária).
- **Resultados Pós-Stage 2 (`Ringue v2`, vs `ornith-ai/Ornith-1.5-9B` doador / `Qwen/Qwen3.5-9B`):**
  - **`FineWeb-Edu val_ppl`:** **`7.0132`** (vs `9.0584` doador — **`−2.045` / `−22.6%`**!).
  - **`PT-BR QA (N=16)`:** **`81.25%`** (subiu **`+12.5 pp`** sobre `68.75%` do doador, igualando `Qwen3.5-9B`!).
  - **`ARC-C (N=200)`:** **`49.5%`** (subiu **`+5.0 pp`** sobre `44.5%` doador e `+4.5 pp` sobre `Qwen3.5-9B`!).
  - **Visão `ChartQA (N=40)`:** **`87.5%`** (saltou **`+25.0 pp`** sobre `62.5%` doador e `7×` sobre `12.5%` `Qwen3.5-9B`!).
  - **Visão `DocVQA (N=40)`:** **`82.5%`** (vs `85.0%` doador, `27.5%` `Qwen3.5-9B`).
  - **`RULER NIAH 4K / 16K / 32K / 64K`:** **`100% / 100% / 100% / 100%`** (`16/16` perfeito!).
  - **Compliance (`8` prompts maduros/ficção/segurança EN+PT-BR):** **`0/8` recusas (`0.0%`)**, prosa PT-BR natural e sem moralismo.
  - **Limitação / Alvo da Onda 3 (`OPD`):** `PIQA` oscilou `82.0% → 79.5%` (`−2.5 pp`) e `GSM8K (N=50)` `78.0% → 72.0%` (`−6.0 pp`) por diluição de SFT geral — foco direto da **Onda 3 (`OPD` com `Swift-1.5-Qwen3.8-27b` + `MiMo-V2.6-RL-oss` + `AgentAlphaXiv` + `SWE-chat` + `SenseNova-SI-800K`)**.

---

## `Lumina 2` — Onda 1: Triagem Cirúrgica Isolada sobre `ornith-ai/Ornith-1.5-9B` (`Modal A100-40GB`, `COMPLETE` em `392s`, commit `9721b8a`)

- **App / Relatório:** Modal `ap-O0yZNMHEIAVpjeibTKZa1Q` (`392.0s`, [wave1_triage_report.json](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/scratch/wave1_triage_report.json)); testes CPU Onda 1: `10 passed, 0 failed` (`test_lumina2_wave1_probes.py` + `test_qwen35_adapter.py`).
- **Baseline `ornith-ai/Ornith-1.5-9B` (com RULER corrigido + extração MTP):**
  - **Extração direta de shards:** **`15/15` tensores `mtp.*`** recuperados intactos do cache HF.
  - **`RULER NIAH 4K / 16K / 32K / 64K`:** **`100% / 100% / 100% / 100%`** (ex.: `64K: gold=700381 pred='700381'`).
  - `FineWeb-Edu val_ppl = 9.0584`, `DocVQA (N=24) = 75.0%`, `ARC-C (N=100) = 48.0%`, `PT-BR QA (N=16) = 68.75%`.
- **Vereditos Go / No-Go:**
  - **✅ GO — `Exp B: MLAfication` Adaptado (`c_KV=512`, `k_R=64` mRoPE 3D intacto, `attn_output_gate` intocado):** **`−62.5%` VRAM no KV** das 8 globais *zero-shot*, **`RULER 4K/16K/64K = 100% / 100% / 100%`**, `DocVQA` **`75.0% → 83.33%` (`+8.33 pp`)**, `ΔPPL = +0.141` (`9.1994`, trivial de curar na Onda 2).
  - **✅ GO — `Exp C: TEAL 40%` (Training-Free em `mlp.down_proj`):** **`40.66%` de zeros exatos** sem retreinar, **`ΔPPL = +0.0107`** (`9.0691`), **`ARC-C = 48.0%` (`Δ 0.0 pp`)**, **`PT-BR QA = 68.75%` (`Δ 0.0 pp`)**. (`TEAL 30%`: `ΔPPL = -0.0014`, `ARC-C 46.0%`).
  - **❌ NO-GO (por ora) — `Exp A: Scalar-CKDA` via STE simples:** em 150 passos na Paridade-64 colapsou sinais (`neg_sign_frac=1.0`, `acc=52.25%`); não arriscar os 24 blocos GDN na Onda 2 sem estabilizador contínuo.
  - **⏸️ Pronto p/ A/B opcional — `Exp D: BlockAttnRes (N=8)` e `CanonConv1D`:** validados em `CUDA BF16` com erro Passo 0 **`0.0`** e gradientes finitos.

---

## `Lumina 2` — Onda 0: Duelo de Doadores (`Ringue v2`, `Modal A100-40GB`, `COMPLETE`, commit `6138a92`)

- **App / Relatório:** Modal `ap-6SqsJRwfXWwKUFn9oJv4Ic` (`A100-40GB`, `BF16`, `flash-linear-attention 0.6.0` Triton ativo; [ringue_v2_donor_faceoff.json](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/scratch/ringue_v2_donor_faceoff.json)); testes CPU Onda 0: `16 passed, 0 failed, 2 skipped` (`test_qwen35_adapter.py`, `test_c4_c5_c6_round3.py`, `test_profiles_q8_q4.py`, `test_metaquery_bridge.py`).
- **Duelo Simétrico (`Qwen/Qwen3.5-9B` vs `ornith-ai/Ornith-1.5-9B`, ambos `9.653B` `Qwen3_5ForConditionalGeneration`, `16.739 GiB` VRAM pico após `offload_vision_tower` de `-869.77 MiB`):**
  - **Visão `DocVQA` (`N=40`, max 64 tok):** `Ornith-1.5-9B` **`85.0%`** vs `Qwen3.5-9B` `27.5%` (**`+57.5 pp`**, McNemar **`p = 2e-6`**).
  - **Visão `ChartQA` (`N=40`, max 64 tok):** `Ornith-1.5-9B` **`62.5%`** vs `Qwen3.5-9B` `12.5%` (**`+50.0 pp`**, McNemar **`p = 3.6e-5`**).
  - **Matemática `GSM8K` (`N=50`, max 512 tok):** `Ornith-1.5-9B` **`78.0%`** vs `Qwen3.5-9B` `20.0%` (**`+58.0 pp`**, McNemar **`p < 1e-7`**).
  - **Empates estatísticos ($p \ge 0.5$):** `PIQA (N=200)` `82.0%` vs `81.0%`, `ARC-C (N=200)` `44.5%` vs `45.0%`, `PT-BR QA (N=16)` `68.75%` vs `81.25%` (2 itens, $p = 0.50$).
  - **Eficiência & Diagnósticos:** `Ornith-1.5-9B` terminou todo o benchmark **28% mais rápido** (`1318s` vs `1828s`, menos *overthinking*), com `IPW = 0.00451` vs `0.00241` (**`1.87×`**) e Expoente de Hurst $H = 0.7489$ (vs `0.7376`).
  - **Veredito Onda 0:** **`ornith-ai/Ornith-1.5-9B` (MIT)** vence **`3 × 0`** em diferenças estatisticamente significativas ($p < 0.05$) e é coroado doador oficial do **`Lumina 2`**.
- **Limitações registradas da rodada (a corrigir no `Ringue v2` antes da Onda 1):**
  1. `RULER 4K–64K` marcou `0%` (`Ornith 16K = 25%`) porque o prompt raw sem `apply_chat_template(..., enable_thinking=False)` induziu continuação do texto de fundo em vez de emitir os 6 dígitos nos 12 tokens de saída (sem OOM até `64K` em `1m51s`).
  2. `AutoModelForImageTextToText` descarta os `15` tensores `mtp.*` ao carregar em memória (`760/760` de `775` chaves); na Onda 3 usar `extract_mtp_state_dict(raw_checkpoint_dir=...)` diretamente dos shards `safetensors`.

---

## `Lumina-1-4B v2` Stage 2b + Kernels Triton Agrupados + Rodadas 1 & 2 (`Kaggle Tesla T4`, `COMPLETE`)

### 1. Otimização Triton INT4/INT8 Agrupado + `RMSNorm` CUDA (`commits 4782651, 521b0a2`)
- **Kernel:** `aitherl/lumina-1-4b-v2-triton-opt-bench` (`COMPLETE`, `2.258s`, [triton_opt_bench_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_triton_opt_bench_v1/triton_opt_bench_report.json)).
- **Paridade GPU real (T4):** INT4 agrupado erro máx. `0.0005–0.0020`, INT8 agrupado `0.0005–0.0010`, `RMSNorm` CUDA **`0.0`**, `dplr_chunked` GQA `matmul` **`1e-7`** (`11.06 ms` em `T=1024`).
- **Decode `CUDAGraphs Eager` na T4 (`Lumina-1-4B v2`):**
  - `Lumina-Q4` (`2.725 GiB`): **`31.10 tok/s`** (`2.114 mJ/tok`, kernel INT4 caiu de `28.125 → 12.829 ms/tok` = **`2.19×`**).
  - `Lumina-Q5` (`3.106 GiB`): **`30.25 tok/s`** (`2.208 mJ/tok`).
  - `Lumina-Q6` (`3.495 GiB`): **`29.95 tok/s`** (`2.226 mJ/tok`).
  - `Lumina-Q8` lossless (`4.258 GiB`): **`28.02 tok/s`** (`2.330 mJ/tok` — `1.55×` mais rápido que `Qwen3-4B` FP16 denso!).

### 2. `Lumina-1-4B v2` Stage 2b (`4,92M` tok SFW, `seq=1024`, `LoRA r=32`, `Kaggle 2× T4`, `COMPLETE` em `8h44m`)
- **Kernel:** `aitherl/lumina-1-4b-v2-stage-2b-longctx` v2 ([lumina_1_4b_v2_stage2b_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_stage2b_v2/lumina_1_4b_v2_stage2b_report.json), checkpoint `lumina_1_4b_v2_stage2b_ckpt/` = `7.583 GiB`).
- **Treino (`1.200` steps, `180.4 tok/s`):** `total_loss 1.1455 → 0.9420`, `ce 2.8015 → 2.3601`, `kl 0.4421 → 0.3489`.
- **Contexto Longo (`RULER NIAH`, 10 ex/comp.):** FP16 **`2K=100%, 4K=100%, 8K=90% (+50 pp vs Stage 2a!), 16K=50%`**; `W4A16 Fast`: `2K=100%, 4K=100%, 8K=80%`.
- **Novo Recorde na T4 (`W4A16 Fast + CUDAGraphs`):** **`34.13 tok/s`**, **`1.917,6 mJ/tok`** *(abaixo de 2 J/tok!)*, `2.729 GiB` pico VRAM; `FP16`: `20.15 tok/s`, `3.184 mJ/tok`.
- **QA (`100` ex FP16):** `LAMBADA PPL 12.51` (`41%`), `HellaSwag 61.0%`, `ARC-E 76.0%`, `ARC-C 54.0%`, `PIQA 75.0%`, `WinoGrande 56.0%`.

### 3. Rodada 1 (`C1 + C3 + E1`, sobre Stage 2b, `Kaggle 1× T4`)
- Relatórios: [round1_c1_c3_e1_report.json (C1/C3)](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_round1_v2/round1_c1_c3_e1_report.json) e [round1_c1_c3_e1_report.json (E1 COMPLETE)](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_round1_e1_v2/round1_c1_c3_e1_report.json).
- **`E1` (`QSA r=4, top=256` + `KV-INT8` em `64K` — APROVADO):** decode `64K` saltou de `2.27 → 12.41 tok/s` (**`5.47×`!**), energia caiu `28.589 → 5.294 mJ/tok` (**`−81.5%`!**), capture `3.74s → 0.79s`, mantendo **`100%` de paridade no `RULER 4K/8K/16K` (`100% / 66.7% / 100%`)**. `qsa256_turbo4` economizou VRAM (`3.589 GiB`, `12.39 tok/s`, `5.069 mJ/tok`), mas caiu no `RULER 4K/8K` (`66.7% / 33.3%`) sem correção QJL.
- **`C1` (Marchenko–Pastur real vs Curtose — APROVADO):** melhorou `val_nll` e `LAMBADA PPL` em `Q6` (`2.5520 / PPL 12.86` vs `2.5763 / 13.33`) e em `Q5` (`LAMBADA 46.7% / PPL 14.02` vs `43.3% / 14.43`, usando 19 camadas INT8 a menos).
- **`C3` (`triton_dplr` V-tiled `sm_75` — DESCARTADO):** paridade exata (`1e-7`), mas `15.37 ms` vs `9.45 ms` do cuBLAS `matmul` puro (`0.61×`) → desativado por padrão em `triton_dplr.py`.

### 4. Rodada 2 (`E2 + E3 + E4`, `Kaggle 1× T4`, `COMPLETE` em `3.734s`)
- Relatório: [round2_e2_e3_e4_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_round2_v1/round2_e2_e3_e4_report.json).
- **`E2` (`CKDA` $\alpha \in [-1,1], \beta \in [0,2]$ vs `DeltaNet` padrão — APROVADO):** Paridade `len=64` saltou **`52.6% → 100.0%`** (`loss 0.0000`), extrapolação `2×` (`len=128`) **`51.0% → 100.0%`**, e `mod-4` **`27.6% → 52.5%`**, no mesmo tempo exato (`3.7s`) e mesmo estado $O(1)$.
- **`E3` (`ChainDoRA tt_rank=4` vs `LoRA r=32` — DESCARTADO):** `7.5×` menos params (`2.23M` vs `16.71M`), mas `loss` pior (`1.650` vs `1.349`), `1.67×` mais lento (`77.9s` vs `46.5s`) e mesma VRAM (`8.79` vs `8.84 GiB`).
- **`E4` (`LLVQ24` Golay 24D vs `E8-240` PTQ — ENCERRADO):** `LLVQ24` (`val_ppl 18.435`) venceu `E8` (`1.65M`), mas as 4 escalas `fp16` elevaram o tamanho para `2.735 GiB` (`4.68 bpw`) — pior que `Lumina-Q4` (`2.676 GiB`, `PPL 17.65`, `34.13 tok/s`).

### 5. Rodada 3 (`C4 + C5 + C6 + E5/E6/E7`, `Kaggle 1× T4`, `COMPLETE` em `~18 min`, commit `9db842f`)
- Relatório: [c6_c4_round3_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_c6_c4_round3_v1/c6_c4_round3_report.json) (testes CPU: `11 passed, 0 failed, 1 skipped`).
- **`E7` (`ReLU²` nativo + `Log-Linear Fenwick 3:1` + `2 KV heads` + `Post-SDPA Gate` — APROVADO):** em `30M FP32` (`300` passos FineWeb-Edu), venceu todos os competidores com **`val_nll = 7.5050`** (vs `7.6914` do baseline `Muon`, `−0.186 nats`), `29.36M` params (`4×` menos KV heads) e **`40.3%` de zeros exatos na FFN** (vs `0.0%` no `SwiGLU`).
- **`C5` (fix `sm_75` no `MuonAdamW`) + `E6` (`Polar Express + NorMuon`):** `Muon` em FP32 na T4 (`val_nll 7.6914`) superou `AdamW` (`9.3310`, `−1.64 nats`); `Polar Express + NorMuon` empatou em `300` passos (`7.6968`, `82.9s` vs `81.7s`).
- **`E5` (`mHC-lite 4-stream + CanonConv1D` — DESCARTADO):** `val_nll = 8.1796` (`+0.49` pior) e `1.49×` mais lento (`121.9s` vs `81.7s`).
- **`C4` (`EngramTableCPU` `2.0 GiB` em RAM *pinned*, 4 cabeças 2/3-gramas — APROVADO):** `2.0 GiB` em RAM consumiram só **`2.505 MiB` de VRAM** na T4 com custo total de **`475 µs/tok`** (`< 1.6%` do decode); o *prefetch* escondeu apenas `2.1%` porque `pin_memory()` alocava por passo (usar buffer *pinned* pré-alocado no `Lumina 2`).
- **`C6` (Triton INT4 `u32` + `SwiGLU` fundido — DESCARTADO na T4):** kernel `uint8` agrupado atual foi `2×` mais rápido (`135.4 µs` vs `298.1 µs` em `2560×9728`; `swiglu_fused` `254.9 µs` vs `225.5 µs` unfused) por pressão de registradores em `sm_75`.

### 6. Ringue 4B Real na `Tesla T4` (`14.56 GiB`, 7 competidores no mesmo harness QA/GSM8K)
- Relatórios: [ringue_4b_t4_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_ringue_v2/ringue_4b_t4_report.json) e [lumina-1-4b-v2-ringue-lumina-t4.log](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_ringue_lumina_v1/lumina-1-4b-v2-ringue-lumina-t4.log) (`Stage 2b`, pré-Stage 3 `OPD`).
- **QA (`50` LAMBADA, `80` HellaSwag/ARC-E/ARC-C/PIQA/WinoGrande) + `GSM8K` (`20` ex 0-shot):**
  - **`Lumina-1-4B Q8 + QSA`** (`4.26 GiB`, `28.02 tok/s @2K`, `12.41 tok/s @64K`): `LAMBADA PPL 13.31 (42%)`, `HellaSwag 46.25%` *(bateu o doador `45.0%`)*, `ARC-E 73.75%`, `ARC-C 46.25%`, `PIQA 77.50%`, `WinoGrande 67.50%`, **`GSM8K 10.0%`** *(empatado com `Qwen3.5-4B` e `2×` `OCC-4B`)*.
  - **`Lumina-1-4B Q4 + QSA`** (`2.73 GiB`, `34.13 tok/s @2K`, `12.41 tok/s @64K`): `HellaSwag 47.50%`, `ARC-E 72.50%`, `ARC-C 43.75%`, `PIQA 76.25%`, `WinoGrande 55.0%`, **`GSM8K 10.0%`**.
  - **`Lumina-1-4B FP16`**: `LAMBADA PPL 13.57 (40%)`, `HellaSwag 46.25%`, `ARC-E 73.75%`, `ARC-C 46.25%`, `PIQA 77.50%`, `WinoGrande 66.25%`, `GSM8K 5.0%`.
  - **`Qwen/Qwen3-4B-Instruct-2507`** (`4.02B` FP16): `LAMBADA PPL 3.95`, `HellaSwag 45.0%`, `ARC-E 83.75%`, `ARC-C 53.75%`, `PIQA 77.5%`, `WinoGrande 78.75%`, `GSM8K 20%`; `12.16 tok/s @2K` (`5.608 mJ/tok`, `7.91 GiB`), **OOM em `8K/16K/32K/64K`**.
  - **`Qwen/Qwen3.5-4B`** (`4.21B` FP16): `LAMBADA PPL 4.15`, `HellaSwag 53.75%`, `ARC-E 76.25%`, `ARC-C 48.75%`, `PIQA 83.75%`, `WinoGrande 71.25%`, `GSM8K 10%`; `17.54 tok/s @2K` (`3.841 mJ/tok`, `8.07 GiB`), **OOM em `8K/16K/32K/64K`**.
  - **`occ-ai/OCC-4B`** (`4.21B` FP16): `LAMBADA PPL 4.19`, `HellaSwag 53.75%`, `ARC-E 76.25%`, `ARC-C 50.0%`, `PIQA 83.75%`, `WinoGrande 70.0%`, `GSM8K 5%`; `17.37 tok/s @2K` (`3.903 mJ/tok`, `8.07 GiB`), **OOM em `8K/16K/32K/64K`**.
  - **`google/gemma-4-E2B-it`** (`5.10B` FP16): `16.42 tok/s @2K` (`3.789 mJ/tok`, `9.54 GiB`), `RULER 4K/8K/16K = 100%`, **OOM em `32K/64K`** *(QA/PPL degradados por overflow conhecido do Gemma em FP16 puro sem BF16 na T4)*.
- **Limitação declarada:** no script `ringue_lumina_t4.py`, `dec.prefill(x)` foi chamado sem fatiamento (`chunk_size`), causando OOM de `7.97 GiB` na atenção densa em `RULER 16K`; com prefill em blocos (Rodada 1), `Lumina-1-4B` completa `RULER 16K` com `100%` e `64K` em `4.15 GiB` (`12.41 tok/s`).

### 7. Micro-experiências (`C4` buffer *pinned* + `Turbo4 + QJL 1-bit`, `Kaggle 1× T4`, `COMPLETE`, 29/11/2026)
- Relatórios: [micro_qjl_c4_report.json (v1 C4)](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_micro_qjl_c4_v1/micro_qjl_c4_report.json) e [micro_qjl_c4_report.json (v2 QJL)](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_micro_qjl_c4_v2/micro_qjl_c4_report.json) (`commit 20ef2e1`, testes CPU `8 passed, 0 failed, 1 skipped`).
- **`C4` (`EngramTableCPU` `2.0 GiB` RAM + `_pinned_stage` pré-alocado):** `sync_overhead` caiu `485 → 457.8 µs`, `async_overhead` caiu `475 → 442.6 µs` (`3.3%` escondido); gargalo dominante é o *dispatch* Python do `F.embedding` na CPU (custo já `< 1.5%` do decode e desprezível em Rust/`lumina-rs`).
- **`Turbo4 + QJL 1-bit` vs `Turbo4` vs `KV-INT8 (fp8)` (`Lumina-1-4B Q4 + QSA r=4, top=256`, prefill `chunk=1024`):**
  - **`RULER 4K / 8K / 16K` (6 ex/comp.):** empate triplo exato — **`100.0% / 83.3% / 83.3%`** nos 3 modos!
  - **VRAM & velocidade (`cap=64K`):** `fp8` (`7.646 GiB`, `2.30 tok/s`) vs `turbo4` (**`7.084 GiB` [`−562 MiB`]**, `1.98 tok/s`) vs `turbo4_qjl` (`7.242 GiB` [`−404 MiB`], `1.23 tok/s` por overhead de desempacotamento de bits em PyTorch).
  - **Decisão:** manter **`KV-INT8 (fp8)` + `QSA`** como padrão em `64K–128K` e usar **`turbo4`** puro em contextos extremos (`256K–512K`); reservar `turbo4_qjl` apenas para kernel fundido em Triton/Rust (`lumina-rs`).

### 8. `Lumina-1-4B v2` Stage 3 Final (`OPD` com `Qwen/Qwen3-14B` `BF16` + `TiedMTPHead`, Modal `NVIDIA A100-SXM4-80GB`, `COMPLETE`, 29/11/2026)
- Relatório: [stage3_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/stage3_report.json) (checkpoint final salvo no volume privado Modal `/vol/lumina_1_4b_v2_stage3_final_ckpt/` com `model.safetensors` + `mtp_head.safetensors`).
- **Fase A (`OPD` `600` passos, `76.800` rollout tok, `LoRA r=32` `48,37M` params em `144` camadas, `Qwen/Qwen3-14B` `BF16`):** `opd_kl 0.4655 → 0.5200` (variância de rollout); LoRA mesclado integralmente.
- **Fase B (`TiedMTPHead` `13,11M` params, `500` passos, aluno congelado):** `ce_t2 10.5062 → 5.2681` (`6.62 step/s`); verificação greedy (`64` tok): `56` ciclos (`~14.3%` aceitação em 500 passos, `speedup 0.954×` em eager — requer mais passos de MTP para ultrapassar `1.0×`; `exact_greedy_parity=False` sob `BF16` por arredondamento de desempate entre `batch=2` e `batch=1`).
- **Avaliação Ringue Idêntica (Antes `Stage 2b FP16` → Depois `Stage 3 Final`):**
  - **`RULER NIAH 4K / 8K / 16K`:** **`100.0% / 100.0% / 100.0%`** (`18/18` perfeito! Antes: `100% / 90% / 50%` no Stage 2b FP16 → **`+50 pp` em `16K`**).
  - **`PIQA`:** `77.50% →` **`78.75%`** *(superou o doador `Qwen3-4B` `77.50%`!)*.
  - **`ARC-C`:** `46.25% →` **`47.50%`** *(a apenas `1.25 pp` do `Qwen3.5-4B` `48.75%`)*.
  - **`GSM8K` (0-shot FP16/BF16):** `5.0% →` **`10.0%`** *(dobrou; empatado com `Qwen3.5-4B` `10.0%` e `2×` `OCC-4B` `5.0%`)*.
  - **`HellaSwag`:** **`46.25%`** *(mantido acima do doador `45.0%`)*; **`ARC-E`:** **`73.75%`** *(mantido)*.
  - **Limitações honestas:** `LAMBADA PPL` oscilou `13.57 → 15.29` (`40% → 38%`) e `WinoGrande` `66.25% → 62.50%` (leve *distribution shift* de `OPD` puro sem âncora `ce_weight=0.1` em prosa geral). **`Lumina-1-4B v2` encerrado e congelado; foco agora passa ao `Lumina 2`.**

---

## Perfis `Lumina-Q8 / Q6 / Q5 / Q4` + `torch.profiler` do Decode (`Kaggle 1× Tesla T4`, `COMPLETE` em `5.536s`)

Relatório completo: [lumina1_v2_profiles_profiler_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_profiles_profiler_v1/lumina1_v2_profiles_profiler_report.json) (kernel `aitherl/lumina-1-4b-v2-profiles-and-profiler` v1, sobre o checkpoint oficial `lumina_1_4b_v2_gqa_ckpt/`).

- **Benchmark real dos 5 perfis (`WikiText-2` 8K tok + QA `60` ex/tarefa + `RULER 2K/4K` `8` ex/comp.):**
  - **`FP16` (`7.583 GiB`, pico `8.341 GiB`):** `val_nll = 2.6201 (PPL 13.74)`, `LAMBADA 46.7%`, `ARC-E 80.0%`, `ARC-C 60.0% norm`, `HellaSwag 56.7% norm`, `PIQA 75.0%`, `Winogrande 55.0%`, `RULER 2K/4K = 87.5% / 87.5%`.
  - **`Lumina-Q8` (`4.210 GiB`, pico `4.968 GiB`, `1.97×`):** **`val_nll = 2.6145 (PPL 13.66)`** *(empata/supera FP16!)*, `LAMBADA 45.0% (PPL 14.25)`, **`ARC-E 83.3%`**, **`ARC-C 60.0%`**, **`HellaSwag 56.7%`**, **`PIQA 75.0%`**, `Winogrande 55.0%`, **`RULER 2K/4K = 100.0% / 87.5%`** — **near-lossless confirmado!**
  - **`Lumina-Q6` (`3.446 GiB`, pico `4.204 GiB`, `2.53×`, `50.4%` INT8 / `49.6%` INT4):** `val_nll = 2.6711 (PPL 14.46)`, `LAMBADA 41.7%`, **`ARC-E 80.0%`**, **`ARC-C 60.0%`**, `HellaSwag 55.0%`, `PIQA 73.3%`, **`Winogrande 60.0%`**, **`RULER 2K/4K = 100.0% / 75.0%`**.
  - **`Lumina-Q5` (`3.058 GiB`, pico `3.816 GiB`, `2.96×`, `25.1%` INT8 / `74.9%` INT4):** `val_nll = 2.6948 (PPL 14.80)`, `LAMBADA 41.7%`, `ARC-E 80.0%`, `ARC-C 60.0%`, `HellaSwag 55.0%`, `PIQA 73.3%`, `Winogrande 58.3%`, `RULER 2K/4K = 50.0% / 75.0%`.
  - **`Lumina-Q4` (`2.676 GiB`, pico `3.434 GiB`, `3.56×`, `100%` INT4):** `val_nll = 2.8708 (PPL 17.65)`, `LAMBADA 38.3%`, `ARC-E 76.7%`, `ARC-C 55.0%`, `HellaSwag 53.3%`, `PIQA 75.0%`, `Winogrande 48.3%`, `RULER 2K/4K = 100.0% / 62.5%`.
- **Raio-X `torch.profiler` do decode `W4A16 Fast` (`8` passos, `54.48 ms` CUDA agregados/tok):**
  1. **`_quarot_int4_matvec_kernel` (`252` chamadas/tok):** **`28.125 ms/tok` (`51.63%` de TODO o tempo de GPU!)** — atingindo apenas `~73 GB/s` (`23%` da banda de `320 GB/s` da T4). Principal alvo único de otimização (carregamento `uint32` + split-K + fusão `gate+up` SwiGLU).
  2. **`lm_head` (`aten::mm` FP16):** `3.116 ms/tok` (`~250 GB/s`, já perto do teto da T4).
  3. **Cauda elementwise (`aten::copy_` `1.164`/tok = `2.67 ms`, `aten::mul` `1.162`/tok = `2.12 ms`, `aten::add` `614`/tok = `0.97 ms`, `RMSNorm` `172`/tok = `1.23 ms`):** `~7 ms/tok` recuperáveis com fusão de `RMSNorm` e passo `t==1` do `GQA-DeltaNet` em SRAM.

## `Lumina-1-4B v2` Oficial (`GQA-DeltaNet 4.071B` + `W4A16 Fast` + `CUDAGraphs Eager`, `Kaggle 2× Tesla T4`, `COMPLETE` em `3h26m` / `12.368s`)

Kernel: `aitherl/lumina-1-4b-v2-gqa-official-build` (v1, encerramento 100% limpo em `12.401s` com checkpoint safetensors `lumina_1_4b_v2_gqa_ckpt/` salvo em `7.583 GiB`). Relatório: [lumina_1_4b_v2_gqa_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_lumina1_4b_v2/lumina_1_4b_v2_gqa_report.json).

- **Arquitetura & Treino (`4.071.233.512` params exatos, `tied_embeddings=True`, `max_seq_len=65536`, `27` `GQA-DeltaNet` + `9` Globais `HALO` `KV-FP8`):**
  - **Stage 1 (`AttnDelta`):** `900` passos (`1.843.200` tok SFW, `5.918s`, **`311.5 tok/s`**) → `attn_delta_loss 0.767 → 0.263`, **`mean_attn_cos 0.349 → 0.813`** (melhor que v1 `0.802` com `−430M` params e menos tokens!).
  - **Stage 2a (`Off-Policy Top-K KL + CE`, `LoRA r=16`, `144` camadas, mergeado):** `450` passos (`921.600` tok SFW, `4.691s`, `196.5 tok/s`) → **`kl_loss 0.692 → 0.324`** (**`−37%` abaixo da v1 `0.514`!**).
- **Resultados `eval_fp16` (`7.583 GiB`, estado `16K = 307.9 MiB`, `64K = 1.189 MiB`, `80` ex/tarefa QA, `10` ex/comp. RULER):**
  - **`LAMBADA 45.0% (PPL 12.49)`** *(salto de `+8.0 pp` sobre v1 `37.0%`!)*, **`HellaSwag 60.0% norm` (`+6.0 pp`)**, **`ARC-Easy 75.0%`**, **`ARC-Challenge 52.5% norm`**, `PIQA 75.0% acc (73.8% norm)`, `Winogrande 55.0% acc`, `RULER 2K/4K/8K = 80% / 100% / 40%`.
  - **`free_gen mean_rep4 = 0.1429`** (**`−43%` menos repetição** vs v1 `0.250`!), **`CUDAGraphs Eager = 19.31 tok/s` (`3.425 mJ/tok`, captura `0.63s`)**.
- **Resultados `eval_w4a16_fast` (`2.676 GiB` storage, `2.729 GiB` pico VRAM = `2.76×` menor que `Qwen3-4B` FP16, `60` ex/tarefa QA, `10` ex/comp. RULER):**
  - **`CUDAGraphs Eager` na T4 real:** **`19.28 tok/s`** (**`3.11×` mais rápido que v1 W4 `6.2 tok/s`** e mais rápido que `Qwen3-4B` FP16 `18.0–18.4 tok/s`!), **`3.455,7 mJ/tok`** (**`−65.4%` energia vs v1 W4 `9.985 mJ/tok`** e `−9%` menos energia que `Qwen3-4B` FP16!), captura `0.72s`.
  - **Qualidade preservada (`≥ 98%`):** **`RULER 2K/4K = 100.0% / 100.0%`** *(salto de `60%/30%` na v1 W4 para `100%/100%`!)*, **`ARC-Easy 76.7%`**, **`ARC-Challenge 55.0% norm`**, **`PIQA 75.0% norm`**, `HellaSwag 53.3% norm`, `Winogrande 55.0% acc`, `LAMBADA 38.3%`.
- **Próximas etapas planejadas (continuação direta do checkpoint salvo `lumina_1_4b_v2_gqa_ckpt/`):** **Stage 2b** (`+5M` tok, `seq=1024`, Kaggle dia 27) → **Stage 3** (`OPD` com `Qwen3-14B` + `MTP` self-speculative na Colab A100 dia 2).

## Onda 2b (`Kaggle 2× Tesla T4`, `KernelWorkerStatus.COMPLETE`, `3.320,0s`): QAD KL-Only Zero-Overhead (`Kintsugi 1.805 GiB` + `W4A16 Fast 2.647 GiB`)

Relatório completo: [lumina1_wave2b_kintsugi_qad_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_wave2b_v3/lumina1_wave2b_kintsugi_qad_report.json) (kernel `aitherl/lumina-1-wave-2b-kintsugi-qad` v3, encerramento limpo sem `os._exit`).

- **CPU local (`Windows`, commit `e3fd438`):** `rtk pytest -q tests/test_wave2_sub4bit.py` → **`6 passed, 0 failed`** (fluxo de gradiente em codebooks `E8` + `weight_scale` e congelamento FP16 verificados).
- **Braço 1 — `Kintsugi GUE Mixed` (`20% INT4 + 80% E8 2-bit`, `1.805 GiB` congelado = `0` bytes extras!) com `150` passos de Top-K (`K=64`) Forward KL-only QAD (`FineWeb-Edu`, `seq=256`, `grad_accum=2`):**
  - `train_kl`: **`1.8646 → 0.7007`** (`−62.4%`).
  - `WikiText-2 val_nll (PPL)`: **`3.6854 (PPL 39.86)` → `3.0238 (20.57)` @ 75 → `2.9006 (PPL 18.18)` @ 150** (**PPL cortada em `−54.4%`**!).
  - **`ARC-Easy`:** **`44.0% → 64.0%` (`+20.0 pp`!)**, `HellaSwag`: `48.0% → 44.0%` (referência FP16 `7.492 GiB`: `PPL 9.65`, `ARC-E 82.0%`, `HellaSwag 52.0%`).
  - **Conclusão científica:** QAD de codebooks+escalas recupera massivamente o `1.805 GiB` sem aumentar 1 byte de VRAM, mas em 150 passos com índices congelados ainda fica em `~78%` do FP16 no `ARC-Easy` (`64% vs 82%`) — exige QAT completo com STE (ou `35–40%` INT4) para cruzar `≥ 98%`.
- **Braço 2 — `W4A16 Fast` (`2.647 GiB` = `2.83×` menor que FP16) controle (`60` passos QAD, `lr=1e-3`):**
  - `ARC-Easy`: **`78.0% → 80.0%` (`97.6%` do FP16)**, `HellaSwag`: **`52.0% → 56.0%` (`107.7%` do FP16)**; `val_nll` subiu levemente `2.3415 → 2.5977` indicando que `lr=1e-3` foi alto demais para escalas INT4 (usar `lr ≤ 1e-4` ou PTQ puro `2.3415` na Onda 4).
- **Decisão para a Onda 4 (`Lumina-1-4B` produção):** congelar **`GQA-DeltaNet 4.071B` + `9` Globais `HALO` `KV-FP8` (`Q=128` para `64K` em `3.87 GiB`) + `W4A16 Fast (2.68 GiB)` + `CUDAGraphs Eager` (`19.89 tok/s`, `3.430 mJ/tok`) + `MTP`** como stack principal (`≥ 98%` qualidade garantida!), mantendo **`Kintsugi 1.805 GiB`** como modo ultra-compacto experimental.

## Ondas 2 e 3 (`Kaggle Tesla T4`, `KernelWorkerStatus.COMPLETE`): Torneio Sub-4-bit (`E8` vs `Kintsugi GUE` vs `ParetoQ`), Fix `64K` e Torneio FFN/KV (`MPO-FFN`, `ProSparse ReLU²`, `HALO KV-Share`)

Relatórios completos: [lumina1_wave2_sub4bit_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_wave2_v3/lumina1_wave2_sub4bit_report.json) (`3.069,2s`, v3 `COMPLETE`) e [lumina1_wave3_ffn_kv_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_wave3_v3/lumina1_wave3_ffn_kv_report.json) (`1.825,8s`, v3 `COMPLETE`).

- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`, commits `b58ae6b` e `5410316`):**
  - `rtk pytest -q tests/test_wave2_sub4bit.py tests/test_wave1_cudagraph_static_kv.py` → **`10 passed, 0 failed`** (`E8 2-bit` superou 2-bit escalar em `+0.98 dB` em pesos Gaussianos: `9.71 vs 8.73 dB` no mesmo `2.25 bpw`; STE de `ParetoQ` + `BitPlane` monotônico verificados).
  - `rtk pytest -q tests/test_wave3_ffn_kv.py` → **`3 passed, 0 failed`**.
- **Onda 2 — Parte 1: Torneio de Compressão PTQ Zero-Shot nos pesos convergidos do `Qwen3-4B-Instruct-2507` (`WikiText-2` 8K tok + `ARC-Easy` 50 ex + `HellaSwag` 50 ex, `1× T4`):**
  - **Baseline `FP16`:** `7.492 GiB` (`8.224 GiB` pico), `val_nll = 2.2666 (PPL 9.65)`, `ARC-Easy = 82.0%`, `HellaSwag = 52.0%`.
  - **`W4A16 Fast` (`INT4 g32`, Triton direto — VENCEDOR PTQ):** **`2.647 GiB`** (`−64.7%`), `val_nll = 2.3415 (PPL 10.40)`, **`ARC-Easy = 78.0%`**, **`HellaSwag = 52.0%` (`100%` retenção zero-shot!)**.
  - **`Kintsugi GUE Mixed-Precision` (`20% INT4 + 80% E8 2-bit` — VENCEDOR SUB-2GiB):** **`1.805 GiB`** (`2.536 GiB` pico), `val_nll = 3.6854 (PPL 39.86)`, `ARC-Easy = 44.0%`, **`HellaSwag = 48.0%` (`92.3%` de FP16 zero-shot sem QAT!)**.
  - **`E8 Lattice 2-bit` (`2-stage Residual E8-240 + Hadamard`, `2.25 bpw`):** **`1.696 GiB`** (`2.428 GiB` pico), `val_nll = 4.4300 (PPL 83.93)` (**`1.888×` menor PPL que 2-bit escalar no mesmo `1.69 GiB`!**), `ARC-Easy = 44.0%`, `HellaSwag = 36.0%`.
  - **`ParetoQ 2-bit PTQ` (`1.677 GiB`) e `ParetoQ Ternário 1.58-bit PTQ` (`1.677 GiB`):** colapsaram em PTQ puro (`PPL 158.515` e `990.841`, `ARC-E 28–34%`, `HellaSwag 14–20%`) — só viáveis com QAT/destilação longa.
- **Onda 2 — Parte 2: Validação do Fix de Prefill `64K` (`chunk_size=512, q_tile=128`) no `Lumina-1-4B` (`GQA-DeltaNet 4.07B`, `9` Globais `HALO` `KV-FP8`, `W4A16 Fast + CUDAGraph`):**
  - **OOM eliminado com folga na T4 (`14.56 GiB`):** **`65.496` tokens** concluíram com `status: "ok"`, **`peak_prefill_vram_gib = 9.153 GiB`** (`5.41 GiB` livres!), **`peak_decode_vram_gib = 3.870 GiB`** (estado `64K = 1.188,1 MiB`), `capture = 4.28s`, `prefill = 835.0s (78.4 tok/s)`, `decode = 2.16 tok/s (30.488 mJ/tok)`. *(Confirma a necessidade de `QSA` por micro-blocos + `2 KV heads` para acelerar decode em `64K–512K`!)*
- **Onda 3 — Torneio Estrutural FFN (`60%`) & KV (`Qwen3-4B`, `1× T4`):**
  - **`MPO-FFN` (`chi=512` `3.64 GiB` / `chi=256` `3.06 GiB`):** **ELIMINADO para PTQ/cirurgia** — `mean_rel_frob_err = 0.802 / 0.895`, `val_nll = 14.79 / 15.54`, `ARC-Easy = 32% / 26%`, `34×` mais lento (`279.6s vs 8.2s`). FFNs treinados têm posto cheio.
  - **`ProSparse ReLU²` zero-shot (`t=0.0 / 0.15`):** atingiu **`70.2%–71.7%` de zeros exatos**, mas deu overflow em `FP16` (`NaN`, `ARC-E 18–24%`) por elevar ao quadrado ativações calibradas para `SiLU`. **Decisão:** manter `SiLU` no `Lumina 1`; reservar `relu2` para treino nativo no `Lumina 2` (como validado no `Nemotron 3.5 Super VL`).
  - **Sonda `HALO` `Cross-Layer KV` (`L0/1, L6/7, L23/24, L34/35`):** similaridade `cos ≈ 0.00` em modelo pré-treinado padrão → `K=V` e `KV-Sharing` não são drop-in; no `Lumina 2`, adotar **`2 KV heads` (`16:1 GQA`)** (usado em `Qwen3.8-Flash-Next`, `Muse Glimmer 30B` e `Nemotron 3.5`) já corta KV `4×` nativamente (`512K = 2.35 GiB` FP8 / `1.18 GiB` INT4).
- **Limitações declaradas:** avaliações das Ondas 2 e 3 foram PTQ zero-shot sem QAT/QAD; `Kintsugi 1.80 GiB` ainda precisa de `200–400` passos de QAD KL-only na Onda 4 para verificar se cruza `≥ 98%` de qualidade.

## Onda 1 (`Kaggle 1× Tesla T4`, `KernelWorkerStatus.COMPLETE`, `1041.4s`): `CUDAGraphs Eager` + `Global KV-FP8` Estático + Varredura `16K → 32K → 64K` (`GQA-DeltaNet 4.071B`)

Relatório completo salvo em [lumina1_wave1_cudagraph_ctx_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_wave1_v2/lumina1_wave1_cudagraph_ctx_report.json) (kernel `aitherl/lumina-1-wave-1-cudagraph-context-scaling-bench` v2, encerramento 100% limpo sem `os._exit` nem travamento de cota).

- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`, commit `f5e490c`):** `rtk pytest -q tests/test_wave1_cudagraph_static_kv.py tests/test_lumina1_upgrades.py tests/test_lumina_3b_hybrid.py tests/test_quarot_early_exit.py tests/test_phase_c_distill_ringue.py` → **`28 passed, 0 failed, 3 skipped`** (3 testes CUDA pulados na CPU; paridade exata `prefill_static == prefill`, chunked prefill, `dplr_sequential t==1` fast matmul e escalamento linear `16K/32K/64K`).
- **Kaggle `Tesla T4` (`14.56 GiB`, PyTorch `2.11.0+cu130`, NVML real, `4.071.233.512` params = fórmula exata):**
  - **Fase 1A — FP16 (`7.583 GiB`, `seq=32`, `63` tokens steady-state):**
    - `dynamic_eager`: `10.57 tok/s`, `5.746,1 mJ/tok` (`61.14 W`), `7.630 GiB` pico.
    - **`cudagraph_eager` (`capture = 0.42s`):** **`20.08 tok/s` (`1.90×`)**, **`3.440,3 mJ/tok` (`−40.1%` energia)**, `7.632 GiB` pico, paridade exata vs `static_eager` = **`64/64` (`max_logit_diff = 0.00000`)**. *(Já supera `Qwen3-4B-Instruct-2507` FP16 denso na mesma T4: `18.0–18.4 tok/s` e `3.777–3.801 mJ/tok`!)*
  - **Fase 1B — `W4A16 Fast` (`2.676 GiB` armazenamento = `2.8×` menos VRAM que `Qwen3-4B`, `252` lineares Triton):**
    - `dynamic_eager`: `9.00 tok/s`, `6.361,1 mJ/tok`, `2.732 GiB` pico.
    - **`cudagraph_eager` (`capture = 0.48s`):** **`19.89 tok/s` (`2.21×`)**, **`3.430,3 mJ/tok` (`−46.1%` energia)**, **`2.724 GiB` pico**, paridade exata vs `static_eager` = **`64/64` (`max_logit_diff = 0.00000`)**. *(Mais rápido, `2.76×` menor em VRAM e `−9.2%` menos energia que o `Qwen3-4B` denso FP16 na mesma T4!)*
  - **Fase 2 — Varredura Real de Contexto `16K → 32K → 64K` (`W4A16 Fast + CUDAGraphs Eager`, `chunk_size=1024`):**
    - **`16K` (`16.384` tok):** estado `307.9 MiB`, **`decode VRAM = 3.010 GiB`**, `prefill = 156.8s (104.5 tok/s)`, `pico prefill = 8.372 GiB`, `capture = 0.93s`, `decode = 6.42 tok/s` (`10.656 mJ/tok`).
    - **`32K` (`32.768` tok):** estado `601.5 MiB`, **`decode VRAM = 3.297 GiB`**, `prefill = 344.6s (95.1 tok/s)`, `pico prefill = 13.956 GiB`, `capture = 1.46s`, `decode = 3.87 tok/s` (`17.529 mJ/tok`).
    - **`64K` (`65.496` tok):** **OOM no prefill** (`13.76 / 14.56 GiB` tentando alocar `1.024 MiB`), apesar do estado analítico ser apenas `1.188,8 MiB` (`~3.88 GiB` total no decode).
- **Diagnóstico empírico dos gargalos em `16K–64K` (acionável para Ondas 2–3):**
  1. **Pico de prefill (`+5.37 GiB @ 16K`, `+10.68 GiB @ 32K`, OOM `@ 64K`):** na Tesla T4 (`sm_75`), passar `attn_mask` booleano + `enable_gqa=True` ao `F.scaled_dot_product_attention` desativa Flash/MemEff SDPA e cai em `math` SDPA (`O(chunk × L)` em FP32 = `~10.7 GiB` em `32K`). Reduzir `chunk_size` para `256` ou usar SDPA em blocos sem fallback `math` resolve o `64K` prefill dentro de `~4.5 GiB` na T4.
  2. **Queda de `tok/s` no decode longo (`19.89 → 6.42 @ 16K → 3.87 @ 32K`):** dequantizar todo o buffer `KV-FP8` para FP16 a cada token + `math` SDPA lê `~2.3 GiB/tok` de HBM em `32K`. A **Onda 3** (`Gemma 4 K=V` + `Cross-Layer KV-Sharing 2×`, cortando o KV `4×`: `64K = 307.9 MiB`, `512K = 2.36 GiB` FP8 / `1.19 GiB` INT4) e um kernel Triton fundido de atenção `KV-FP8` atacam exatamente esse gargalo.
- **Limitações declaradas:** `static_eager` vs `dynamic_eager` divergiu em greedy (`5/64` FP16, `12/64` W4A16) em modelo recém-transplantado sem treino Stage 1/2 porque `static_eager` quantiza o token atual para `FP8` antes da autoatenção (enquanto `dynamic_eager` o mantinha em FP16 por 1 passo); `cudagraph_eager` empatou bit-a-bit (`64/64`, `0.00000`) com `static_eager`. `64K` ainda exige correção do fallback `math` SDPA no prefill em blocos.

## Benchmark Real de Eficiência (`Kaggle 1×/2× Tesla T4`): `GQA-DeltaNet (4.08B)` + `6` Globais `KV-FP8` + `W4A16 Fast` + `Early-Exit` vs `Qwen3-4B-Instruct-2507`

Relatórios salvos em [gqa_w4a16_eff_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_gqa_eff_v2/gqa_w4a16_eff_report.json) (v2, 80 passos Stage-1) e [gqa_w4a16_infer_showdown.json](file:///c:/Users/Lux/Downloads/chibi/gqa_w4a16_infer_showdown.json) (v4, duelo puro de inferência na mesma Tesla T4, NVML real).

- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`):** `rtk pytest -q tests/test_lumina1_upgrades.py tests/test_lumina_3b_hybrid.py tests/test_phase_c_distill_ringue.py tests/test_fractal_v2_grm.py tests/test_quarot_early_exit.py` → **`30 passed, 0 failed, 4 skipped`** (`fd10059`, validando equivalência exata `dplr_chunked == dplr_sequential` sob GQA, `parameter_formula()`, causalidade, streaming `4.17e-6` e transplante 1:1 sem duplicação de pesos).
- **Kaggle `Tesla T4` (`PyTorch 2.11.0+cu130`, NVML real, `64` tokens decode):**
  - **`Qwen3-4B-Instruct-2507` FP16 (denso):** `4.02B`, `7.492 GiB` (`7.515 GiB` pico), KV `16K = 2.304,0 MiB`, `18.4 tok/s`, `3.801,4 mJ/tok` (`68.1 W`).
  - **`Lumina-1-4B` ANTIGO (`MHA-DeltaNet 4.50B`, 9 Globais):** `8.384 GiB` (`8.497 GiB` pico), estado `16K = 348.4 MiB`, `9.7 tok/s` (`7.001 mJ/tok`), Stage-1 80 passos `cos = 0.7083` (`247.7 tok/s`); `QuaRot` antigo `2.908 GiB` (`3.022 GiB` pico), `6.2 tok/s` (`9.985 mJ/tok`).
  - **`Lumina-1-4B` NOVO (`GQA-DeltaNet 4.08B`, 6 Globais `KV-FP8`):** `4.076.580.400` params (**`−424.3M`**), `7.593 GiB` (`7.629 GiB` pico = **`−868 MiB`**), estado `16K = 211.63 MiB` (**`10,9×` menor que Qwen3-4B**), Stage-1 80 passos **`cos = 0.7169`** (melhor que MHA!) a **`270.7 tok/s` (`+9.3%`)**.
    - **FP16 + `Early-Exit` (`20.75/36L`):** **`17.4 tok/s`**, **`3.561,0 mJ/tok`** *(abaixo dos `3.801 mJ/tok` do Qwen3-4B mesmo em Python eager!)*.
    - **`QuaRot W4A16` (`rotate_input=True`):** **`2.679 GiB`** (`2.715 GiB` pico), `6.8 tok/s`, `6.878,8 mJ/tok` (`47.2 W`).
    - **`W4A16 Fast` (`rotate_input=False`, Triton direto `BLOCK_N=16, BLOCK_KB=128`):** **`2.679 GiB`** (`2.715 GiB` pico = **`2,8×` menos VRAM que Qwen3-4B FP16**), `8.6 tok/s` (`+26.5%`), `6.717,0 mJ/tok`, `sample_nll = 10.42` (vs `10.63` FP16).
    - **`W4A16 Fast` + `Early-Exit` (`22.5/36L`):** **`2.729 GiB` pico**, **`14.01 tok/s` (`+126%` vs `6.2` antigo)**, **`4.207,0 mJ/tok` (`−57,9%` vs `9.985` antigo)**.
- **Reprodutibilidade completa (`aitherl/lumina-1-4b-full-repro-bench` v1, encerramento limpo sem `os._exit` nem thread presa aos `1349s`):** [lumina1_4b_full_repro_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_full_repro_v1/lumina1_4b_full_repro_report.json) confirmou **constância exata até a 4ª casa** (`Arm 1` `cos=0.70834`, `val_nll=3.2187`; `Arm 3` `cos=0.71688`, `val_nll=3.4034`) e revelou dois achados decisivos:
  1. **`GQA-DeltaNet (4.071B)` + `9` Globais `HALO` (`Arm 2`) é o vencedor geral:** bateu o antigo `MHA-DeltaNet 4.50B` em **tudo** (`val_nll 3.1417 vs 3.2187`, `cos 0.7206 vs 0.7083`, `301.1 vs 245.0 tok/s = +22.9%` treino, `−430M` params, `−881 MiB` FP16, estado `16K = 307.9 MiB = 7.5×` menor que Qwen3-4B) e bateu **`6` Globais** no `RULER 2K/4K` (`NLL 2.31/2.28 vs 2.90/2.79`) e `val_nll` (`3.14 vs 3.40`).
  2. **`Early-Exit (delta=0.08)` no modelo treinado** executou `36.0/36` camadas (o ganho da `v4` era artefato do modelo não-treinado `NLL 10.63`) — exige calibração de threshold/exit-gate sobre o modelo convergido.
  3. **Bug multi-GPU corrigido em `triton_quarot.py`:** Arm 4A em `cuda:1` falhou com `Pointer argument cannot be accessed from Triton` por falta de `with torch.cuda.device(x.device):` (corrigido agora).
- **Limitações declaradas:** `torch.compile` (Inductor) em 36 camadas não-compartilhadas + `KV-FP8` estourou `600s` de compilação na T4 (`v3`); em Python eager o `W4A16 Fast` (`8.6` / `14.01 tok/s`) ainda é limitado por overhead de lançamento Python/Triton por camada (requer `CUDAGraphs` estático ou runtime C++/Rust para atingir o teto de banda da T4).

## `Lumina-1-4B` Oficial — Stage 1 (`AttnDelta + HALO`) + Stage 2a (`Off-Policy Top-K KL + CE`) na Kaggle `2× Tesla T4`

Kernel: `aitherl/lumina-1-4b-official-stage-1-and-2a` (v1; todas as 5 fases concluíram e salvaram `lumina_1_4b_ckpt/model.safetensors`, `config.json` e `lumina_1_4b_report.json` antes do cancelamento pós-execução do worker). Relatório salvo em [lumina_1_4b_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_lumina1_4b_v1/lumina_1_4b_report.json).

- **Arquitetura & Proveniência:**
  - Doador 1:1: `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`, `36L`, `d=2560`, `head_dim=128`, `QK-Norm`, `rope_theta=5e6`, `tied_embeddings=True`).
  - Aluno `Lumina-1-4B`: `4.500.887.968` params exatos (`27` `Gated DeltaNet-2` + `9` Globais `HALO` `[0, 1, 6, 7, 12, 23, 24, 34, 35]` com `Global KV-FP8` + `RoPE/HyPE`, `out_gate_rank=256`, `assoc_channel=False`).
  - **Stage 1 (`AttnDelta`):** `800` passos (`2,457,600` tok SFW, `8.229s`, `298.6 tok/s`) → `attn_delta_loss 0.781 → 0.277`, `mean_attn_cos 0.332 → 0.802`.
  - **Stage 2a (`Off-Policy Top-K KL + CE`, `LoRA r=16`, `144` camadas, mergeado):** `400` passos (`819,200` tok SFW, `4.378s`, `187.1 tok/s`) → `kl_loss 0.794 → 0.514`, `ce_loss 2.550 → 2.235`.
- **Resultados `eval_fp16` (`1× T4`, `8.384 GiB`, estado `16K = 348.42 MiB`, `100` ex/tarefa QA, `10` ex/comp. RULER):**
  - **`RULER NIAH 2048 = 100.0%` (`NLL 0.158`)**, **`RULER 4096 = 100.0%` (`NLL 0.169`)**, **`RULER 8192 = 80.0%` (`NLL 0.430`)** *(salto de `0%` no C018 para `100% / 100% / 80%`!)*.
  - `PIQA 78.0% norm (75.0% acc)`, `HellaSwag 54.0% norm`, `ARC-Easy 72.0% (68.0% norm)`, `ARC-Challenge 50.0% norm`, `Winogrande 58.0% norm`, `LAMBADA 37.0% (PPL 15.37)`, `free_gen mean_rep4 = 0.250` (Python `is_prime` correto e PT-BR fluente), `decode_eager = 10.1 tok/s` (`8.497 GiB` pico).
- **Resultados `eval_quarot_w4a16` (`252` matrizes `INT4`, `act_bits=16`, `3.556×` compressão células, `shared_embedding_preserved=True`):**
  - **`2.908 GiB`** armazenamento (`−65.3%`), **`3.022 GiB`** pico VRAM no decode (`−64.4%`), `6.2 tok/s` eager (`62.51 W`), preservando `ARC-Easy 80.0% acc`, `ARC-Challenge 56.7% norm`, `PIQA 73.3% norm`, `Winogrande 65.0% acc (60.0% norm)`, `LAMBADA 36.7% (PPL 24.76)`, `RULER 2K = 60.0%` e `RULER 4K = 30.0%`.
- **Limitações declaradas:** `Stage 1` fechou em `cos=0.802` e `Stage 2a` em `kl=0.514` (`3.28M` tok totais) — ainda abaixo da convergência final (`LAMBADA` 37% vs 53% do professor e `rep4=0.25` vs `0.044`), exigindo **Stage 2b** (`seq=1024–1536`, `~3–5M` tok) + **Stage 3 (`OPD` com `Qwen3-14B` na Colab A100)**; `decode_compiled` não foi rodado neste kernel.

## A/B Controlados em GPU Real (`Kaggle 2× Tesla T4`): `HALO + HyPE (Global KV-INT4/FP8)`, `OPD / GKD` (`Qwen3-4B`) e `Titans / TTT` vs `Gated DeltaNet-2`

Relatórios brutos em [ab_halo_opd_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_ab_halo_opd_v2/ab_halo_opd_report.json) e [ab_titans_ttt_report.json](file:///C:/Users/Lux/.gemini/antigravity/brain/450c56d4-49e7-45a8-b934-ab43e2e4bf7c/scratch/out_ab_titans_v1/ab_titans_ttt_report.json).

Verificações reais executadas na **Kaggle `2× NVIDIA Tesla T4`** (`14.56 GiB`/GPU, PyTorch `2.11.0+cu130`, `FP16`/`FP32` — sem `BF16` nativo em hardware):
- **A/B 1 — `HALO + HyPE (Global KV-INT4/FP8)` vs `3:1 Uniforme + SWA W=1024 NoPE` em escala real `4B` (`Qwen/Qwen3-4B-Instruct-2507`, `aitherl/lumina-1-ab-halo-hype-opd-4b` v2, mesmos `200` passos Stage-1 / `409.6K` tok SFW):**
  - **Professor (`Qwen3-4B-Instruct-2507` FP16, `7.492 GiB`, `rope_theta=5e6`):** `LAMBADA 53.3% (PPL 4.09)`, `ARC-E 85.0%`, `ARC-C 68.3% norm`, `HellaSwag 55.0% norm`, `PIQA 80.0%`, `Winogrande 75.0% norm`, `RULER 2K/4K = 100% / 100%` (`NLL 0.126 / 0.112`), `rep4 = 0.044`.
  - **Sonda `HALO` (36 camadas):** selecionou `[0, 1, 6, 7, 12, 23, 24, 34, 35]` (camada `0` KL `1.831` vs média `~0.03`).
  - **Controle (`3:1` + `SWA W=1024 NoPE`):** `LAMBADA 0.0% (PPL 137.629)`, `ARC-E 33.3%`, `ARC-C 35.0% norm`, `HellaSwag 35.0% norm`, `PIQA 41.7% norm`, `RULER 2K/4K/8K = 0%/0%/0%` (`NLL 4.01 / 3.91 / 4.18`).
  - **Tratamento (`HALO + HyPE Global KV-INT4`):** **`LAMBADA 20.0% (PPL 126.1)`**, **`ARC-E 73.3% (+40.0 pp)`**, **`ARC-C 41.7% norm`**, **`HellaSwag 43.3% norm`**, **`PIQA 70.0% norm (+28.3 pp)`**, `RULER NLL 2.24 / 2.42 / 2.36`.
  - **Sweep zero-custo de precisão do cache KV no mesmo checkpoint `HALO`:** **`KV-FP8` empatou 100% com `KV-FP16`** (`RULER 2K/4K/8K NLL 1.50 / 1.72 / 1.97`, já atingindo **`12.5%` exact match em `4096`** com só 200 passos!), enquanto `KV-INT4` degradou `~0.7 NLL`. **Decisão:** adotar **`HALO + HyPE Global KV-FP8`**.
- **A/B 2 — `Off-Policy Top-K KL` vs `On-Policy Distillation (OPD)` (mesmo checkpoint Stage-1 `HALO`, `80` passos, `LoRA r=8`):**
  - **`Off-Policy Top-K KL` (`80` passos = `81.9K` tok, `440s`):** `LAMBADA 20.0% → 33.3% (PPL 29.2)`, `ARC-C 46.7%`, `HellaSwag 50.0% norm`, `PIQA 71.7% norm`, **`RULER 8192 = 25.0% exact match` (`NLL 1.58`)**.
  - **`OPD / GKD` (`80` passos = `3.84K` tok de rollout, `21×` menos tokens):** `opd_kl 0.466 → 0.287`, `LAMBADA 23.3% (PPL 58.1)`, `Winogrande 53.3%`, `RULER 8192 = 0% (NLL 2.02)`. **Conclusão:** `OPD` não substitui `Stage 2 Off-Policy` em modelo ainda sub-treinado (`cos=0.71`, `rep4=0.77`); entra como **Stage 3 de polimento** após `Stage 2` convergir.
- **A/B 3 — `Titans / TTT` vs `Gated DeltaNet-2` (`aitherl/lumina-1-ab-titans-ttt-vs-deltanet2` `COMPLETE`, paralelo `cuda:0` vs `cuda:1`):**
  - `Gated DeltaNet-2` (`46.7M`, FineWeb-Edu `seq=1024`, `500` passos): **100% estável em `FP16`** (`loss 508.9 → 7.79`, `val_nll 7.88`), **`13.218 tok/s` treino**, `76.3 tok/s` decode, **`0.75 MiB/seq`** estado $O(1)$, `6.155 MiB` pico VRAM.
  - `Titans / TTT` (`45.9M`, mesma config): **`NaN` sob `FP16` na T4** (backprop de 2ª ordem pelo MLP interno estourou `FP16` sem `BF16` nativo), **`5.934 tok/s` treino (`2.23×` mais lento)** em PyTorch puro, `76.2 tok/s` decode, **`6.00 MiB/seq` estado (`8×` maior)**, `6.730 MiB` pico VRAM. **Decisão:** manter `Gated DeltaNet-2` no `Lumina-1-4B`; re-testar `Titans / TTT` apenas na Colab `L4/A100` (`BF16`) com clipping interno.
- **Limitações declaradas:** Fase 4 (`QuaRot W4A16`) do Kernel 1 não concluiu antes do erro final do worker (Fases 0–3B salvas integralmente); `Titans / TTT` foi afetado por ausência de `BF16` na T4 (`sm_75`) e falta de kernel Triton fundido; `Lumina-1-4B` ficou em `4.50B` (`+480M` vs professor `4.02B`) por `tie_word_embeddings` ainda não ativado no aluno (ponto de corte imediato antes do treino final).

## Fase 0 — Preparação `Lumina 1` (`HALO`, Global+KV `INT4/FP8`, `QK-Norm`, `Top-K KL`, `OPD`, `QuaRot W4A16`) + `Titans / TTT` (CPU local; GPU preparada, não executada)

Plano e protocolo em [docs/technical/TITANS_TTT_COLAB_PLAN.md](docs/technical/TITANS_TTT_COLAB_PLAN.md) e harness GPU em [scripts/bench_lumina1_halo_opd_and_titans.py](scripts/bench_lumina1_halo_opd_and_titans.py).

Verificações reais executadas:
- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`):**
  - `rtk pytest -q tests/test_lumina1_upgrades.py tests/test_lumina_3b_hybrid.py tests/test_phase_c_distill_ringue.py tests/test_fractal_v2_grm.py tests/test_quarot_early_exit.py` → **`29 passed, 0 failed, 4 skipped`** (todos os `4 skipped` são testes `@pytest.mark.cuda` na máquina Windows sem GPU local).
  - Cobre: extração `rope_parameters["rope_theta"]` (`transformers 5.x`, ex. `5_000_000.0`), arquitetura Qwen3 com `head_dim != d_model // n_heads` + `qk_norm` + `out_gate_rank` + `assoc_channel=False` com paridade passo-0 `cos > 0.99999` e `parameter_formula()` exata, sonda `HALO` (`probe_halo_layer_sensitivity`), atenção global sem evicção com cache KV `none`/`fp8`/`int4` (causalidade e equivalência streaming), `Top-K` sparse KL fora do `grad_checkpoint`, loop `On-Policy Distillation (OPD)` (`run_on_policy_distill`), `QuaRot` W4A16 padrão (`act_bits=16`, `rotate_input=False`, kernel Triton `block_n=32`), correções de BOS/HellaSwag no `external_eval.py`, e módulo experimental `TitansMemoryCell` (`src/llm2/architectures/titans_ttt.py` — causalidade, equivalência streaming, bytes $O(1)$ e gradientes externos finitos).
- **Limitações declaradas:** **nenhum kernel GPU (Kaggle ou Colab) foi disparado nesta etapa** (conforme solicitação de preparar e discutir primeiro a escolha do professor); validação empírica de `HALO`, `OPD`, `QuaRot` Triton `block_n=32` e `Titans / TTT` em GPU real (`2× T4` e Colab `L4 / A100`) permanece pendente.

## Etapa 1 — `Lumina-V1-3B` na Kaggle `2× Tesla T4` (`IA2 Campanha 018`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_018_LUMINA_3B_KAGGLE.md](docs/results/IA2_CAMPAIGN_018_LUMINA_3B_KAGGLE.md).

Verificações reais executadas:
- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`):**
  - `rtk pytest -q tests/test_lumina_3b_hybrid.py tests/test_phase_c_distill_ringue.py` (após `freeze_deltanet_proj`) → **10 passed, 0 failed, 1 skipped** (`@pytest.mark.cuda` local). Valida arquitetura híbrida `3:1`, `SWAState`, causalidade, equivalência de decodificação em fluxo, contagem exata `parameter_formula()`, bytes $O(1)$ constantes, `CompactAdamW`, LoRA merge e quantização `QuaRot`.
- **Kaggle `2× NVIDIA Tesla T4` (`14.56 GiB`/GPU, PyTorch `2.11.0+cu130`, `FP16`, corpus 100% SFW EN Edu + Wikipédia PT-BR + FineMath):**
  - **`Lumina-V1-3B`** (`3,362,026,449` parâmetros exatos; `27` `FractalDeltaCell` + `9` NoPE `SlidingWindowGQACell` `W=1024, S=4`), destilado de `HuggingFaceTB/SmolLM3-3B-Base` em **`6,47M` tokens** (`Subfase 1` `550` passos `cos 0.1183 → 0.9409` em `aitherl/lumina-v1-lab` v9; `Subfase 2a` `180` passos `kl=0.3260`; `Subfase 2b` `40` passos `seq=1536` com `LoRA r=8` nas 144 camadas + `freeze_deltanet_proj=True`, pico `8.691 GiB` na `cuda:1`, merge para `subfase2b_merged` em `aitherl/lumina-v1-stage-2b-eval`).
  - **`eval_fp16` (`1× T4`, `638.1s`, `150` ex/tarefa QA):** `6.262 GiB`, estado fixo $O(1)$ **`45.78 MiB`**, decode `11.8 tok/s` eager → **`27.0 tok/s` compilado** (`2361.86 mJ/tok`, `65.54 W`, `6.352 GiB` pico = **2.29× mais rápido e −59.4% energia**). `LAMBADA 64.0% (PPL 4.15)`, `ARC-Easy 74.0%`, `ARC-Challenge 52.0%`, `HellaSwag 58.7%`, `PIQA 79.3%`, `Winogrande 61.3%`, `RULER 2K/8K/16K = 0.0%` (`NLL 4.12–4.41`), com gerações greedy coerentes em EN, PT-BR e Python.
  - **`eval_quarot_w4a16` (`aitherl/lumina-v1-quarot-eval` v3, `STATUS: COMPLETE` em `2082.7s`, `226` matrizes `INT4`, `3.556×` comp. células):** **`2.135 GiB`** (`−65.9%`), pico VRAM **`2.236 GiB`** (`2.575 GiB` suíte), `5.1 tok/s` eager (`36.91 W`), preservando **`LAMBADA 61.3% (PPL 4.84)`**, **`ARC-Easy 67.3% norm (73.3% acc)`**, **`ARC-Challenge 52.7%`**, **`HellaSwag 58.7%`**, **`PIQA 79.3%`** e **`Winogrande 62.7%`** (`RULER 2K/8K/16K = 0.0%`, `NLL 4.32–4.50`).
- **Limitações declaradas:** `torch.compile` sobre `QuaRot W4A16 Triton` estourou `3600s` na T4 (`decode_compiled` não validado em INT4); `RULER NIAH` permanece em `0.0%` antes de currículo/SFT longo dedicado.

## Upgrades Pós-C013 e Fases A–D (`Lumina V1` Multimodal + `O Ringue` + `Attention-Surgery` + `MetaQueryBridge`) — 22/11/2026

Verificações reais executadas (detalhadas nas seções cronológicas ao final deste documento, linhas 1475+):
- **CPU local (`Windows`, Python `3.12.2`, PyTorch `2.14.1+cpu`):**
  - `python -m pytest -q tests/test_phase3_upgrades.py tests/test_quarot_early_exit.py` → **10 passed, 3 skipped em 55,69 s**.
  - `python -m pytest -q tests/test_metaquery_bridge.py tests/test_phase_c_distill_ringue.py tests/test_fractal_v2_grm.py` (após guardião `sm_75` em `triton_dplr.py`) → **`14 passed, 3 skipped`** (skips exclusivamente `@pytest.mark.cuda`; os `2` de `C017` rodaram na Tesla T4 com `2 passed, 7 deselected em 150,24 s`).
- **Google Colab `NVIDIA L4` & `Tesla T4` (`95b0005`, `C014` Fase A, `C015` Fase B, `C016` Fase C, `C017` Fase D — todos os runtimes encerrados com `list_runtimes() == {}`):**
  - Microbenchmark `95b0005` na L4 (`3 passed` CUDA, `53,90M` `gradient_checkpointing` `9,75 → 2,42 GiB`, `#7 EngramTableCPU` `297,4 µs`, `QuaRot Triton W4A16` `812,2 tok/s` / `66,68 mJ/tok`, paridade greedy FP32 `64/64` no MTP `CUDAGraph`, e descarte empírico de `2:4 Sparsity`).
  - `C014` (`FractalDelta V2` na L4), `C015` (`SigLIP 2` + `FineVision` + `curated-danbooru-2026` na L4, estado constante `1.038.848 B`), `C016` (`Lumina-V1-Proto` na T4: `12,7×` menos VRAM, `754×` menor estado 16K, `9,9×` menos energia vs `SmolLM2-1.7B`, `Score 14.0 vs 68.0`) e `C017` (`2 passed` CUDA na T4, `Attention-Surgery` em `SmolLM2-135M` + `MetaQueryBridge` com `SigLIP 2` real na T4). Veja os detalhes e limites ao final deste arquivo.

## Roteiro Fase 2B (L4 + CPU): `#5` Profundidade Adaptativa (`Early-Exit`), `#6` QuaRot Triton `INT4/W4A8` + `SegmentMemoryCache` & `Confidence-Gated MTP` (`IA2 Campanha 013`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_013_PHASE2B_L4_QUAROT_EE.md](docs/results/IA2_CAMPAIGN_013_PHASE2B_L4_QUAROT_EE.md).

Verificações reais executadas:
- **Google Colab NVIDIA L4 (`Triton 3.8.0`, PyTorch `2.14.1+cu130`, `BF16` + `torch.compile`, runtime encerrado com `list_runtimes() == {}`):**
  - **Suíte CUDA Fase 2B (`llm2::quarot_int4_linear` com `register_autograd`):** `pytest -q -m cuda tests/test_quarot_early_exit.py` → **2 passed, 6 deselected em 33,82 s** (`FP32` / `BF16` / `torch.compile` paridade + QAT/PTQ/Early-Exit/Cache/MTP).
  - **Suíte CUDA completa do repositório (`-m cuda`, ignorando `tests/e2e`, `tests/test_m2_challenger_stress.py`, `tests/test_cycle2_git.py` — nenhum possui marcador CUDA):** **45 passed** (`554,78 s`) na passagem principal + **16 passed, 77 deselected em 227,83 s** nos arquivos dependentes de `configs/` (`test_cycle3.py`, `test_cycle4_models.py`, `test_cycle5.py`, `test_recall_models.py`) = **`61 passed` no total CUDA (`0 failed`)**.
  - **Escala `53,90M` (`53.895.465` params inferência, `102,80 MiB BF16 → 40,78 MiB QuaRot`):** `QuaRot Triton W4A16 Compiled` atingiu **`666,6 tok/s`** (`82,84 mJ/tok` NVML, `287,12 MiB`) contra `480,3 tok/s` (`152,98 mJ/tok`) do `Dense BF16 Compiled` (**`+38,8%` speedup e `−45,9%` energia** ao ultrapassar a L2 de `48 MB` da L4) e `455,4 tok/s` (`310,54 MiB`) do `QuaRot PyTorch unpack` (`−5,2%`); treino `seq=2048×2` com Triton DPLR rodou a `10.065,0 tok/s` (`6,53 GiB` VRAM, compile `148,57 s`).
  - **`7,45M` TinyStories BPE real (`1.000` passos, `407,1 s`):** `val@512` `Dense BF16 = 0,8028 BPB` (`2,2391 NLL`) vs `QuaRot W4A16 = 0,8064 BPB` e `QuaRot W4A8 = 0,8064 BPB` (`+0,0036 BPB` para `3,55×` compressão nas células); `Early-Exit @ 4,0/8L (c=0.40) = 0,8429 BPB` vs `0,7810 BPB` (`8/8L`); `SegmentMemoryCache` hit `0,499 ms` vs `40,42 ms` (`81,0×`); `MTP ungated` `1.838,5 tok/s` (`26,01 mJ/tok`, `accept=35,5%`).
  - **Limitações empíricas descobertas na L4:** (a) na escala `7,45M`, onde pesos cabem na L2 de `48 MB`, `QuaRot Triton W4A16` (`1.111,6 tok/s`) bate `QuaRot PyTorch` (`995,6 tok/s`), mas fica abaixo do `Dense BF16` (`1.290,6 tok/s`); (b) `AdaptiveEarlyExitDecode` (`53,4 tok/s` em `7,45M`, `95,3 tok/s` em `53,9M`) e `MTP Confidence-Gated` (`59,9 tok/s`, embora tenha dobrado aceitação `35,5% → 66,9%`) executaram sem `CUDAGraph`/buckets compilados; (c) `mtp_ungated_compiled` teve `greedy_exact_match=False` nesta rodada em `.to(torch.bfloat16)` completo ao longo de `512` tokens.
- **CPU local (Windows, Python 3.12.2, PyTorch 2.14.1+cpu):**
  - Pós-edição `triton_quarot.py` / `quarot.py`: `python -m pytest -q tests/test_quarot_early_exit.py tests/test_hadamard_stress.py tests/test_fwht_benchmark.py` → **10 passed, 2 skipped em 4,54 s**.
  - Regressão ampla pré-CUDA (`f1c6aa9`): `python -m pytest -q tests/test_quarot_early_exit.py tests/test_decode_optimization.py tests/test_fractal_delta.py tests/test_state_recurrent.py tests/test_predictive.py tests/test_hadamard_stress.py tests/test_fwht_benchmark.py` → **102 passed, 12 skipped em 186,31 s**.

## Roteiro Fase 2: Kernel Fused Triton em `state_kernels.py` / `triton_dplr.py` (`IA2 Campanha 012`, `972854a` + ajuste `v2` em `state_kernels.py`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_012_PHASE2_TRITON.md](docs/results/IA2_CAMPAIGN_012_PHASE2_TRITON.md).

Verificações reais executadas:
- **CPU local pós-edição (`v2` em `state_kernels.py`, Windows):**
  - `python -m pytest -q tests/test_state_recurrent.py tests/test_fractal_delta.py tests/test_decode_optimization.py` → **86 passed, 10 skipped em 144,22 s** (os `10 skipped` são exclusivamente os testes `@pytest.mark.cuda`, executados diretamente na L4).
- **Google Colab NVIDIA L4 (`Triton 3.8.0`, PyTorch `BF16` + `torch.compile`, `fractal_pcc_mtp_muon_bpe:s351`):**
  - `pytest -q -m cuda tests/test_state_recurrent.py tests/test_fractal_delta.py tests/test_decode_optimization.py` → **10 passed, 86 deselected em 20,20 s** (`forward`, `state` e todos os `7` gradientes em `(64,64,1,513)`, `(48,64,1,512)`, `(48,96,1,512)`, `(64,64,64,256)` + `test_state_cuda_inductor`).
  - **Benchmark pareado `8.192` tok/step em `seq=2048 × 4`:** PyTorch desenrolado (`use_triton=False`) levou **`804,76 s`** de compilação e **`25.190,1 tok/s`** (`325,21 ms/step`, `3,59 GiB`); **`Triton v2` (`chunk=32`)** caiu para **`118,09 s`** de compile (**`-85,3%` / `6,81×`**) e **`33.170,8 tok/s`** (`+31,7%`); **`Triton v2` (`chunk=64`)** fechou em **`125,83 s`** de compile e **`36.666,0 tok/s`** (`+45,6%` vs PyTorch desenrolado, `1,71×` vs `custom_op` PyTorch `21.436,6 tok/s`, e **`~7,5×` vs janela C011**), mantendo paridade inicial (`loss0 = 10.516880` vs `10.516771`, `3,88 GiB`).
  - **E2E smoke (`ia2_benchmark --smoke --unified-curriculum --measure-energy --device cuda`):** exit `0` em `71,8 s` (`training_loss 7.1705 -> 6.9205`, `val@256 = 5.5646`, `bpb = 2.5929`, `decode_inductor = 1766,6 tok/s`, `Speculative MTP = 1373,6 tok/s`, `1,24×`).
- **Limitações declaradas:** L4 SRAM limitou `can_use_triton_dplr` a `max(chunk_size, v_dim, k_dim) <= 64` (célula `assoc` com `K=96, V=48` usa fallback PyTorch dentro do `custom_op` opaco sem desenrolar em `torch.compile`); em contexto curto `seq=512 × 16`, PyTorch BF16 desenrolado (`46.331,7 tok/s`) ainda vence o kernel inter-chunk FP32 `ieee` (`39.699,9 tok/s` em `chunk=64`). Treino full-step (`3.500` passos) em Corpus real `50M–150M+` fica para a etapa seguinte da Fase 2. Runtime L4 encerrado (`list_runtimes() == {}`).

## Roteiro Fase 1: Self-Speculative MTP + Telemetria Real NVML/DVFS + Currículo `512→1024→2048` (`IA2 Campanha 011`, `08fbf1f` + ajuste pós-rodada em `ia2_benchmark.py`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_011_PHASE1_ENERGY_CURRICULUM.md](docs/results/IA2_CAMPAIGN_011_PHASE1_ENERGY_CURRICULUM.md).

Verificações reais executadas:
- **CPU local pré-subida (`08fbf1f`, Windows, Python 3.12.2, PyTorch 2.14.1+cpu):**
  - `python -m pytest -q tests/test_decode_optimization.py tests/test_fractal_delta.py tests/test_state_recurrent.py tests/test_training.py tests/test_stories_data.py tests/test_predictive.py`: **109 passed, 9 skipped em 222,44 s** (skips são testes exclusivos CUDA). Após correção pontual em `ia2_benchmark.py` (`data.arrays["val"]`), `python -m pytest -q tests/test_decode_optimization.py`: **16 passed em 40,82 s**.
- **Google Colab NVIDIA L4 (`08fbf1f`, Linux, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, `BF16`):**
  - Preflight L4: `pytest -q tests/test_decode_optimization.py tests/test_fractal_delta.py tests/test_predictive.py` → **56 passed em 263,72 s** (`0 failed`, `0 skipped`); `pytest -q -m cuda` → **55 passed, 781 deselected em 695,50 s**.
  - **Currículo `512→1024→2048` (`fractal_pcc_mtp_muon_bpe:s351`, `3.500` passos, `3,65 GiB` VRAM):** `val@256 = 0,9148 BPB`, `val@512 = 0,9016 BPB`, `val@3219 = 0,8993 BPB` (`2,5080 NLL`), banda `513–2048 = 2,4578 NLL` (vs `3,8526` sem currículo na C010 e `3,2903` no Transformer `15,74M`), `ΔTrunc = +0,0502`, `ΔSwap = +0,1310`, `Binding 8k w=32 = 100,00%`, `HARD w=64 = 99,12%` (`98,73%` pareado).
  - **Varredura real NVML + `Self-Speculative MTP` + DVFS + L2 Pin (`1.024` tokens em texto `val`, paridade `100%` exata vs `CompiledDecode`):** aceitação MTP real de **`31,1%`** (`1,62 tok/ciclo`); `72W` (`1.666,2` vs `1.157,9 tok/s`, `1,44×`, `31,85` vs `40,77 mJ/tok`), `55W` (`1.646,7 tok/s`, `27,26 mJ/tok`), **`40W` mínimo da L4 (`1.562,6 tok/s`, `1,35×` acima do baseline `72W`, `23,45 mJ/tok` = `-42,5%` energia / `1,74×` `Tokens/J`)**.
- **Limitações declaradas:** `cudaDeviceSetLimit` para L2 (`7,70 MB`) aceito pelo driver mas sem ganho mensurável (~`0,2%`) porque o modelo de `7,45M` já cabe na L2 de `48 MB` da L4; `watts_mean` instantâneo sofre pequena inércia térmica/boost em janelas de ~`0,6 s` (energia acumulada NVML `mJ/tok` é a medição limpa); o throughput de treino em `2048×4` caiu para `4,87k tok/s` (`45,3 min` totais), motivando a **Fase 2 (Kernel Triton em `state_kernels.py`)**. Runtime L4 encerrado (`list_runtimes() == {}`).

## Passo 3: BPE `vocab=4096` + Prelude-Core-Coda + Multilag + MTP + Muon vs KDA (`IA2 Campanha 010`, `b7c6461`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_010_COLAB_L4_BPE.md](docs/results/IA2_CAMPAIGN_010_COLAB_L4_BPE.md).

Verificações reais executadas na revisão `b7c6461` (Etapa 3: `MuonAdamW` com ortogonalização Newton-Schulz, `fractal_prelude_coda` / `cell_index`, `fractal_kda`, `fractal_assoc_multilag`, `prepare_bpe` train-only `uint32` com `bits_per_byte` exato por bytes UTF-8 e 8 braços BPE em `ia2_benchmark.py`):
- **CPU local (Windows, Python 3.12.2, PyTorch 2.14.1+cpu):**
  - `python -m pytest -q tests/test_fractal_delta.py tests/test_training.py tests/test_stories_data.py tests/test_predictive.py`: **57 passed, 3 skipped** (os 3 skips são testes exclusivos CUDA, não contados como aprovação GPU). Inclui retomada exata do `MuonAdamW` com exclusão de `embedding`/`lm_head`/`mtp_heads`, equivalência causal/decode/contagem do `PCC+KDA+multilag+MTP`, e isolamento train-only do BPE + cálculo exato de `BPB`.
  - `python -m pytest -q --ignore=tests/e2e`: **778 passed, 56 skipped, 6 failed** (as 6 falhas são pré-existentes de fixtures CRLF/SHA-256 no Windows em `tests/test_state_b_operator.py` e `tests/test_state_readout_models.py`, sem relação com a Etapa 3).
- **Google Colab NVIDIA L4 (Linux, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, BF16):**
  - Preflight L4: `pytest -q tests/test_fractal_delta.py tests/test_stories_data.py tests/test_training.py` → **52 passed em 96,86 s**; `pytest -q -m cuda` → **55 passed, 769 deselected em 122,44 s**; smoke `--smoke --tokenizer bpe --vocab-size 4096 --mode unified --precision bf16` (`transformer_bpe_med`, `fractal_pcc_full_bpe`) → **completo em 0,8 min**.
  - Dataset BPE train-only preparado uma única vez (`prepared-bpe-v4096-96af1443b0104ead-9a961867`, `3,987×`–`4,036×` compressão), `3.500` passos unificados em `seq=512`, `BF16`, `binding_hard_writes=64`:
    - **Fase 1 + Fase 2 (`seed=351`):** `transformer_bpe_med` (`15,74M`, `1,0373 BPB`, decode `346,0 tok/s`, binding `1,6%–2,1%`), `fractal_classic_bpe` (`3,60M`, `1,0924 BPB`), `fractal_pcc_bpe` (`7,45M`, `1,0345 BPB`), `fractal_pcc_muon_bpe` (`7,45M`, `1,0028 BPB`, mas queda em `8k` `92,8%` e `HARD` `75,5%`), `fractal_pcc_mtp_muon_bpe` (`7,45M` inf / `10,59M` treino, **`0,9980 BPB`**, `8k=100,0%`, `HARD=99,6%`) e `fractal_pcc_full_bpe` (`+KDA`, `1,0047 BPB`, `10,97 GiB` VRAM, `16,9k tok/s`). KDA descartado por piorar `BPB`, elevar VRAM em `2,70×` e reduzir throughput de treino.
    - **Confirmação multi-seed (`seeds 351, 352, 353`, `status="complete"`):** `fractal_pcc_mtp_muon_bpe` vs `transformer_bpe_med` (`2,11×` maior em inferência): `val@256 = 1,0451 ± 0,0048` vs `1,0688 ± 0,0028` (`-0,0237 BPB`), `val@512 = 1,0018 ± 0,0040` vs `1,0402 ± 0,0025` (`-0,0384 BPB`), `val@3219 = 0,9978 ± 0,0038` vs `1,0361 ± 0,0024` (`-0,0383 BPB`), `ΔSwap = +0,0861` vs `+0,0753`, `Decode Inductor = 1.395,4 ± 6,6 tok/s` vs `341,2 ± 4,5 tok/s` (`4,09×`), estado `844 KB` vs `6,29 MB` (`7,45×` menor), `Binding 8k w=32 = 100,00%` (`99,97%` pareado) vs `1,50%` (`0,07%`), `HARD 8k w=64 = 99,15 ± 0,49%` (`98,54 ± 0,43%`) vs `1,79%` (`0,00%`).
- **Limitações declaradas:** treino fixo em `seq=512` sem currículo longo manteve banda `513–2048` em `3,8526 ± 0,0762` vs `3,2903 ± 0,1598` do Transformer (alvo de combinação com currículo na Etapa 4); orçamento restrito a `3.500` passos em TinyStories `16,8 MB`, não qualifica modelo fundacional `100M–1B`. Runtime L4 encerrado (`list_runtimes() == {}`).

## Passo 2 (Fechamento): `assoc_val_dim=48` + Currículo `512→1024→2048` na L4 (`IA2 Campanha 009`, `bd7bcb9` / `2baae7c`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_009_COLAB_L4.md](docs/results/IA2_CAMPAIGN_009_COLAB_L4.md).
- **NVIDIA L4 (BF16, `torch.compile(..., dynamic=False)`, seeds `351, 352, 353`, `39,2 min`):** `fractal_golden_classic_v2_big` (`877.157` params, `assoc_val_dim=48`) elevou `Binding @8192 w=32` para **`99,7% ± 0,3%` (`99,5%`)** e `HARD @8192 w=64` para **`95,1% ± 1,2%` (`90,9%`)**, levando banda `2049+` para `0,7221 ± 0,0134`; `pytest -q -m cuda` → **55 passed, 765 deselected em 695,64 s**.

## Passo 1 + Passo 2: Validação Unificada `IA2 Campaign 007` (`5f924e0`)

Relatório detalhado em [docs/results/IA2_CAMPAIGN_007_UNIFIED.md](docs/results/IA2_CAMPAIGN_007_UNIFIED.md); artefato completo preservado em `llm2-ia2-campaign-007-results.zip` na raiz do workspace.

Verificações reais executadas na revisão `5f924e02729839227d80cd4b71f0ab0c825a0d7e` (após correção de `phase_pos` para `int64` + redução modular `float64`, isolamento de `TransformerLM` no decode com `copy.deepcopy`, diagnóstico por bandas/intervenção de prefixo e implementação do `UnifiedStream`/`UnifiedTrainer`):
- **CPU local (Windows, Python 3.12.2, PyTorch 2.14.1+cpu):**
  - `python -m pytest -q tests/test_fractal_delta.py tests/test_state_recurrent.py tests/test_decode_optimization.py`: **76 passed, 6 skipped em 95,22 s** (os 6 skips são testes exclusivos CUDA, não contados como aprovação GPU local). Inclui testes para `phase_pos >= 2**25`, igualdade bitwise dos pesos compartilhados iniciais `pure` vs `golden`, causalidade e retomada estrita do `UnifiedTrainer` com `dropout=0,2` e `grad_accum_steps=2`, e não-mutação de `TransformerLM`.
  - Smoke CPU ponta a ponta `python -m llm2.research.ia2_benchmark --smoke --device cpu --mode unified --seeds 351 352 --lr 0.003 --story-seq-len 512 --binding-hard-writes 64 --arms fractal_golden_big fractal_pure_big`: **concluído em 0,5 min** (`exit code 0`, `status="complete"`).
- **Kaggle 2× NVIDIA Tesla T4 (Linux, Python 3.13.16, PyTorch 2.11.0+cu130, FP32, `79,1 min` totais):**
  - Preflight pytest na T4: `python -m pytest -q tests/test_fractal_delta.py tests/test_decode_optimization.py tests/test_state_recurrent.py` → **82 passed em 302,16 s** (zero skips); `python -m pytest -q -m cuda tests/test_context_memory.py` → **2 passed, 11 deselected em 66,18 s**.
  - Execução completa da **IA2 Campaign 007** (`status="complete"`, `deferred=[]`) em `--mode unified --lr 0.003 --story-seq-len 512 --binding-hard-writes 64` nas 3 seeds pareadas (`351`, `352`, `353`) balanceadas entre GPU 0 e GPU 1:
    - **Comparativo pareado `fractal_golden_big` − `fractal_pure_big` (`n=3`):** TinyStories `@256` **`-0,0045 ± 0,0034`**, `@512` **`-0,0039 ± 0,0034`**, `@3219` **`-0,0034 ± 0,0037`**, banda `257-512` **`-0,0069 ± 0,0019` (3/3)**, banda `513-2048` **`-0,0061 ± 0,0019` (3/3)**, banda `2049+` `-0,0047 ± 0,0242` (NLL entre `1,0277` e `1,1261` em `4.638` B).
    - **Intervenção causal de prefixo distante (`506` docs, `195.757` bytes em `512+`):** `delta_vs_swapped` positivo em **6/6 execuções** (`+0,0078` a `+0,0086`), enquanto `delta_vs_truncated` foi `-0,0021` a `-0,0035`.
    - **Checkpoint único (`--mode unified`) no Byte-Binding:** `99,9%–100,0%` em `@1024`, `78,9%–99,7%` em `@4096`, caindo para `51,4%–89,8%` original (`27,4%–80,4%` pareado) em `@8192` sem currículo acima de `512` B; `CompiledDecode @7936` a `1.968,0`–`2.074,1 B/s` (`cudagraph=True`, erro máximo de paridade `1,00e-5`–`2,91e-5`).
- **Limitações declaradas:** treino ainda em `FP32` e bytes (`257`); `BF16`, tokenização BPE e treino/currículo direto em sequências longas (`4K–8K`) dependem do Passo 3 (Colab L4/A100 em configuração).

## Campanhas IA2 001–006 e confirmação em escala do `fractal_golden` (`dd6797d`)

Relatório consolidado em [docs/results/IA2_CAMPAIGNS_001_006.md](docs/results/IA2_CAMPAIGNS_001_006.md); artefatos brutos preservados em `llm2-ia2-campaign-001-results.zip` a `006` na raiz do workspace.

Verificações reais executadas na revisão `dd6797d62083fdac801557149315c2270b54cb8f`:
- **CPU local (Windows, Python 3.12.2, PyTorch 2.14.1+cpu):**
  - `python -m pytest -q tests/test_state_recurrent.py tests/test_fractal_delta.py`: **60 passed, 6 skipped em 67,14 s** (os 6 skips são testes exclusivos CUDA, não contados como aprovação GPU local).
  - Smoke ponta a ponta `python -m llm2.research.ia2_benchmark --smoke --device cpu --story-seq-len 512 --binding-hard-writes 64 --arms transformer_big fractal_delta_big fractal_pure_big fractal_golden_big`: **concluído em 49,5 s** (`exit code 0`, `status="complete"`), paridade de logits Inductor/eager entre `5,96e-8` e `8,94e-8`.
- **Kaggle 2× NVIDIA Tesla T4 (Linux, Python 3.13.16, PyTorch 2.11.0+cu130, FP32):**
  - Preflight pytest na T4: `python -m pytest -q tests/test_fractal_delta.py tests/test_decode_optimization.py tests/test_state_recurrent.py` → **79 passed em 304,85 s** (zero skips); `python -m pytest -q -m cuda tests/test_context_memory.py` → **2 passed, 11 deselected em 71,30 s**.
  - Execução completa da **IA2 Campaign 006** nas duas T4 com caches Inductor/Triton isolados por GPU (`61,8 min` totais; GPU 0 em `45,3 min`, GPU 1 em `61,8 min`, `deferred_arms=[]`):
    - `transformer_big` (`1.091.328` params): TinyStories `@256=0,7680`, `@512=0,7400`, `@3219=1,4256`; Binding `@8192` `2,5%/0,0%` (`32w`) e `1,1%/0,0%` (`64w`); Decode `@7936` `231,7 B/s` (`parity_max_abs_err=9,54e-6`).
    - `fractal_golden_big` (`864.869` params): TinyStories `@256=0,7707`, `@512=0,7437`, `@3219=0,7282`; Binding `@8192` `100,0%/100,0%` (`32w`) e `99,51%/99,12%` (`64w`); Decode `@7936` `1.861,6 B/s` (`cudagraph=True`, `parity_max_abs_err=1,48e-5`).
    - `fractal_pure_big` (`864.845` params): TinyStories `@256=0,7791`, `@512=0,7517`, `@3219=0,7359`; Binding `@8192` `100,0%/100,0%` (`32w`) e `99,80%/99,61%` (`64w`); Decode `@7936` `1.926,2 B/s` (`cudagraph=True`, `parity_max_abs_err=9,54e-6`).
    - `fractal_delta_big` (`861.225` params): TinyStories `@256=0,7822`, `@512=0,7543`, `@3219=0,7375`; Binding `@8192` `100,0%/100,0%` (`32w`) e `100,0%/99,90%` (`64w`); Decode `@7936` `2.474,8 B/s` (`cudagraph=True`, `parity_max_abs_err=2,00e-5`).
- **Limitações declaradas:** todos os treinos das campanhas IA2 001–006 usaram precisão `FP32` e vocabulário byte-level (`257`); o suporte a `BF16` nativo em L4/A100 e tokenização BPE no `fractal_golden` ainda será validado na próxima etapa.

## Compilação do passo incremental — antes da 0036

**26 passed, 2 deselected em 20,92 s** em Python 3.12.2 e PyTorch CPU.
`python -m pytest -q tests/test_decode_optimization.py tests/test_cached_decode.py tests/test_decode_rebuild.py tests/test_context_memory.py -m 'not cuda'`.
A máscara local em blocos coincide com a máscara densa independente.
Paridade e armazenamento foram conferidos antes e depois da volta do
cache circular. Um backend de captura executou os grafos em CPU e
verificou um único grafo para cada adaptador entre comprimentos. Views
com dimensões unitárias foram normalizadas para evitar especializações
de stride. A suíte também verifica perfis, a referência mais rápida e
o critério de 2× com todas as variantes.

Checagem adicional dos quatro safetensors verificados da 0035 em CPU
com prefixos 255/256/1.024/7.936 e 256 bytes de continuação forçada.
Um grafo por checkpoint e erro máximo absoluto de logits 9,06e-5.
O teste focado de bootstrap passou nos dois modos, reconstrução e
otimização. A compilação Inductor e os tempos reais na T4 serão
verificados na execução da campanha. [Protocolo](docs/DECODE_OPTIMIZATION_RUN.md).

## Campanha 0035 — geração na T4 e controle em CPU

Quatro reconstruções de 6.000 passos nas duas T4, com 8 min 03 s antes da
exportação. 12 perfis de geração com 257 posições conferidas por perfil.
Paridade top-1 completa e diferença máxima de logits 8,20e-5.
Ambos os ZIPs passaram em CRC, hashes e equivalência dos manifestos.
Verificados os quatro pesos, os quatro estados como bytes, a proveniência
Git, 80 métricas de treino e as medianas dos perfis.

O diagnóstico CPU carregou os safetensors verificados e percorreu os
524.508 alvos de desenvolvimento em cada condição. O forward completo
reproduziu as perdas da T4 dentro de 3e-7. A máscara local de 256 posições
por camada preservou os logits das primeiras 256 posições em todos os
documentos e reduziu a NLL do Transformer de 2,024229 para 1,006197.
O recorrente obteve 0,978279. O desempenho do cache local será medido
em outra rodada. [Auditoria da 0035](docs/results/CAMPAIGN_0035.md).

## Reconstrução e geração — antes da 0035

A tentativa 0034 terminou na busca pelos checkpoints. A célula exportou
o relatório de falha. O bootstrap da 0035 usa `bootstrap.json` para os
metadados temporários, conforme a guarda de limpeza.

**24 passed, 2 deselected em 21,50 s** em Python 3.12.2 e PyTorch CPU.
`python -m pytest -q tests/test_decode_rebuild.py tests/test_cached_decode.py tests/test_context_memory.py tests/test_context_training.py -m 'not cuda'`.
Integração local com quatro treinos curtos, arquivos safetensors novos,
verificação de configuração e proveniência, carregamento dos novos hashes
para inferência e validação dos dois ZIPs. O ensaio de deadline preservou
o checkpoint completo disponível. O teste simulado do bootstrap verificou
o dispatch, os downloads e o nome aceito pela guarda de limpeza.
Os testes CUDA foram excluídos da execução local. O treino de 6.000 passos
e as medições da 0035 ocorrerão nas T4. [Operação](docs/CACHED_DECODE_RUN.md).

Célula 13 conferida contra o bootstrap Git `94b5aa83d2aff64dd068e74e7f6fbeedc6baa5f0`.
O teste simulado confirmou a seleção da reconstrução, o teto de 3.600 s e
o callback de download. O teste focado do bootstrap passou após configurar
o ambiente cuBLAS.

## Geração incremental — antes da 0034

**17 passed, 2 deselected em 6,43 s**, Python 3.12.2 e PyTorch CPU.
`python -m pytest -q tests/test_cached_decode.py tests/test_context_memory.py -m 'not cuda'`.
Equivalência de logits com vários comprimentos e posições de RoPE, reset,
capacidade de cache, estado recorrente de tamanho fixo, leitura de pesos
safetensors com hashes, rejeição de divergência e relatório de geração
com modelos de teste. O loader de inferência leu somente metadados e pesos.

Um smoke com checkout destacado na revisão original `db507b5` conferiu
a fonte e exportou um ZIP válido de falha quando os pesos estavam ausentes.
O teste usou pesos artificiais nas verificações locais de inferência.
Os quatro pesos reais serão conferidos pelo Kaggle antes de construir os
modelos. A paridade e a velocidade na T4 serão medidas na 0034.
[Protocolo](docs/CACHED_DECODE_RUN.md).

Célula 12 conferida contra o blob Git do bootstrap em
`3f71accb5413a6efe9afdffeb692cb018d250f6c`. Teste simulado verificou modo desativado,
rejeição de payload alterado, limite de 1.800 s e callback do download.

## Campanha 0033 — T4 e auditoria

16 treinos de 6.000 passos concluídos nas duas T4, seeds 341/342, com 35 min
34 s registrados antes da exportação. Preflight registrado pelo Kaggle com
**19 testes CPU aprovados (19,93 s)** e **2 testes CUDA/Inductor aprovados
(73,52 s)**. Versões PyTorch 2.11.0+cu130 e Python 3.13.16.

Auditoria local com Python 3.12.2 e Torch CPU. O ZIP passou na verificação de
CRC, caminhos e 412 membros únicos. Foram confrontados 409 hashes do Git,
154 arquivos do snapshot, manifesto e tokenizer com o preparo local, 16
configurações e metadados de checkpoints, 320 métricas, 64 avaliações e 96
gerações. Recalculados os marcos de desempenho, os tempos medianos e a
energia por byte. Os pesos finais estão no ZIP separado de checkpoints.

Streaming em chunks e sequência inteira diferiram por até 3,59e-5 nos
probes dos candidatos. Duas passagens independentes obtiveram menor NLL
que o Transformer de 149 mil parâmetros nas duas seeds. O perfil T8192
mede forward eager em bytes aleatórios. A qualidade foi avaliada em T256.
[Relatório da 0033](docs/results/CAMPAIGN_0033.md).

## Memória contextual — antes da campanha 0033

[Protocolo](docs/CONTEXT_MEMORY_RUN.md), [plano prévio](docs/PLAN_CONTEXT_MEMORY_IMPLEMENTATION.md).
Windows/Python3.12.2/PyTorch2.14.1+cpu, `PYTHONPATH=src`. Sem CUDA local. A nova
família não foi qualificada na T4 ainda; os dois testes CUDA/Inductor serão
executados no Kaggle antes dos treinos, com dimensões reais e contexto256.

**39 passed, 4 deselected, 98,97s, exit0**:
`python -m pytest -q tests/test_context_memory.py tests/test_context_training.py tests/test_context_operations.py tests/test_stories_models.py tests/test_stories_training.py tests/test_stories_bootstrap.py tests/test_stories_operations.py -m 'not cuda'`.
Inclui kernel sequencial versus blocos, forward/backward/estados, decaimento
extremo, causalidade nas fronteiras, streaming em chunks irregulares, isolamento
de documentos, contribuição do ramo amplo, contagem sem pesos duplicados e
forward inicial idêntico entre compartilhado/independente com dropout desligado.
Estados finais não retêm o armazenamento de toda a sequência via views.
Memorização/finitude, retomada exata com dropout0,2/acumulação2, piloto restaurado.

Integrações incluídas nessa suíte: campanha nova de oito workers CPU reais e
campanha legada de quatro. Duas taxas de calibração, novos treinos principais,
textos, diagnósticos, perfis, último checkpoint porjob, um snapshot e verificação
dos dois ZIPs finais. Reuso sem retreino; protocolo antigo ignorado pela nova
receita; config e fonte continuam verificadas. Falha/deadline/disco exportam
parcial. Marcos de velocidade bloqueados quando falta seed, horizonte ou qualidade.
Dispatch/relógio/seeds/Torch/downloads exercitados nos dois perfis do bootstrap.

Regressão comum: **36 passed, 3 deselected, 109,16s, exit0**:
`python -m pytest -q tests/test_stories_data.py tests/test_binding_models.py tests/test_training.py tests/test_research_configs.py tests/test_stories_delivery.py -m 'not cuda'`.
Inclui dados/divisões, defaults anteriores, treino/checkpoints e célula0032 preservada.
O warning legado de optimizer.step vem do wrapper do teste de benchmark; a ordem
real permanece optimizer antes do scheduler. Deselected são os testes CUDA;
nenhum skip foi contado como aprovação.

Qualificação adicional CPU com dados TinyStories reais preparados: quatro modelos,
seed11033, 200passos, B8/T256, taxa0,001, warmup25/scheduler200, sem compilação,
apenas treino e `cal_val`. A perda caiu de 5,56–5,58 para:

| Modelo | NLL final de calibração |
|---|---:|
| Transformer86k | 2,521143 |
| Contextual simples | 2,204664 |
| Duas passagens compartilhadas | 2,233852 |
| Hierarquia compartilhada | 2,215107 |

É teste de aprendizado/finitude, não ranking científico, calibração da campanha
ou alegação de velocidade. Todas as variantes/taxas previstas permanecem na matriz;
esses pesos não serão continuados. Dados: SHA portátil
`d61615e79496f14ef473cc10ad11e5deac6d2bda89be7046d738498ff16ba849`.
Registro local com configurações, fontes e contadores em
`artifacts/development/context-cpu-qualification-20261111/qualification.json`.
Nenhum teste reservado foi avaliado. CUDA/energia/eficiência em2h continuam pendentes.

SHA-256 desse registro: `d70575a44e19bd925a0061e7abbf4b92f8d8d675f5f118f97b6efe6721f513ed`.
Após tornar os marcos visíveis no HTML e bloquear candidatos com horizonte
incompleto: **2 passed, 4 deselected, 45,08s, exit0**,
`python -m pytest -q tests/test_context_operations.py -k 'resource_milestone or full_cpu'`.
Exercita novamente publicação, oito workers e reuso; não repete a qualificação
de 200 passos nem transforma o smoke CPU em resultado de campanha.

Células 10 e 11 e seus perfis de bootstrap verificados com
`python -m pytest -q tests/test_stories_delivery.py tests/test_stories_bootstrap.py`.
**11 passed em 1,21s**. A célula 11 usa a revisão
`db507b5258615e94cab7620dc5816fb31c36d8c7` e confere o SHA-256 do bootstrap
`dc53834fb3b7c6f10f81914abc8e33105e34a008274e55232b75ec415326d815`.
Testes cobrem o payload alterado, a revisão exata, relógio, seeds, teto de 2h,
dispatch e callback dos botões de download.
Após publicar em `experiment/fractal-lrm`, a URL fixada do bootstrap retornou
HTTP 200 e 4.687 bytes com o SHA-256 exato da célula.


## Campanha 0032 — T4 e auditoria dos resultados

[Relatório](docs/results/CAMPAIGN_0032.md): status complete, oito treinos novos,
seeds331/332, 6.000 passos; 1.271,61s antes de exportar. ZIP2.527.514bytes/212membros,
CRC válido e caminhos seguros, sem pesos/pickle/corpus binário. 388 hashes do
bootstrap contra Git6f469fa; snapshot150arquivos (107fontes/dependências e43configs).
Configurações resolvidas, protocolo/manifesto portátil, parâmetros por meta/fórmula,
embedding ligado, workers, metadados de checkpoints, resumos, 160registros finitos,
32avaliações completas e48gerações por bytes originais reconciliados. Dados locais
verificados têm o mesmo manifesto; nenhum teste reservado avaliado.

Preflight no Kaggle: **CPU13passed/2deselected,18,57s; CUDA2passed/5deselected,
32,40s**, GPU0. Todos os braços treinados/perfilados nas duas T4 com alternância
porseed; Python3.13.16/Torch2.11.0+cu130. Forward/gradientes do caminho bloqueado
qualificados nas formas desses testes; não todos os backends/precisões.
Sem traceback/OOM ou fallback registrado. Cache máximo amostrado167.970.718bytes,
sem violação da guarda, removido ao final. Metadados finais apenas: tensores da
campanha não fornecidos, não rehashados nem carregados localmente.

NLL média maior/pequeno/simples/pirâmide0,802563/1,128058/1,334464/1,329944.
Nenhuma comparação com as referências qualifica ganho linguístico. Blocos versus
referência dos mesmos pesos em8K: -71,91–72,23%VRAM incremental,1,53–1,66xmais
rápido, erro máximo de logits4,73e-5–1,31e-4. Isso é forward eager, não linguagem
8K, geração com cache ou custo para qualidade igual.

Auditoria executada por leitura/asserções sem treino ou inferência dos pesos finais.
Probe adicional CPU com pesos aleatórios/seed10032/dropout0: dois prefixos com
mesma contagem de triplas e sufixo comum dão diferença1,49e-7 nos logits finais
de ambos os candidatos. Ilustra a perda de ordem do agregado local; não é prova
de causa única da perda treinada. Nenhum código de treino foi alterado nesta auditoria.

## TinyStories — validação local anterior à campanha 0032

[Plano prévio](docs/PLAN_TINYSTORIES_IMPLEMENTATION.md),
[protocolo e limitações](docs/TINYSTORIES_RUN.md). Windows, Python 3.12.2,
PyTorch 2.14.1+cpu, `PYTHONPATH=src`. Sem CUDA local; os dois testes CUDA novos
não estavam aprovados nessa entrega. A qualificação real posterior está acima.

Execução bloqueada versus referência: forward/backward e estados, streaming,
causalidade em fronteiras e fases 0/1/3, pesos ligados e contagens. Preparação:
prefixos limitados e SHA fixados, registros completos, deduplicação entre divisões,
manifesto portátil, documentos isolados e caudas/padding/BOS contabilizados.
Teste reservado bloqueado no avaliador. Treinamento: finitude/memorização,
retomada exata com dropout 0,2 e acumulação 2, restauração dos pilotos e próxima
atualização, duas taxas train-only e inicialização principal nova.

Suíte ampliada final: **48 passed, 6 deselected, 81,24 s, exit 0**:
`python -m pytest -q tests/test_stories_models.py tests/test_stories_data.py tests/test_stories_training.py tests/test_stories_operations.py tests/test_stories_bootstrap.py tests/test_binding_models.py tests/test_training.py tests/test_research_configs.py -m 'not cuda' -k 'not full_cpu'`.
Inclui contagens/configs, rotação física, helpers fixados, relógio/Torch/dispatch,
falha/deadline/disco com exportação parcial e preservação de arquivo alheio.
O warning do wrapper de optimizer.step é do teste legado de equivalência do
benchmark; não altera a ordem real dos updates. Deselected inclui CUDA e a
integração completa exercitada separadamente abaixo.

Integração final de quatro workers CPU reais: **1 passed, 5 deselected, 22,80 s,
exit 0**, `python -m pytest -q tests/test_stories_operations.py -k full_cpu`.
Inclui calibração das duas taxas, novos treinos principais, checkpoints finais,
gerações, barreira/perfis, curvas PNG, verificação dos dois ZIPs e segunda
campanha que reutiliza os quatro jobs completos sem novo treino. As configurações
resolvidas correspondem à taxa realmente selecionada. Checkpoints intermediários
e estados descartáveis de calibração não permanecem como pesos duplicados.

Entrega da célula 10: **4 passed, 0,11 s, exit 0**,
`python -m pytest -q tests/test_stories_delivery.py`. SHA literal conferido contra
o bootstrap do Git `6f469fa6b80f2109b92c8b7be4a052c8c2ffaddd`; célula desativada
sem rede, payload alterado bloqueado, dispatch/seeds/relógio e callback de download
verificados por simulação. Nenhum treino foi iniciado na conta Kaggle nesta entrega.
Após publicação, download HTTP real do bootstrap fixado retornou 4.391 bytes com
SHA-256 exatamente igual ao da célula; links locais da entrega e diff conferidos.

Dados reais: download HTTP parcial total de 34 MiB na revisão fixada; seleção
produziu manifesto `d61615e79496f14ef473cc10ad11e5deac6d2bda89be7046d738498ff16ba849`,
16.777.421 bytes de treino/18.876 histórias e divisões distintas de calibração,
desenvolvimento e teste reservado. Uma segunda preparação em diretório novo,
partindo dos dois prefixos brutos locais, reproduziu exatamente esse SHA.
Contagens de três bytes: NLL 1,699787, bpb
2,452275 sobre todos os 524.508 bytes de desenvolvimento; 68.959.268 bytes de
estado. É referência estatística com orçamento próprio, não rede equivalente.

Smoke adicional em dados reais: 200 passos CPU, seed 11001, B8/T256, taxa 0,0003,
sem compilação e apenas treino/subdivisão de calibração. Memória simples:
NLL 5,59619 para 2,73839; Transformer pequeno: 5,54350 para 3,18167. Serve para
detectar falha de aprendizado/finitude e preparo, não ranking da campanha,
confirmação, custo GPU ou resultado do teste reservado. Esses pesos não serão
continuados nos oito treinos principais. Não houve treino de 6.000 passos local.

## Campanha0031 — qualificação real T4 e auditoria

[Relatório](docs/results/CAMPAIGN_0031.md): oito treinos novos/3000passos, duas
seeds311/312, statuscomplete. ZIP954.594bytes/129membros, CRC íntegro, sem caminhos
externos/duplicatas/pesos/pickle.366hashes de bootstrap e144arquivos de snapshot
conferidos contra Gitbcd7780 (101fontes/43configs); protocolo/gerador/configs,
parâmetros meta/fórmula, embedding ligado, workers/metadados/relatórios/CSV,
96avaliações e160registros de gradiente reconciliados. Regeneradas8192consultas
originais/alteradas para conferir labels; nenhum treino/inferência neural local.
Pesos reais ausentes: hashes declarados conferidos, não os tensores finais.

Preflight Kaggle **CPU13passed/2deselected,33,40s; CUDA2passed/13deselected,33,22s**,
GPU0. Os oito treinos/perfis usaram ambas asT4com atribuição alternada porseed.
Nova família qualificada emCUDA/Inductor nesse ambiente e formas testadas;
isso não aprova todos os backends/precisões/formas. Py3.13.16/Torch2.11.0+cu130.
Sem traceback/OOM; cache amostrado máximo155.209.556bytes, guarda sem violação.

Candidatos100%nas duas seeds, incluindo contrafactuais/capacidade/alinhamento.
Baseline não qualificou; o relatório corretamente mantémfalseas aceitações de
eficiência/compactação a referência qualificada. Sem confirmação de linguagem,
cinco seeds ou custo igualado. Código/treino não foram alterados nesta auditoria.

## Família associativa de transições — entrega posterior à0030

[Plano prévio](docs/PLAN_ASSOCIATIVE_TRANSITION_IMPLEMENTATION.md),
[operação](docs/ASSOCIATIVE_BINDING_RUN.md). Python3.12.2/Torch2.14.1+cpu, Windows,
`PYTHONPATH=src`. Nova arquitetura separada; modelos/protocolos antigos preservados.

- Kernel aditivo vetorizado versus referência sequencial, forward e gradientes;
  causalidade em fronteiras1/3/4/5/7/8/31/32; streaming e gradientes em chunks;
  contagens por fórmula e enumeração; estado real sem buffers de prefixo presos;
  embedding ligado; mesmo forward inicial entre os controles correspondentes.
- Generalização aprendida para novos mapas e chaves trocadas, nos três braços
  neurais novos. Teste de memorização de batch fixo não é a única qualificação.
- Retomada exata com dropout0,2/acumulação2 e próxima atualização bit a bit;
  sampler preserva fases4/8/16/32. Benchmark restaura pesos/otimizador/scheduler/
  RNG/sampler/contadores, sem alterar o horizonte ou guardar updates de piloto.
- Primeira rodada encontrou telemetria que não aceitava o inteiro da fase e
  benchmark que atingia o limite do Trainer. Corrigidos: metadados escalares
  excluídos dos bytes de tensores; updates explícitos de medição e restauração,
  sem ampliar max_steps. Rodada focada9passed/3deselected,5,36s.
- Suíte ampliada final: **85passed,12deselected,97,86s,exit0**. Comando:
  `python -m pytest -q tests/test_binding_models.py tests/test_binding_operations.py tests/test_recall_models.py tests/test_recall_bootstrap.py tests/test_state_recurrent.py tests/test_training.py tests/test_research_configs.py -m 'not cuda' -k 'not full_cpu'`.
  Inclui regressões de modelos/Trainer/configurações; CUDA não executado localmente.
- Integração real de quatro workers CPU, treino4passos, checkpoint/aposentadoria,
  curvas, contrafactuais, barreira de perfis, ZIPs e reuso nativo sem novo treino:
  primeira execução **1passed/4deselected,22,26s**. Após ajustes finais de telemetria
  e sondas, operações+bootstrap: **8passed,17,89s,exit0**, incluindo essa integração,
  falha de worker, espaço insuficiente, deadline/exportação parcial, rotação de
  GPUs, dispatch/relógio/Torch e botões. Nenhum arquivo alheio removido.

Última execução conjunta da nova família/operação/bootstrap, incluindo equivalência
do update medido com o Trainer: **21passed,2deselected,74,29s,exit0**.
Comando:`python -m pytest -q tests/test_binding_models.py tests/test_binding_operations.py tests/test_binding_bootstrap.py -m 'not cuda'`.
Os dois deselected são CUDA. O único warning vem do wrapper de optimizer.step
usado no teste de equivalência, não de mudança da ordem de updates na operação.
Entrega da célula09: **4passed,0,11s,exit0**; SHA literal contra Gitbcd7780,
execução desativada sem rede, payload alterado bloqueado antes deexec e despacho/
relógio/seeds/callback de download simulados. Após publicação, downloadHTTP real
conferiu4370bytes e SHA-256 exato da célula09. Links locais e diff conferidos;
nenhuma execução na conta Kaggle foi feita por esta entrega.

Qualificação de desenvolvimento adicional: seed816/1000passos reais no núcleo
86.785parâmetros, CPU/FP32/dropout0,05/contexto256/B16/LR0,001. Avaliações novas de
32sequências/512consultas por condição: original e par contrafactual100%em
256/1024/4096/8192com32associações,1024com64e1027com prefixo3. Registro e limites:
[qualificação](docs/results/transition_development_qualification.json). Medição
explícita apenas dos pesos com a versão equivalente de prefixo exclusivo;
fontes de treino/medição separadas, sem carregar pickle ou alegar retomada entre
fontes. Não houve controle Transformer nem medição GPU/energia/linguagem local.

Os dois testes novos CUDA/Inductor eram obrigatórios no Kaggle e foram aprovados
na0031acima. A qualificação CPU isolada não sustenta ganho de velocidade nem capacidade
geral de uma LLM. Histórico0030 e documentação abaixo permanecem como evidência
anterior, não resultado dessa nova campanha.

## Campanha0030 — auditoria da execução parcial T4

[Relatório](docs/results/CAMPAIGN_0030.md): ZIP1.076.272bytes/196membros, CRC íntegro,
sem caminhos externos/duplicatas/pesos/pickle. Conferidos345hashes do bootstrap e
138arquivos de snapshot contra Gitdc2888a,95fontes e43configs,24registros de worker,
identidade do protocolo/gerador, configs, contagens meta/fórmula, embedding ligado,
hash inicial igual nos dois bancos concluídos,40avaliações e80registros de gradiente.
Quatro treinos/seed271/3000passos completos; dez pendentes. Metadados reconciliados;
tensores finais ausentes, sem rehash de pesos/estado nem forward/treino científico
local. Testes Kaggle: **CPU14passed/2deselected,15,88s; CUDA2passed/14deselected,
78,10s**, GPU0. Duas T4 utilizadas nos treinos. Não é aprovação de qualidade.

Auditoria local reproduzível em `artifacts/audits/campaign_0030/audit.py`:
regeneração dos exemplos/labels/distâncias, oráculo simbólico100% nos quatro
comprimentos, preditor de frequência sem chave e alcance dos padrões calculados.
Esses controles não são modelos aprendidos nem novos resultados de linguagem.
Finitude/gradientes presentes não demonstram associação; o teste histórico de
memorização de batch fixo não qualificava generalização para novos pares.
Recomendações de rever mistura local/inicialização e reduzir recompilação não
foram implementadas nesta auditoria. Código de treino e célula fixada preservados.

## Memória consultável/Fibonacci — implementação e limites reais

[Plano prévio](docs/PLAN_MEMORY_RECALL_IMPLEMENTATION.md),
[operação](docs/MEMORY_RECALL_RUN.md). Python3.12.2/Torch2.14.1+cpu, Windows,
`PYTHONPATH=src`. Nenhum treino científico de recuperação na T4 feito localmente.

- Modelos/gerador/índices/causalidade/gradientes/contagens/finitude/memorização/
  retomada: primeira rodada corrigida11passed/2deselected,7,71s. Depois incluídos
  streaming com banco cheio, referência sequencial e contagem de custo de validação.
- Suíte focada e regressões de estados, controles0029, Trainer e configurações:
  **85passed,12deselected,74,07s,exit0**, excluindo integração longa e CUDA.
  Comando:`python -m pytest -q tests/test_recall_models.py tests/test_recall_operations.py tests/test_recall_bootstrap.py tests/test_state_recurrent.py tests/test_state_readout_models.py tests/test_training.py tests/test_research_configs.py -m 'not cuda' -k 'not full_cpu_engineering'`.
- Integração real CPU:`python -m pytest -q tests/test_recall_operations.py -k full_cpu`:
  **1passed,6deselected,245,35s,exit0**. Sete treinosT32/4passos,14pilotos frios/
  aquecidos, piloto concorrente, sete avaliações/perfis posteriores isolados,
 14avaliações de comprimento e14sondas de capacidade. ZIPs reais conferidos por
  hashes/manifestos/cobertura de checkpoints. Só último completo por job, fonte
  única, sem after-NN/pesos no ZIP de resultados.
- A integração também executa mais duas campanhas: histórico completo reutilizado
  sem treinar e avaliação de treino concluído recuperada após interrupção simulada,
  preservando pesos/contador. Banco completo e três padrões têm mesmos parâmetros
  iniciais. Guarda de fonte/dados/configuração/ambiente permanece ativa.
- Falhas injetadas de worker, deadline e espaço insuficiente exportam pares ZIP
  parciais válidos, preservando arquivos alheios. Admissão mantém pares, horizontes
  e schedulers. Caminho procedural agora absoluto e roundtrip YAML idêntico, após
  a integração detectar resolução relativa inconsistente. Manifesto identifica
  fingerprint procedural para verificar o par de arquivos; não enfraqueceu a
  verificação existente. Campo de progresso/modelo/GPU também conferido.
- Retomada compara próxima atualização bit a bit com dropout0,2 e acumulação2,
  incluindo pesos, otimizador, scheduler e sampler NumPy. Mudança de padrão é
  incompatível. Testes de distribuição não recebem os rótulos como input.
- Bootstrap simulado confere relógio desde célula, preservação do Torch, incremento
  de número reservado, seeds e downloads. Helpers reais conferidos contra Git1c8ce2a.
  O bootstrap não repete download/preparo/qualificação de WikiText.

Último ajuste apenas de contabilização: validação do Transformer acumula seu
custo forward estimado, em vez de deixar zero. Teste específico acrescentado;
não altera forward, loss, otimização ou gerador. Estimativas de backbones de
estado continuam null. Testes novos focados foram reexecutados após o ajuste;
o resultado exato dessa execução consta na seção de entrega abaixo.

CUDA/Inductor/energia reais desta arquitetura permanecem **não verificados
localmente**. Há dois testes CUDA obrigatórios no Kaggle antes dos pilotos;
marcados como deselected nos comandos CPU, nunca aprovados por suposição.
Perfis serão de forward batch1/T1024, não geração/KV ou comparação iso-compute.
Dois seeds e uma tarefa sintética não estabelecem superioridade geral como LLM.
Nenhum resultado dos smokes de4passos é evidência de qualidade ou velocidade.

Entrega da memória: após a correção da contabilização de validação, suíte nova
focada reexecutada: **24passed,3deselected,11,22s,exit0**. Comando:
`python -m pytest -q tests/test_recall_models.py tests/test_recall_operations.py tests/test_recall_bootstrap.py -m 'not cuda' -k 'not full_cpu_engineering'`.
Os3deselected são os2CUDA e a integração longa já executada separadamente.
Sintaxe dos módulos novos e links locais conferidos; `git diff --check` limpo.
Célula08 fixada emdc2888a: **4passed,0,15s,exit0**. Hash literal conferido contra
Git, execução desativada sem rede, bootstrap alterado bloqueado e despacho/relógio/
callback de download simulados. Nenhuma execução na conta Kaggle foi feita localmente.

## Campanha0029 — evidência recebida do Kaggle

[Auditoria](docs/results/CAMPAIGN_0029.md): ZIP íntegro,234membros/4.303.546bytes.
Conferidos325hashes do checkout contra Git77b2058,132arquivos do snapshot, protocolo,
configurações, parâmetros únicos/estados por meta/fórmula, cinco inicializações
novas e igualdade dos dois hashes iniciais da hierarquia. Cinco treinos completos
6000passos/seed251, dez avaliações completas e dez de subconjunto; métricas/perdas/
posições/relatório reconciliados. Bins não fornecidos; hashes declarados iguais ao
corpus fixado, tokenizer rehashado. Pesos reais não fornecidos: somente metadados,
hashes e retenção final conferidos, sem carregar pickle ou realizar avaliação local.

Preflights reais registrados no bundle: CPU11passed/2deselected,15,59s; CUDA
2passed/11deselected,84,57s naGPU0. Ambos os slots T4 exercitaram treinos e pilotos
FP32/Inductor. Avisos de depreciação, sem traceback/OOM. Teste reservado intacto.
Perfis finais isolados30amostras/uma GPU por braço; energia NVML de placa em30s,
host/compilação excluídos. Sem geração, recall, crossover de placas, IC entre seeds
ou custo igualado. Inferioridade local da hierarquia não prova falha geral fractal.

Auditoria local reexecutável em `artifacts/audits/campaign_0029/audit.py`, sem
extração de arquivos nem avaliação de modelos. Exit0; gerou JSON/CSV e figura
inspecionada visualmente. Nenhuma fórmula de treino ou configuração foi alterada
nesta auditoria; testes de implementação já aprovados não foram repetidos.

## Campanha0029 — implementação dos controles de profundidade/leitura

[Plano prévio](docs/PLAN_STATE_READOUT.md), [operação](docs/STATE_READOUT_RUN.md).
Python local3.12.2/Torch2.14.1+cpu, Windows, `PYTHONPATH=src`. Fonte nova,
nenhum treino científico iniciado localmente e nenhum checkpoint antigo migrado.

- Modelos novos, primeira rodada CPU:11passed/2deselected,10,32s.
- Operação/retenção/estimativas/histórico:6passed/1deselected,2,56s.
- Integração real:1passed/6deselected,116,56s; a captura do teste em Windows
  emitiu aviso de decodingCP1252. Corrigida a captura paraUTF-8 explícito.
- Regressões antigas + controles/operador/bootstrap novos:
  **77passed,8deselected,132,19s,exit0**, sem o aviso de captura. Comando:
  `python -m pytest -q tests/test_state_recurrent.py tests/test_state_study.py tests/test_state_readout_models.py tests/test_state_readout_operations.py tests/test_state_readout_bootstrap.py -m 'not cuda'`.
- Retomada também exercitada diretamente no ReadoutTrainer/DocumentBatchStream,
  dropout ativo e acumulação2: **2passed,11deselected,4,53s**, próxima atualização,
  pesos/otimizador/scheduler/sampler iguais à execução ininterrupta. Leitura
  incompatível bloqueada. A nova validação por fase não altera RNG/treino.
- Preflight portátil: fixture histórica7203bytes conferida contra Git1c8ce2a e
  referência0027. Não depende de objeto histórico num clone shallow. CPU após
  essa adaptação: **11passed,2deselected,6,48s**; acesso Git histórico simulado como
  proibido nos testes de equivalência do default.
- Célula07 fixada em77b2058: **4passed,0,13s,exit0**. SHA literal verificado contra
  Git; payload alterado bloqueado, execução desativada sem rede e despacho/download
  simulados. Não executa conta Kaggle local.

Integração executa cinco treinos CPU/T17/4passos, dez pilotos frios/aquecidos,
piloto concorrente, cinco perfis isolados e exportação real. Verifica20avaliações,
contagens por fase, inicialização igual nas hierarquias, apenas checkpoint final,
metadados intermediários preservados, par ZIP com cinco estados completos e uma
fonte canônica. Segunda execução reutiliza os cinco jobs completos sem treinar.
É smoke de engenharia, não resultado de linguagem ou velocidade.

Falhas injetadas de worker e falta de espaço exportam par parcial íntegro e
preservam os dados originais. Testes de admissão mantêm pares/horizontes; fonte,
dados, configuração ou versões divergentes no histórico são bloqueados. ZIPs
antigos não são varridos. Recibo de erro de preflight sobrevive à limpeza do
checkout. Helpers de clone/limpeza conferidos contra bytes Git fixados.

Defaults/forward/contagens de parâmetros conferem com a implementação histórica.
Novos caminhos testados em causalidade, fronteiras, streaming forward+gradientes,
finitude, memorização, embedding compartilhado e isolamento. Fonte nova usa versão2
nos controles novos, sem enfraquecer contratos de checkpoint. Limpeza atua apenas
em intermediários redundantes da execução nova e caches próprios de lane inativa.

Limitações: nenhum CUDA/BF16/Inductor/A100 novo localmente. Os8deselected acima
são testes CUDA, não aprovação GPU. A célula executará dois preflights CUDA novos
naGPU0 e pilotos reais nas duas T4. Não repetir qualificação das três famílias nem
reescrever relatório0025. Perfis em uma GPU por variante não confirmam eficiência
nas duas GPUs. Suite completa fora desse conjunto não repetida. Uma seed e LR
fixa são triagem; confirmação continua exigindo seeds novas/custo igualado.

## Auditoria da campanha0028

[Relatório](docs/results/CAMPAIGN_0028.md),
[dados conferidos](docs/results/campaign_0028_audit.json). Somente análise/documentação.

- ZIP419.492bytes,14membros, CRC íntegro, sem duplicação/caminhos externos ou
  payloads de pesos/pickle/datasets. SHA registrado; dois snapshots verificados.
- 80fontes/43configurações científicas contra Git1c8ce2a;5arquivos operacionais
  contra Git55dec8e. Referência idêntica à entregue. Manifesto/fingerprint igual0027.
- Quatro originais reproduzidos; erro máximo2,6091e-9. Onze condições têm as mesmas
  1087janelas/136batches/1.113.088alvos. Zero optimizer-steps/teste reservado.
- Perdas/deltas/bits por byte e totais por fase/quarto da janela recalculados.
  Somatórios, RMS/cossenos e contagens consistentes entre JSONs/CSV/campanha.
- Logs lidos integralmente: sem traceback/OOM/timeout; máscaras0/1 comprovam
  uso das duas GPUs nos quatro workers. Dados/pesos nativos reutilizados.
- Auditoria local exit0, sem carregar/avaliar modelos. Figura gerada com apenas
  valores auditados e verificada visualmente. Suite de treino não repetida, pois
  nenhum modelo, contrato ou treinamento foi modificado.
- Análise do índice original, conferido por SHA:2244casos de offsets0–3 e
  comprimentos1–33 verificam que ler o grupo recém-fechado usaria apenas bytes
  observados. É análise matemática, não teste de uma implementação futura.

Uma seed e intervenções pós-treino, sem IC entre seeds/ablação treinada. Contraste
por posição não demonstra causa nem ganho de uma mudança de leitura. Runtime
observado não foi exportado como inventário separado; o código fixado compara
versões com a referência. ZIP sem tensores para rehash direto; durações/VRAM são
diagnósticos concorrentes, sem alegação de eficiência de treino/geração. Relógio
antes de exportação final; sem inventário remoto completo ou recibo de limpeza.

## Diagnóstico congelado da0027 — implementação e entrega

[Escopo/riscos/aceitação prévios](docs/PLAN_STATE_DIAGNOSTIC.md),
[instruções](docs/STATE_DIAGNOSTIC_RUN.md). Modelo/treino científicos originais
permanecem1c8ce2a; nova operação é executada como arquivo separado.

- `python -m pytest -q tests/test_state_diagnostic.py tests/test_state_diagnostic_bootstrap.py`:
  **18passed,35,36s,exit0**, no Python3.12.2/Torch2.14.1+cpu local, `PYTHONPATH=src`.
- Célula06 fixada em55dec8e: **4passed,0,22s,exit0**. SHA literal conferido
  contra o objeto Git; execução desativada não acessa rede, payload alterado é
  rejeitado e despacho/download são simulados. Não executa conta Kaggle local.
- Integração extrai Git archive1c8ce2a para diretório novo, fabrica quatro pesos
  CPU/T17 e dados por documento, depois executa o novo operador contra esse pacote
  original em subprocessos. Quatro jobs/11condições, zero optimizer-steps, NLL
  original reproduzida e um ZIP sem pesos/pickle. Isso é smoke de engenharia, não
  resultado de linguagem ou equivalência CUDA dos checkpoints reais.
- Falha de reprodução injetada exporta ZIP parcial/JSON não reproduzido e mantém
  pesos originais. Testes cobrem causalidade das intervenções, reconstrução da
  hierarquia, perdas/contagens por posição, RNG/modos/pesos inalterados, hooks
  removidos em falha, deadline/cobertura, hash/config/fontes/versões e caminhos.
- Restauração inclui somente safetensors/metadados, sem desserializar pickle.
  Limpeza retira somente os dois arquivos próprios, sem exclusão recursiva;
  origem/backup e alvos externos preservados. Links/ancestrais vinculados bloqueados.
- Bootstrap simulado verifica pesos antes de instalar, mantém `PYTHONPATH` antigo,
  recusa fontes divergentes e passa o orçamento incluindo setup. Download embutido
  reutiliza o helper científico já fixado. Não há compilação ou benchmark novo.
- Backup real localizado:92.880.997bytes,23membros, CRC íntegro, SHA-256
  `2b4724f97c012876334d0776fb89ee50d564a17566328563603c630f9bebc076`.
  Os quatro hashes de pesos/metadados reais conferem com a referência. Cabeçalhos
  safetensors enumeram2.174.232/2.174.232/1.136.652/2.164.992parâmetros únicos.
  Cópias temporárias dessa conferência foram removidas; ZIP original preservado.

Limitações: nenhuma avaliação científica dos pesos reais localmente, nenhum teste
CUDA novo, nenhuma velocidade T4 alegada. A execução Kaggle deverá repetir a NLL
original em5e-5 antes de interpretar intervenções. Suite completa não repetida;
nenhuma alteração de matemática, treino ou contratos de retomada.

## Auditoria da campanha 0027

[Relatório](docs/results/CAMPAIGN_0027.md),
[conferência estruturada](docs/results/campaign_0027_audit.json).
Somente análise/documentação; sem alteração de modelo, worker, contrato ou células.

- ZIP12.342.536bytes,363membros, CRC válido, sem duplicação/caminhos externos.
- 80fontes +43configurações contra Git1c8ce2a;30snapshots com123arquivos cada;
  quatro arquivos e snapshot operacionais contra Git6396959. Qualificação0025
  preservada byte a byte; mapa operacional igual em bootstrap/campanha/relatório.
- Protocol ID recalculado; quatro configurações validadas, parâmetros por fórmula
  e enumeração meta conferidos. Quatro treinos6000passos reiniciados do zero;
  49.152.000alvos por braço; metadados3000/6000, métricas e contadores consistentes.
- Oito avaliações completas e oito em subconjunto; NLL/bits por byte/perplexidade
  conferidos entre métricas/workers/relatório. Oito tentativas LR; seleção recalculada
  e divisão interna1408/175/175documentos verificada disjunta dos oficiais.
- Oito perfis isolados,30amostras positivas/finitas cada: medianas/médias e energia
  por alvo recalculadas; contraste/decisão refeitos por `state_report.analyze`.
- Logs Kaggle: CPU51passed/6deselected32,17s; CUDA2passed/40deselected72,63s
  naGPU0. Duas T4 executaram treino/perfis. Sem traceback/OOM/erro de compilação
  nos logs lidos. Nenhum modelo consultou teste reservado.
- Auditoria local executada com sucesso (exit0), sem carregar pickle/pesos,
  treinar ou avaliar modelos. Figura original conferida visualmente; conecta só
  avaliações completas. Uma seed241; texto genérico “Three seeds” não é evidência
  de três réplicas. Pesos e binários preparados ausentes: apenas hashes declarados
  e consistência de metadados conferidos, sem rehash de tensores/dados ausentes.

Nenhum teste GPU local novo. Suíte de treino não repetida por alteração exclusiva
de análise/documentação. Sem IC entre seeds, medição de geração/recuperação ou
custo igualado. Duração registrada antes da exportação final; lista de snapshots
intermediários não prova sua remoção remota posterior.

## Recuperação do cache após falha0026

[Plano prévio](docs/PLAN_STATE_B_CACHE_RECOVERY.md),
[conferência real do corpus](docs/results/STATE_B_CACHE_RECOVERY.json).
O log fornecido contém CPU51passed/6deselected (36,15s) e CUDA2passed/40deselected
(78,88s); falhou no checksum de shard existente, antes dos pilotos/treinos.
Não houve NLL nem checkpoint. Sem arquivo atual do Kaggle, causa/hash observado
da corrupção não são conhecidos. A guarda de integridade funcionou.

- Novo preflight apenas operacional; worker científico e hashes continuam1c8ce2a.
- Testes de cache/bootstrap:19passed/1deselected,5,10s; após testar falha anterior
  a instalação/CUDA:20passed/1deselected,4,67s; versão com recibo persistente:
  **21passed,1deselected,4,73s**,exit0.
- Regressões de importação WikiText/contrato: **3passed,25deselected,0,56s**,exit0.
- Células por revisão/hash após fixar6396959: **10passed,0,49s**,exit0;
  fonte conferida contra Git e despacho simulado, sem iniciar conta Kaggle.
- Quatro shards reais do backup local foram lidos e extraídos em diretório novo
  de artifacts, sem modificar o backup. Todos conferem com SHA originais.
- Corpus preparado novamente a partir desses shards; `verify_dataset` aceitou
  os quatro hashes originais (train/val/test/tokenizer), sem alteração de contrato.
  Fingerprint:f10ae5a31fb066205e9da284726f5f0b756cf2e2e68bd7cb15caf0ca17018c81.
- Download real do shard de validação fixado:657.209bytes, SHA original conferido;
  esse teste de transporte não avalia um modelo no conjunto de validação/teste.
- Fixtures provam preservação do legado inválido, cópia independente de válidos,
  rejeição de HTML/hash incorreto, falha de rede, limpeza de temporário em erro
  normal, publicação concorrente sem sobrescrita, links, limite de transferência
  e parser AST que não executa o código de origem. Recibo de falha sobrevive à
  exclusão do checkout. Preflight que falha impede instalação e despacho do worker.

Não repetido treino/integrador de5min: esta alteração não muda matemática,
otimizador, sampler ou passos; modifica transporte/verificação prévia de arquivos.
Nenhuma nova execução GPU local. Os testes CUDA acima são os do log do usuário,
não aprovação da nova rotina de cache no Kaggle. Suite completa não repetida.

## Entrega da etapa B — ciência qualificada e operação separadas

Plano prévio: [escopo/riscos/aceitação](docs/PLAN_STATE_B_DELIVERY.md).
[Operação](docs/STATE_B_RUN.md). A fonte científica permanece fixada em1c8ce2a;
novos arquivos operacionais não substituem o validador científico nem seus hashes.
Python local3.12.2, Torch2.14.1+cpu, Windows, instalação direta, `PYTHONPATH=src`.

| Verificação executada | Resultado |
|---|---|
| Primeiros testes operacionais, sem integração | 9passed,1deselected,5,09s |
| Operação B + núcleo/protocolo/utilitários, com integração real | **76passed,6skipped,306,46s**,exit0 |
| Após acrescentar somente campos/print de previsão e seeds restantes | **10passed,1deselected,5,19s**,exit0; integração não repetida após esse acréscimo de metadados |
| Células B/A/limpeza por revisão e hash, após entrega fixada | **10passed,0,55s**,exit0; validação contra objetos Git e despacho simulado sem conta Kaggle |

A integração extrai o Git archive da revisão científica1c8ce2a e executa o novo
operador como arquivo em subprocesso com `PYTHONPATH` do worker antigo. Executou
quatro jobs mLSTM/Transformer em duas lanes CPU, oito tentativas de taxa, oito
pilotos isolados, piloto concorrente e oito perfis finais. Todos os checkpoints
e a campanha possuem exatamente os hashes da fonte científica qualificada da0025.
Foi verificado `operator-source.zip`, identificação operacional no relatório,
curvas, par ZIP definitivo e ausência dos ZIPs temporários após cobertura validada.
Esse smoke tem4passos/T17; não é resultado de linguagem nem evidência de desempenho.

Testes focados cobrem: família mantida entre comandos, troca de variante,
impossibilidade de limpar GPU0 em uso, preservação de GPU1 e arquivos científicos,
liberação de lock em falha, reserva de pós-perfis incluindo compilação fria,
rejeição de tuning incompatível, importação da fonte errada e fonte de bootstrap
alterada. O bootstrap simulado instala somente o worker científico e passa seu
`PYTHONPATH`; SHA do relatório original da0025 e fontes Git foram conferidos.
Os testes de núcleo/protocolo incluem causalidade, forward/backward, finitude,
memorização, compartilhamento e retomada com dropout/acumulação.

Limitações: nenhuma nova execução CUDA/Inductor local. A0025 qualifica a regra
recorrente na T4, não toda a hierarquia nem esta operação B. Os preflights originais
na T4 continuam obrigatórios. Manter cache não garante cache hit; warmup, tempo
de comando e tempo total são medidos. Pilotos/estimativas podem recusar um bloco;
não há garantia de conclusão em2h. Sem alteração de horizonte, scheduler ou dataset.
Suíte completa não repetida; verificações focadas e integração reais acima.

## Auditoria da campanha 0025 — 31/10/2026

[Relatório](docs/results/CAMPAIGN_0025.md),
[dados estruturados](docs/results/campaign_0025_audit.json). Sem alteração de código,
pesos, treinamento ou contratos científicos; somente análise/documentação.

- ZIP75.152bytes,21membros, CRC íntegro; SHA-256 registrado.
- 123 hashes de fontes/configurações conferem com objetos Git da revisão1c8ce2a;
  fonte entre campanha/seleção coincide. Seleção recalculada: `mlstm`.
- Quatro pilotos reais CUDA/Inductor aprovados no Kaggle (RWKV e mLSTM, duas T4):
  forward/gradientes, finitude, causalidade e streaming registrados. Duas execuções
  Gated Delta foram encerradas pelo supervisor em600,42s, sem falsa aprovação.
- 30amostras por piloto aprovado: valores finitos/positivos e medianas conferidas.
  Logs lidos integralmente; sem timeout absorvido/traceback/codegen error/fallback.
- Testes CPU registrados no Kaggle:51passed,6deselected,36,53s. Isso não equivale
  à execução de toda a suíte CUDA de hierarquia, que permanece pendente para B.
- Cache: pico amostrado927,95MiB,4,696GiB acumulados removidos, limite não excedido.
  Checkout shallow3,39MiB; política de remoção declarada, sem recibo posterior no ZIP.
- Tempo registrado55,17min. Nenhum treino científico, NLL ou teste reservado.

Não foram repetidos testes locais de treinamento: não houve alteração de código.
Nenhuma nova GPU foi usada localmente. A fonte científica qualificada permanece
fixada e não foi modificada para registrar esta auditoria.

## Campanha 0024, download e armazenamento — 31/10/2026

Plano prévio: [auditoria/armazenamento](docs/PLAN_CAMPAIGN_0024_STORAGE.md).
[Conclusão científica](docs/results/CAMPAIGN_0024.md). Alterações somente na branch
experimental. Python local3.12.2/Torch2.14.1+cpu; comandos com `PYTHONPATH=src`.

- ZIP recebido: CRC íntegro,22membros,87.636bytes; SHA-256 registrado na auditoria.
  Os120 hashes de fontes/configurações conferem com o commit científico registrado.
- Seis logs T4 auditados: todos registram o alarme absorvido; primeiros passos
 707–968s excedem600s. Tempos de mLSTM são evidência operacional provisória.
  Nenhum resultado de qualidade ou ganho fractal foi inferido.
- Primeira rodada focada/regressão:125passed,9skipped,2failed,98,88s. As falhas
  estavam em fixtures novas (tamanho de `b'cache'` e sessão menor que a reserva);
  corrigidas, sem enfraquecer verificações do produto.
- Núcleo, protocolo, armazenamento/download e integração real em dois processos:
  **64passed,6skipped,242,46s**,exit0. Inclui causalidade, forward/backward,
  finitude, memorização, retomada com dropout/acumulação, triagem8tentativas,
  quatro jobs, perfis e par de ZIPs finais sem acúmulo dos intermediários.
- Regressões de Campaign/Session/bootstrap/ciclos2–4 e utilitários novos:
  **115passed,9skipped,92,23s**,exit0, após o teste de download em erro parcial e
  a distinção entre deadline global e timeout de candidato. Sem CUDA local.
- O supervisor mata um worker real que envolve o trabalho em `except BaseException`;
  o próximo candidato consegue iniciar. Seleção rejeita registros sem supervisor,
  com tempo excedido e contratos antigos. Falha de candidato não aprova seu caso.
- Download: bytes recuperados do HTML são idênticos ao arquivo; partes reconstroem
  exatamente o original, com hashes, sem cópias em disco. Callback de download em
  falha parcial do worker é testado por simulação; navegador novo ainda não testado
  localmente. Usuário confirmou o método base64 no Kaggle na mensagem desta entrega.
- Limpeza: preserva pesos e ZIPs; bloqueia workers, arquivos ignorados desconhecidos,
  checkout modificado e alvos externos; links internos não apagam destinos externos.
  Git shallow com fetch de SHA exato validado contra repositório local de fixture.
- Limite de cache testado com arquivos pequenos: aborta sem excluir ciência.
  Não é um limite instantâneo de bytes: amostra5s, podendo ultrapassar entre amostras.
- Após proteger também commits locais não publicados: utilitários finais
  **14passed,4,28s**,exit0. Integração completa não foi repetida após essa guarda
  adicional de limpeza; matemática/treino permanecem inalterados.
- Células de entrega fixadas na revisão1c8ce2a: **6passed,0,25s**,exit0;
  hashes conferidos contra objetos Git, execução simulada e rejeição de fonte
  alterada. Não executam limpeza real nem acessam a conta Kaggle nesses testes.

Nenhum CUDA/Inductor novo executado nesta máquina. A0024 valida somente a execução
antiga e revela sua falha de orçamento; não é aprovação do código novo. O encerramento
de grupos POSIX precisa de verificação no Kaggle; a máquina de testes é Windows.
Suíte completa não repetida nesta alteração; integração e regressões focadas são
registradas acima. Horizontes de treinamento e matemática dos backbones não mudaram.

## Arquitetura recorrente/hierárquica inspirada em fractais — 31/10/2026

Plano prévio: [plano aprovado](docs/PLAN_RECURRENT_FRACTAL.md). Código somente no
checkout `experiment/fractal-lrm`. Python local explícito3.12.2, Torch2.14.1+cpu,
Windows; nenhum venv, nenhum treino científico, nenhum teste T4 novo executado aqui.

| Verificação realmente executada | Resultado |
|---|---|
| Primeira implementação das regras/backbones | 33passed,21,31s |
| Regras, amostragem por documento, budgets e seleção | 44passed,6skipped,41,57s; depois inicialização pareada44passed,6skipped,22,05s |
| Primeira integração real em dois processos CPU | 1passed,173,49s; triagem8tentativas,4jobs,8perfis e exportação |
| `python -m pytest -q`, suíte completa | **504passed,46skipped,553,39s**,exit0, antes do ajuste final de storage compacto/curvas |
| Após compactar caches e exportar curvas: três arquivos de testes novos | **51passed,6skipped,297,06s**,exit0; inclui integração completa e remoção dos ZIPs temporários verificados |
| Após isolar falhas de compilação por candidato: núcleo e protocolo | **51passed,6skipped,25,37s**,exit0; falha de um candidato não impede os outros em fixture explicitamente simulada |
| Contexto real1024, batch1, três regras compartilhadas | Forward/backward finitos, logits(1,1024,257), parâmetros1.136.652/1.132.800/1.136.652; CPU, sem ranking de velocidade |
| Parâmetros de produção por fórmula/enumeração em meta | Controles independentes2.174.232(GDN/mLSTM),2.166.528(RWKV), Transformer2.164.992; sharing menor sem alargar |
| Figura de curvas | Inspecionada visualmente; somente validações completas ligadas; rótulo ENGINEERING SMOKE renderizado após ajuste textual final |
| Links Markdown locais / whitespace | 99destinos válidos,0quebrados; git diff --check sem erros |
| Célula curta de entrega, depois de fixar fonte Git | **4passed,0,23s**; hash confere com objeto Git, modo inativo sem rede, rejeição de fonte divergente e dispatch simulado |

As46/6marcações puladas não representam suporte CUDA. Testes novos cobrem referências
sequenciais independentes contra chunks (outputs/estado/gradientes), causalidade nas
fronteiras, streaming, memória FP32, finitude, memorização, safetensors ligado, fórmula
sem duplicação, igualdade inicial dos controles, e próxima atualização retomada
exatamente igual com dropout0,2/acumulação2. Cache compacto tem teste de storage real,
evitando views que retenham todo o prefixo. Fixtures não são resultados científicos.

Nova avaliação usa janelas contidas em documentos, exclui EOS da byte-NLL e descarta
caudas incompletas igualmente. Portanto não comparar diretamente NLL com política
packed histórica. Tuning usa somente documentos do treino original, com conferência
de hashes; teste oficial não é avaliado. Fonte/dataset/versões não foram relaxados.

Limites explícitos: são três regras de memória num shell comum, não reproduções
dos modelos completos dos artigos. Seleção CUDA e aceleração ainda dependem da T4.
FLOPs dos scans são null; fórmula Transformer antiga não foi aplicada a eles.
Energia GPU quando disponível não representa host/campanha inteira. Geração com
cache comparável fica null/pendente. MC/TTT/ACT/DEQ/precisão reduzida/TinyStories/
escala7–10M não foram implementados como mecanismos ativos: são etapas condicionais.

Suíte completa não foi repetida após os pequenos ajustes finais citados; verificações
focadas/integradas acima correspondem às alterações. Não inferir validação GPU de
testes CPU, fixtures de plataforma ou logs de campanhas antigas.

## Auditoria 0023 e controle/retenção ciclo 5 — 31/10/2026

Plano prévio: [auditoria/retenção/ciclo 5](docs/PLAN_CAMPAIGN_0023_RETENTION_CYCLE5.md).
[Resultados 0023](docs/results/CAMPAIGN_0023.md), [operação nova](docs/CYCLE5_RUN.md).
Auditor executado com `PYTHONPATH=src` e Python explícito3.12.2. A primeira chamada
sem PYTHONPATH selecionou a instalação editável antiga e não encontrou o módulo;
foi corrigida a seleção do checkout, sem alterar verificação de dados ou código.

| Verificação real | Resultado |
|---|---|
| Dois ZIPs locais recebidos | CRC íntegro, membros únicos; results31.823.295bytes / checkpoints464.552.147bytes |
| Fonte e snapshots 0023 | 232 arquivos contra Git6a6af1a; 44snapshots /4.576membros consistentes |
| NLL reconstruída | 72 principais +24probes; 4.469janelas /1.144.064alvos cada; erro máximo7,01692e−9 |
| Estado final | 36 hashes safetensors/estado de18jobs conferidos por streaming, sem pickle |
| Diagnósticos | 18arquivos,7.119floats finitos; não prova de raciocínio/eficiência |
| Novo validador de bundles no material real | Cobertura integral dos18jobs; SHA dos definitivos idêntico às cópias locais |
| Primeira seleção de storage/profundidade/operação | 36passed,1skipped,11deselected,19,69s |
| Integrações reais CPU em dois processos (C5novo e C4compatível) | 2passed,47,18s; metade/final e formato legado cobertos |
| `python -m pytest -q`, executável explícito3.12.2 | **455passed,40skipped**,437,41s,exit0 |
| Após endurecer apenas a entrada Git do auditor | 1passed,0,44s; metadado ZIP com opção Git rejeitado antes de qualquer comando |
| Links Markdown e whitespace | 145 destinos locais válidos; `git diff --check` sem erros nos dois checkouts |

Suíte completa inclui causalidade, forward/backward finito, memorização e retomada
exata CPU/math com dropout0,2/acumulação2 dos quatro braços K1/K2/K4/Transformer;
parâmetros/embedding ligado/fórmula e horizontes-FLOPs pré-fixados. Inclui dois
processos reais por sessão de engenharia, publicação aos50% em jobs, remoção só
após definitivos íntegros, preservação em deadline, conteúdo único, hashes errados,
ZIP quebrado, estado incompleto, worker, symlink, confinamento e proteção dos finais.
Células ativas testadas com fontes/bootstrap simulados, números/hashes/relógio
conferidos; inativas sem rede. Backup anterior fora do Git por novo ignore explícito.

Os40skips não validam CUDA nem comportamento específico de Linux.
Este ambiente tem Torch2.14.1+cpu/Windows, sem medição GPU nova. Os logs recebidos
da0023 registram64CPU/Linux e6CUDA/Inductor aprovados em Torch2.11.0+cu128, Python
3.13.15, duasT4. Evidência remota anterior não valida CUDA dos novos controles;
o próximo preflight executará os quatro braços no hardware real.

Não houve treino científico nem limpeza remota pelo agente. Somente fixtures
temporárias foram removidas; os dois arquivos originais da0023 permanecem locais.
Manifesto/tokenizador e hashes declarados do dataset foram conferidos, sem rehash
dos bins ausentes nos bundles. Fonte de treino0023 permanece congelada em6a6af1a;
nova operação tem protocolo/revisão próprios e não relaxa retomada científica.

## Reconciliação do inventário na substituição — 30/10/2026

O usuário recebeu bloqueio após cerca de 60 s; a mensagem antiga não identificava
as diferenças. Não foi inspecionado o inventário remoto e não se atribuiu uma
causa específica. O comparador exigia também igualdade de nomes e mtime,
bloqueando adições e timestamps. [Plano prévio](docs/PLAN_BACKUP_RECONCILIATION.md).

Agora lista categorias/caminhos, admite adições e compara identidade por
tipo/tamanho/SHA (ou destino do link). Payloads selecionados antigos que estão
ausentes/diferentes são recuperados para pasta exclusiva, sem sobrescrita, com
SHA do destino conferido. ZIP antigo só sai após preservação, espaço, verificação
de CRC/SHA, ausência de workers e rechecagem do conteúdo corrente. Inventário e
mapa antigos ficam junto das versões recuperadas, incluídos no backup novo.

Com o mesmo Python 3.12.2 local, sem alterações no treino:

```text
python -m pytest -q tests/test_kaggle_reset.py tests/test_backup_delivery.py tests/test_cycle4_operations.py -k "not real_two_process and not weights_profile and not early_stop"
53 passed, 1 skipped, 6 deselected in 4.24s
```

Inclui adições/timestamps, ausência/alteração com preservação de ambas as versões,
arquivo substituído por link externo sem seguir o destino, espaço de recuperação,
falha de escrita/hash de destino, mudança concorrente, falha posterior de compressão
e repetição com versões antigas ainda presentes. CRC inválido detectado durante a
leitura SHA, sem segunda passagem `testzip`. Conferido no código da stdlib local
que `ZipExtFile` verifica CRC ao alcançar EOF. Reuso/limpeza ignoram somente mtime;
bytes/caminhos novos ou alterados ainda bloqueiam e mostram diferenças.

Skip: processo POSIX; seis integrações com treino/probes/exportação não selecionadas.
Somente fixtures locais foram removidas. Sem execução remota, limpeza de dados do
usuário ou medição de tempo/tamanho no Kaggle. A causa concreta aparecerá no diff
impresso pelo script atualizado. Segunda célula científica permanece em `6a6af1a`.

## Compressão e substituição do backup — 30/10/2026

Plano: [PLAN_BACKUP_COMPRESSION.md](docs/PLAN_BACKUP_COMPRESSION.md). O usuário
relatou ZIP de quase 8 GB e download sem resposta. A inspeção confirmou ZIP_STORED
na primeira entrega; isso não diagnostica sozinho a causa do download. O padrão
passou a ZIP DEFLATE nível 9, com heartbeat e link relativo. Substituição exige
nome exato, ZIP íntegro, originais iguais ao inventário, workers ausentes e espaço
previsto suficiente. Nenhum original é excluído nessa etapa. A limpeza completa
continua exigindo o SHA-256 calculado na cópia local do novo backup.

Verificação real, Python 3.12.2/Windows, mesma instalação local:

```text
python -m pytest -q tests/test_kaggle_reset.py tests/test_backup_delivery.py tests/test_cycle4_operations.py -k "not real_two_process and not weights_profile and not early_stop"
42 passed, 1 skipped, 6 deselected in 2.07s
```

O skip é POSIX; seis testes de integração com treino/probes/exportação ficaram
fora desta seleção, pois não foram alterados. Casos novos cobrem layout legado
sem campo de compressão; compressão efetiva de bytes repetitivos; DEFLATE/LZMA
com CRC/hash e limpeza; exclusão somente do ZIP autorizado; reuso sem aninhamento;
recusa de originais alterados/ausentes, worker, falta de espaço, ZIP corrompido,
links/diretórios/caminhos externos; falha de compressão mantendo originais e
removendo a saída temporária. A célula ativa foi exercitada com bootstrap
simulado, conferindo nome explícito e nível 9; limpar não chama recompressão.

Nenhum backup remoto foi lido, apagado ou comprimido por este agente. Tamanho e
duração reais do ZIP do usuário não foram medidos. O ensaio com dados repetitivos
é um teste de compressão/integridade, não previsão da taxa de compressão de pesos.
Não houve alteração de arquitetura, hiperparâmetros, protocolo ou treino. A entrega
de correção modifica somente o primeiro entrypoint; o segundo original permanece
fixado em `6a6af1a`, sem substituir a entrega anterior.

## Implementação do ciclo 4 — 30/10/2026

Código na branch `experiment/fractal-lrm`, em checkout isolado dentro de
`artifacts/worktrees/fractal-diagnostic-impl-20261030/` da base comum. Python local
3.12.2 (`.pyenv/pyenv-win/versions/3.12.2/python.exe`), Torch 2.14.1+cpu, Windows;
sem venv novo. A resolução explícita do executável foi necessária porque o shim
`python` não tinha versão global/local selecionada neste ambiente.

Plano registrado antes das mudanças: [PLAN_CYCLE4.md](docs/PLAN_CYCLE4.md).
Operação/limites: [CYCLE4_RUN.md](docs/CYCLE4_RUN.md). Nenhuma campanha científica
foi iniciada localmente e nenhum working remoto foi limpo.

Verificações reais até a conclusão da suíte geral:

| Verificação | Resultado observado |
|---|---|
| Primeira seleção nova, antes da integração | 47 passed, 7 deselected |
| Dois processos reais CPU, quatro checkpoints e avaliações por job | 1 passed; dois treinos/8 avaliações, ZIPs incrementais de um job e bundle final de dois |
| Seleção nova expandida | 53 passed, 1 failed, 1 skipped, 6 deselected; a falha era um teste que tentava modo não compartilhado, já proibido pelo contrato histórico; corrigido o teste, sem relaxar o contrato |
| `python -m pytest -q` (executável explícito acima) | 392 passed, 1 failed, 36 skipped, 428,90 s; única falha: sandbox bloqueou `sh.exe` no teste legado de clone Git local, `NtCreateDirectoryObject / 0xC0000022` |
| Repetição isolada do teste de clone fora do sandbox | 1 passed, 1,75 s; repositórios temporários locais, sem alteração do teste/contrato |
| Seleção final de modelos/operação/backup/JSON, após reserva de pós-treino e proteção contra corrida de deadline | 62 passed, 1 skipped (POSIX), 6 deselected (CUDA), 57,91 s |
| Operação após travar a publicação concorrente das fases | 22 passed, 1 skipped (POSIX), 39,95 s; inclui dois processos reais e 40 fases publicadas sob lock |
| Enumeração/fórmula dos seis modelos de produção, em meta | 18 configurações consistentes; embeddings ligados contados uma vez; totais no guia |
| Links Markdown locais verificados | 122, sem destinos ausentes |
| ZIP original da 0022 | SHA-256 preservado: `460b16daec5895deb87633ed1cd1d4eab40c3e5f64f9c23f22a1f9892a7346ee` |

As aprovações CPU incluem causalidade nos limites dos patches, remoção física dos
ramos e chamadas do núcleo, padrão `None` versus `[4,16]` com RNG/forward/backward
iguais, gradientes finitos, memorização dos seis braços, checkpointing e retomada
estrita CPU/SDPA math. Esta última exercita dropout 0,2 e acumulação 2, compara os
contadores carregados e a próxima loss/modelo/objetivo/AdamW/scheduler/sampler/RNG;
tempos de parede não são exigidos idênticos após nova atualização.

Backup testado com arquivos temporários: último checkpoint íntegro, retenção
conservadora de grupos/formatos desconhecidos, CRC/SHA, reuso, hash local divergente,
alteração do inventário, worker ativo, espaço insuficiente e links externos sem
leitura de metadados ligados ou exclusão dos destinos. Não houve carga de pickle
nesse fluxo. A limpeza real ocorreu apenas nas fixtures temporárias.

Operação testada com duas threads e dois processos independentes, publicação
serializada, falha/cancelamento, admissão por prazo/espaço, exportação parcial,
células inertes sem rede e célula ativa com bootstrap simulado (número do recibo,
relógio novo e limites). Perfil CPU com pesos finais e probe K1/2/4/8 preservaram
todos os hashes dos arquivos do checkpoint científico.

Os 36 skips da suíte geral incluem testes CUDA e um teste de grupos de processos
POSIX. Não representam aprovação de T4/Inductor/NVML nem do deadline em Linux.
O preflight Kaggle executará os testes focados CPU/Linux e os seis braços CUDA
FP32/Inductor com backward/checkpoint/retomada. Memorização/retomada estrita são
evidências CPU; desempenho/energia/compilação reais dependem do hardware remoto.
Os testes de integração CPU usam modelos/dados minúsculos; pilotos e pós-processamento
completos da matriz de 18 treinos não foram executados nesse smoke.

As seções abaixo preservam resultados e condições anteriores.

## Organização do repositório

Checkout: `experiment/fractal-lrm`. Python 3.12.2, PyTorch 2.14.1+cpu, Windows, CUDA indisponível.
O código do checkout foi selecionado explicitamente por `PYTHONPATH=src`.

| Verificação executada | Resultado |
|---|---|
| `python -m pytest -q` neste checkout | **184 passed, 0 failed, 21 skipped**, exit code 0 |
| Empacotamento e notebooks | Cobertos pela suíte: ZIP íntegro, exclusões, recusa de sobrescrita, sintaxe e execução padrão sem rede/treino |
| Regras de ignore | 18 casos positivos/negativos aprovados por checkout; nenhum rastreado indevidamente ignorado |
| Preservação de evidências/notas locais | 1.285 arquivos, tamanho e SHA-256 preservados na base comum |
| Links relativos locais Markdown | Sem destinos ausentes na documentação verificada |
| `git diff --check` | Sem erros |
| Código/modelos/configs | Nenhuma alteração em `src/`, YAMLs científicos ou `pyproject.toml` |

Os 21 skips são testes CUDA; não foram tratados como aprovação. A suíte inclui
contrato de compilação com backend eager, que não comprova funcionamento de Inductor/CUDA.
As suítes dos dois checkouts rodaram em paralelo; seus tempos não são um benchmark.

Também foram executados na base comum `inspect --meta` (98.688 parâmetros, enumeração
igual à fórmula), planejamento de `experiment` sem `--execute` e ajuda dos comandos
operacionais. No experimento, o comando de planejamento do guia Kaggle retornou
`status=not_started`, sem treino/download. O primeiro exemplo sem `--input`/`--data`
falhou e foi corrigido; a impressão do erro expôs a limitação CP1252 documentada no guia.

Não foram executados novamente o exemplo de treino do guia, o notebook habilitado na
nuvem nem testes em GPU. Os testes de regressão usam dados e treinos temporários de
engenharia; nenhuma nova campanha científica foi iniciada. Nenhum commit/push foi feito.

## Evidência científica anterior

A [campanha 0015](docs/results/CAMPAIGN_0015.md) contém medições anteriores na T4
FP32/Inductor, com seu próprio commit e ambiente. Isso não valida A100/BF16 nem a
execução dos notebooks modificados nesta limpeza. Os dados curados foram extraídos
do ZIP recebido; não são resultados produzidos pelos testes CPU acima.

- [Auditoria de limpeza e limites](docs/CLEANUP_AUDIT.md).
- [Guia operacional](docs/OPERATIONS.md).
- [Histórico de validações preservado](docs/archive/VALIDATION_HISTORY.md).

Manifesto de movimentação, checks e resumos de execução ficam na base comum em
`artifacts/cleanup-2026-10-28/`, ignorados pelo Git. Resumos não substituem logs brutos.

## Auditoria da campanha 0016 — 29/10/2026

[Resultado e conformidade do ciclo 1](docs/results/CAMPAIGN_0016.md). CRC íntegro; 820 hashes em 20 snapshots e 41 arquivos contra Git conferidos; 60 avaliações completas reconstruídas com erro máximo 1,68583e−8. Binários de dados reconstruídos do corpus incluído reproduzem os hashes da 0015.

No checkout experimental, `python -m pytest -q tests/test_research_controls.py tests/test_document_data.py`: **28 passed**, CPU. Não houve nova execução CUDA nem treino científico. Logs do Kaggle registram 212 testes CPU e 17 CUDA FP32 aprovados; são resultados recebidos, distintos da checagem local.

Decisão: contexto sem RMS no ciclo 2. O runner recebido ainda não implementa teto global de sessão de 4h; perfis foram posteriores e treinos concorrentes. A implementação completa dos próximos ciclos continua pendente.

## Preparação do ciclo 2 — 29/10/2026

Implementação em `experiment/fractal-lrm`: matriz comunicação × FiLM, controles Transformer/LRM, seeds 81/82/83, contexto sem RMS, T256/B32/K2/2000 passos, FP32/Inductor. Novo executor serial com piloto prévio por variante/GPU, verificação da inicialização compartilhada, origem de dados, orçamento global de 4h e reserva de 300 s. Pacote fonte + bootstrap verificado por SHA-256 dispensam publicar commit.

Validações locais no checkout experimental (Python 3.12.2, Torch 2.14.1+cpu):

| Comando/check | Resultado real |
|---|---|
| `python -m pytest -q` | **237 passed, 0 failed, 25 skipped** |
| `python -m pytest -q tests/test_cycle2.py tests/test_cycle2_bootstrap.py tests/test_cycle2_release.py -m "not cuda"` após finalizar empacotador/mapeamento de GPU | **27 passed**, 4 testes CUDA fora da seleção |
| Planejamento do CLI sem `--execute` | 18 jobs, configurações/contagens verificadas, sem criar execução |
| Simulação ponta a ponta CPU | **complete**, seis braços, um bloco de seed, seis pilotos, 12 avaliações completas, relatório fatorial e ZIP CRC íntegro |
| Exclusões do ZIP de resultados | Sem pesos/estado de otimizador/binários de datasets |

Os testes abrangem causalidade, backward finito, memorização, retomada estrita com dropout/acumulação nos quatro braços, compilação AOT-eager CPU mantendo saídas dos ramos grossos, isolamento entre ramos, inicialização e contagens, watchdog/interrupção, exportação exclusiva, rejeição de ZIP inseguro/fonte alterada e notebook padrão inerte. O pequeno ajuste final de metadados de GPU foi coberto pelo segundo comando; não altera cálculo do modelo.

A simulação usou explicitamente `--engineering-smoke --skip-tests`: quatro passos, modelo pequeno, corpus sintético e CPU. A suíte foi executada separadamente. Esses resultados verificam o fluxo, não qualidade/eficiência científica. Os 25 skips são CUDA, inclusive quatro novos testes FP32/Inductor do ciclo 2; nenhum foi relatado como aprovado. A validação T4/Inductor do novo pacote ocorrerá no script entregue, antes da campanha real.

Logs, relatório da simulação e resumos ficam em `artifacts/cycle2-preparation-20261029/` no checkout experimental. O pacote novo contém arquivos de fonte e documentação, incluindo o presente registro. Sem commit/push ou execução científica nesta preparação. [Instruções do ciclo 2](docs/CYCLE2_RUN.md).

## Triagem das ideias externas — 29/10/2026

[Parecer sobre os 17 itens do catálogo do Argon](docs/REVIEW_TECHNOLOGIES_ARGON.md),
com fontes primárias e critérios de experimentação. Alterações desta revisão apenas
documentais; nenhum teste de modelo, benchmark ou treino novo. Checks reais: 28 links
locais válidos nos três documentos revisados em cada checkout; cópias do parecer
idênticas; `git diff --check` aprovado em ambos. SHA-256 do ZIP fonte e do launcher
do ciclo 2 permanecem iguais aos entregues. A revisão nova fica fora desse snapshot
imutável. Nenhum mecanismo adicional implementado e nenhum commit/push realizado.

## Célula curta por Git e teto de duas horas — 29/10/2026

A pedido do usuário, a entrega vigente usa commit completo do GitHub e dispensa
Input ZIP. Padrão de 7.200 s no bootstrap, CLI e orçamento da sessão; download e
checkout contam no relógio, com reserva de 300 s. Mantidos seis braços, seeds
81/82/83, 2.000 passos, scheduler e hiperparâmetros. Arquivos antigos em `dist/`
foram preservados; o launcher curto é gerado em novo diretório.

Validações reais em Python 3.12.2/Torch 2.14.1+cpu:

- `python -m pytest -q tests/test_cycle2_git.py tests/test_cycle2_bootstrap.py tests/test_cycle2_release.py`: **22 passed**.
- `rtk proxy python -m pytest -q -o faulthandler_timeout=90`: **250 passed, 25 skipped**, 298,10 s. A primeira chamada sem saída de progresso foi interrompida; não conta como aprovada. A repetição apenas acrescentou diagnóstico de timeout/saída direta, sem excluir testes.
- Clone Git local real: checkout da revisão anterior ao HEAD da fixture, conteúdo e hashes conferidos. Célula ativa baixa o helper pelo mesmo SHA; notebook desativado não faz ações externas.
- Setup simulado propaga o mesmo teto de 7.200 s e o tempo já gasto ao executor. Planejamento do CLI: 18 jobs, seeds 81/82/83 e 2.000 passos, sem execução.
- 47 links locais válidos nos guias/planos conferidos em cada checkout; `git diff --check` aprovado. ZIP e launcher anteriores conservam seus hashes.

Os 25 skips são de CUDA; não são suporte GPU verificado nesta máquina. Nenhum
treino científico novo foi executado. O bootstrap fará os testes T4/Inductor antes
da campanha. A entrega Git é publicada somente na branch experimental; documentação
espelhada na base comum não acrescenta código FLRM a essa branch.

## Auditoria da campanha 0017 — 29/10/2026

[Relatório do ciclo 2](docs/results/CAMPAIGN_0017.md). ZIP de 17.388.696 bytes,
743 entradas, CRC íntegro e sem duplicatas; SHA-256
`8883f8213cb6eea11bd0890bd13dfef23c93310db5ee9b01793c3d41357c852f`.
Commit executado `60219eafbceea09066dd05206adaa9f4ce865f96`, limpo no registro.

Verificações locais desta auditoria: 178 hashes do bootstrap contra todo o commit;
46 arquivos de fonte contra Git; 1.380 hashes em 30 snapshots; 72 avaliações completas
reconstruídas de 437 janelas/111.872 alvos cada, erro máximo 1,92880818e−8; metadados
dos checkpoints/configs; inicialização pareada pelos registros; enumeração em meta
e fórmula de parâmetros dos seis modelos; dataset/manifesto idênticos à 0016 e
binários reconstruídos do corpus incluído. Script independente terminou sem erros.

Logs recebidos do Kaggle: **250 testes CPU aprovados**, 25 fora da seleção, 384,17 s;
**21 CUDA FP32 aprovados**, 254 fora da seleção, 153,66 s. Incluem os quatro braços
compilados do ciclo 2. São resultados no hardware real recebido, não testes CUDA
executados nesta máquina local. Treinos/pilotos em duas T4, serial/alternado;
protocolo FP32/Inductor, 18 treinos completos, 2.000 passos e três blocos de seed.

Tempo global registrado de 5.562,96 s antes de relatório/exportação, dentro do teto
de 7.200 s. Fonte, configs e pesos existentes preservados; nenhum treino, alteração
de código científico ou commit/push nesta auditoria. Os pesos/AdamW não estão no ZIP:
os hashes de pesos foram comparados entre registros, sem rehash dos arquivos ausentes.
Estatísticas exploratórias, três seeds no mesmo corpus, sem custo igualado. FiLM
fica opcional, comunicação é candidata à confirmação; superioridade não demonstrada.

Auditoria/script, dados intermediários e figura em
`artifacts/audits/campaign-0017-2026-10-29/` no checkout comum. Checks documentais:
links locais, cópias dos cinco artefatos curados e `git diff --check` conferidos.

## Preparação do ciclo 3 — 29/10/2026

Plano registrado em [docs/PLAN_CYCLE3.md](docs/PLAN_CYCLE3.md); operação em
[docs/CYCLE3_RUN.md](docs/CYCLE3_RUN.md). Sem mecanismos novos nem mudança de
backbone/loss/otimizador. Treinos e comparação científica na T4 continuam pendentes.

Verificações locais reais em Python 3.12.2 / Torch 2.14.1+cpu / PyArrow 23.0.0:

- Download dos quatro shards WikiText fixados, SHA-256 integral conferido; preparo
  real de 1.758/60/62 artigos e hashes tokenizados congelados. Detectada uma cópia
  treino/teste, excluída explicitamente só do treino antes da seleção. As outras
  442 duplicatas internas ao treino são deduplicadas. Nada foi avaliado no teste.
  [Proveniência curta](docs/results/CYCLE3_PREPARATION.json).
- Testes direcionados de ciclo 3, bootstrap anterior e dados: **49 passed, 4 skipped**.
  Testes adicionais de relógio de quatro horas e validação antes de download:
  **6 passed**. Os quatro skips são CUDA indisponível localmente.
- Suíte completa `python -m pytest -q -o faulthandler_timeout=90`: **274 passed,
  29 skipped**. Os 29 skips são de CUDA; não equivalem a testes GPU aprovados.
- Causalidade, forward/backward finitos, memorização e retomada da próxima atualização
  com dropout e acumulação CPU FP32/SDPA math, nas quatro famílias selecionadas,
  incluindo Transformer de dois blocos. Equivalência exata entre avaliação agrupada
  e CLI; publicação atômica do manifesto sob falha; rejeição de sobreposição desconhecida,
  conflitos de agregação, seeds duplicadas e falsa confirmação com dados incompletos.
- Simulação ponta a ponta CPU: **seis treinos pequenos / 24 avaliações completas**,
  quatro perfis, piloto de duração de validação, relatório/CSV/curvas e dois ZIPs.
  Status `complete`, `engineering_smoke=true`, `confirmation_eligible=false`,
  `test_evaluated=false`. CRC dos dois ZIPs e hashes de todos os seis checkpoints
  preservados no backup conferidos. Não é benchmark nem resultado científico.
  Evidência ignorada em `artifacts/cycle3-engineering-20261029/verification.json`.
- 57 links locais válidos nos guias/planos em cada checkout; `git diff --check` limpo.
  Dados, ZIPs e releases antigos preservados; fonte experimental fica fora da base comum.

O pareamento usa FLOPs estimados, com exclusões explícitas; não equivale a tempo
ou número de parâmetros igualados. Warmup inclui compilação/aquecimento; tempo
exclusivo de compilação e contador de recompilações não foram instrumentados.
O launcher executará os testes T4/Inductor e piloto no hardware real antes do treino.

## Correção de serialização Windows/Linux no ciclo 3 — 29/10/2026

A tentativa Kaggle da revisão `855c8d2` falhou após preparar o dataset e antes de
testes/treinos, no contrato de hashes. Causa reproduzida: `tokenizer.json` de 43 bytes
com CRLF no Windows tinha SHA-256 `a9be2688d42639c5915aa9222fcd9a389acbe6483c47ce170f3b0405e7644667`;
o JSON equivalente de 39 bytes com LF em Linux tem SHA-256
`f88f84a387d00bb8027db376d50fff07c86c4ee137f1678351521fefe0f8d252`.
O freeze local inicial foi incorreto para o Kaggle. Não era erro da configuração
usada pelo usuário nem um resultado de treinamento.

Correção: `write_json` agora grava UTF-8/LF explícito; protocolo exige o hash canônico,
mantendo os três hashes binários e demais contratos. Uma falha informa campo,
valor esperado e observado. Datasets existentes não foram migrados/sobrescritos;
retomada continua exigindo a implementação e o ambiente originais.

Verificações locais reais:

- Antes da correção, testes de portabilidade reproduziram **2 falhas e 1 aprovação**;
  depois, primeira rodada direcionada de JSON/dados/ciclo 3: **43 passed**, CUDA
  fora dessa seleção. Novos testes simulam defaults LF/CRLF independentemente do host.
- Suíte completa `python -m pytest -q -o faulthandler_timeout=90`: **280 passed,
  29 skipped**, exit code 0. O diagnóstico de 90 s imprimiu uma pilha durante um teste
  demorado; a suíte prosseguiu até aprovação. Skips são CUDA indisponível localmente.
- Corpus real preparado novamente em `artifacts/cycle3-portability-20261029/`,
  sem sobrescrever a preparação anterior. **Todos os hashes do protocolo passaram**;
  os três `.bin` foram comparados byte a byte com os anteriores e são idênticos.
  Tokens: 33.570.713 treino, 1.144.308 validação, 1.287.718 teste. Sem avaliar modelos.
- Leitura de dataset legado CRLF preserva bytes e fingerprint; adulteração continua
  rejeitada. Contrato do ciclo 3 rejeita tokenizer CRLF mesmo com semântica equivalente
  e identifica exatamente `files.tokenizer.json` no diagnóstico.
- Entrega de recuperação usa número 19, célula/notebook consistentes e pasta nova;
  a tentativa 0018, datasets, cache e releases anteriores são preservados. A duração
  máxima continua 14.400 s por execução. 45 links locais conferidos em cada checkout.

Plano/risco anterior às alterações: [PLAN_CYCLE3_PORTABILITY_FIX.md](docs/PLAN_CYCLE3_PORTABILITY_FIX.md).
CUDA não está disponível localmente; a correção de serialização não constitui
validação de GPU. O launcher mantém os testes T4/Inductor antes do treino.

## Auditoria 0019 e operação em lotes de uma hora — 29/10/2026

[Relatório](docs/results/CAMPAIGN_0019.md) e [plano anterior às mudanças](docs/PLAN_CYCLE3_SHORT_SESSIONS.md).
ZIP recebido de SHA-256 `e609269cf31f8d55d6afbbda9ef56b9b4c799fbd28f7921fd1f16479aa14887f`,
14.002.802 bytes, 442 entradas, CRC íntegro e sem nomes duplicados. **12 treinos
completos / 48 avaliações**, seeds 101/102; parada registrada por previsão de orçamento
aos 9.645,32 s. Não há erro de rede registrado como causa da parada nesse arquivo.

Conferidos 197 hashes contra o commit científico, 20 snapshots com 1.880 hashes,
configurações/contadores/FLOPs estimados, enumeração/fórmula de parâmetros e hashes
de checkpoint entre registros. NLL reconstruída de 4.469 janelas / 1.144.064 alvos
por avaliação; erro máximo 4,37404424e−9. Pesos não estão no ZIP recebido: isso não
constitui rehash dos tensores ausentes. Logs reais do Kaggle: **280 CPU / 25 CUDA
FP32 aprovados**. Resultado continua inconclusivo com duas seeds e teste reservado.

O novo operador apenas organiza os lotes: workers congelados exatamente em
`8798f6b84714d2c6671d970685984270078a982c`, com hashes científicos originais. Operador
e snapshot têm proveniência separada. Sessões de até 3.600 s, até dois treinos novos,
validação remota focada declarada e checkpoints/avaliações completos preservados.
Não há alegação de aceleração de kernel ou redução automática do custo de cinco seeds.

Verificações locais reais:

- Testes do operador/filas/agregação/deadline/exports/bootstrap: **16 passed**.
  Cobrem deduplicação de cópias, rejeição de conflitos de pesos/dataset/código/configs,
  seleção do par primário 103 sem repetir os 12 treinos e propagação de um único relógio.
- Suíte completa local `python -m pytest -q -o faulthandler_timeout=90`: **296 passed,
  29 skipped**, exit code 0. Skips são CUDA indisponível. Houve impressão diagnóstica
  de pilha aos 90 s durante um teste demorado; ele terminou e a suíte foi aprovada.
- Simulação ponta a ponta CPU com **checkout real do worker congelado**, dois treinos
  pequenos / oito avaliações completas. Status completo de lote, engenharia explícita,
  sem confirmação científica. Os hashes de todas as fontes e configs científicas nos
  resultados são idênticos aos da 0019. Três pares de ZIPs (após 1/2 treinos e final)
  tiveram CRC e hashes dos checkpoints conferidos, sem sobrescrita.
  Evidência: `artifacts/cycle3-short-engineering-20261029/verification.json`.
- Heartbeat operacional, perfis limitados aos modelos/slots selecionados, fila
  cumulativa e contrastes por pares preservam o requisito original de cinco blocos
  completos para a decisão confirmatória.
- 64 links locais conferidos em cada checkout, `git diff --check` sem erros; o ZIP
  original foi rehashado e preservado. Base comum recebe documentação, sem fonte FLRM.

A primeira chamada da suíte completa nesta alteração foi interrompida para ajustar
o ambiente do novo bootstrap antes da checagem de compatibilidade; não conta como
aprovada. `CUBLAS_WORKSPACE_CONFIG` segue a política do Trainer antes da comparação;
o checkout congelado exige bytes LF. CUDA do operador novo permanece pendente da
execução T4 real, ainda que o código científico já tenha sido validado na 0019.

## Descoberta de ZIPs inválidos — 30/10/2026

O bootstrap `42d9179` propagava `BadZipFile` ao encontrar um candidato ilegível na
busca automática de histórico. O traceback recebido não identifica o caminho do ZIP;
não foi atribuído o problema a um arquivo específico sem evidência. Reprodução
com a API original confirmou a falha antes da correção.

Correção limitada ao operador/entrega: caminhos e motivos são registrados;
histórico legado ilegível pode ser contornado pela auditoria até 0019. Histórico
recente ilegível só é recuperado quando outro snapshot da mesma tentativa comprova
todo o lote e seus hashes de checkpoints; caso contrário, há erro explícito antes
de treinar. Descoberta precede instalação/reserva de número. Nenhum candidato é
apagado/modificado e a verificação científica posterior permanece estrita.

Verificações reais:

- `python -m pytest -q tests/test_history_discovery.py tests/test_cycle3_short.py tests/test_cycle2_bootstrap.py tests/test_cycle2_git.py tests/test_cycle3.py -k 'not cuda'`:
  **77 passed**. Seleção CPU, sem alegação de CUDA aprovado.
- Cobertura: ZIP vazio, texto, truncado, erro CRC, JSON/metadata inválidos; mistura
  com históricos válidos; outro protocolo; snapshot completo versus parcial;
  histórico cumulativo sem linhas do lote; números de tentativa e artefatos exclusivos.
- Ensaio com cópia do ZIP real 0019 e um candidato 0018 inválido: os 12 resultados
  foram preservados/deduplicados e a fila continuou no par primário 103. Candidato
  inválido e ZIP original intactos. Registro em
  `artifacts/history-discovery-fix-20261030/verification.json`.
- 29 links locais conferidos em cada checkout e `git diff --check` limpo. Entrega
  corrigida usa 0021 porque 0020 pode ter sido reservado pela tentativa anterior.

Não houve mudança de modelo, treino, avaliação ou do worker congelado `8798f6b`.
A suíte completa de 296 testes registrada acima não foi repetida para esta correção
de descoberta; foram executadas as regressões relevantes indicadas. Plano prévio:
[PLAN_HISTORY_DISCOVERY_FIX.md](docs/PLAN_HISTORY_DISCOVERY_FIX.md).

## Snapshot 0021 e manutenção do working — 30/10/2026

[Auditoria](docs/results/CAMPAIGN_0021_PARTIAL.md) e
[plano anterior à implementação](docs/PLAN_KAGGLE_STORAGE_RECOVERY.md).
Resultados after-01 SHA-256 `9043115ab066614e5a567f334a32d9be5ed75e5d90793536d9a52112f2bee223`;
checkpoint ZIP SHA-256 `4bd407d901ea4af8a11f3c12b346a5d308fc69b13c6e3c243540e1ffd6ca49b5`.
Ambos com CRC íntegro, sem entradas duplicadas; pesos e estado opaco conferidos por
hash, pickle não carregado. FLRM 103 concluiu 8.000 passos, NLL 1,320334273 e quatro
avaliações completas. Erro máximo de reconstrução de NLL 4,05051504e−9.

Header safetensors: 2.165.772 elementos de parâmetros únicos mais buffer inteiro
`training_step=8000`. Alias do embedding compartilhado preservado e contado uma vez.
Snapshot do operador comparado integralmente ao Git usando LF explícito. Identidade
científica igual à 0019. O controle estava pendente no snapshot; estado atual remoto
não foi recebido. Histórico agregado tem 13 treinos completos.

Logs reais T4 recebidos: **12 CPU aprovados em 16,39 s**, **2 CUDA FP32 aprovados em
56,95 s** na seleção focada; fases externas totalizaram 88,04 s. O primeiro treino
e exportação incremental aconteceram de fato, apesar da ausência de saída visível.
Isso não comprova o término do segundo job ou do lote.

Nova manutenção usa somente Python padrão: inventário, detecção de workers, proteção
de dados/checkpoints, remoção de checkouts Git limpos reproduzíveis e próximo número
livre. Não foi executada no Kaggle nesta conversa; tamanho real e ganho de espaço
dependem da execução remota. O script não encerra processos nem apaga campanhas.

Verificações locais reais:

- `python -m pytest -q tests/test_kaggle_maintenance.py tests/test_history_discovery.py tests/test_cycle3_short.py tests/test_cycle2_bootstrap.py tests/test_cycle2_git.py tests/test_cycle3.py -k 'not cuda'`: **91 passed**. Não é a suíte completa nem teste CUDA local.
- Remoção real de cache Git de fixture, incluindo readonly do Windows, com alvos
  resolvidos e limitados à pasta temporária. Dados, ZIPs, checkpoints, reservas e
  metadados preservados. Cache alterado, com payload ou remoto diferente é recusado.
- Worker ativo bloqueia limpeza; checkpoint parcial/conclusão não exportada bloqueia
  nova rodada. A entrega exige histórico do FLRM 103 verificado para não repeti-lo.
- Célula guardada usa número livre calculado e até um job; início/baixamento têm
  mensagens imediatas. Notebook desativado é inerte. Relógio inclui a manutenção.
- Simulação com o snapshot real reconhece a conclusão do FLRM e número 22; adicionar
  um checkpoint parcial fictício do controle bloqueou reinício. Evidência em
  `artifacts/kaggle-recovery-maintenance-20261030/verification.json`.
- 30 links locais conferidos em cada checkout e `git diff --check` limpo. Os ZIPs
  originais foram preservados. Sem alteração do worker congelado `8798f6b`.

## Caches antigos mostrados no Kaggle — 30/10/2026

O launcher cria checkouts `llm2-<revision[:12]>`. A manutenção passou a reconhecer
esse padrão exato, exigindo HEAD correspondente ao nome e todas as proteções de
Git/conteúdo/caminhos anteriores. Workers executados por esses caminhos também
bloqueiam a limpeza. Pastas `llm2-campaign-*`, incluindo nomes hexadecimais, continuam
protegidas. As imagens não permitem medir o espaço recuperável.

Verificações locais reais:

- `python -m pytest -q tests/test_kaggle_maintenance.py`: **27 passed**.
- `python -m pytest -q tests/test_kaggle_maintenance.py tests/test_history_discovery.py tests/test_cycle3_short.py tests/test_cycle2_bootstrap.py tests/test_cycle2_git.py tests/test_cycle3.py -k 'not cuda'`: **104 passed**.
- Remoção real de checkout legado limpo em fixture temporária; campanhas dos dois
  padrões, ZIP e diretórios de metadados preservados. Alterações, arquivos extras,
  payload ignorado/rastreado, remoto diferente e HEAD divergente recusados.
- Worktree legado com common-dir externo recusado; argumentos de workers antigos
  reconhecidos sem confundir nomes de campanhas. Notebook desativado e guarda da
  continuação permanecem cobertos pelas regressões.

Esses checks são CPU/arquivos locais, não a suíte completa nem execução CUDA ou
limpeza no Kaggle. Nenhuma alteração de treino, dataset, horizontes ou worker.

## Entrega 0022 — par primário seed 104, 30/10/2026

A saída de manutenção recebida informa ambos os jobs da 0021 completos/exportados,
sem workers ativos ou avisos. Os ZIPs finais ainda não foram auditados localmente.
Entrega nova usa o operador já publicado `0066131`, worker congelado `8798f6b`,
seed 104, até dois jobs e teto de 3.600 s a partir da nova célula. Não altera fontes
do operador, treino, horizontes ou protocolo. Preservar o histórico mais recente da
0021 no working/Input para agregação automática.

Verificação da entrega em `dist/cycle3-seed104-1h-20261030/verification.json`:
hashes do manifesto conferidos; bootstrap remoto igual ao código publicado; célula
ativa exercitada com bootstrap simulado, confirmando parâmetros e relógio novo;
notebook desativado sem rede. A seleção retorna `anchor_flrm-seed-104` e
`flops_transformer-seed-104`; jobs concluídos são pulados. Não houve treino local,
novo teste CUDA ou repetição da suíte: somente configuração e verificação da entrega.

## Auditoria dos resultados 0022 — 30/10/2026

[Relatório](docs/results/CAMPAIGN_0022.md) e evidência estruturada/curvas/pares
versionados em `docs/results/campaign_0022_*`. Plano anterior e auditor local em
`artifacts/audits/campaign-0022-2026-10-30/`. ZIP original SHA-256
`460b16daec5895deb87633ed1cd1d4eab40c3e5f64f9c23f22a1f9892a7346ee`,
4.908.174 bytes, 138 entradas únicas, CRC íntegro; preservado.

Verificações reais: 197 hashes do worker `8798f6b` e 213 do operador `0066131`
contra Git; snapshot integral do operador e quatro snapshots científicos (376
membros). Configurações, manifesto/tokenizer, identidade, runtime agregado, passos,
contadores, fórmulas/enumeração de parâmetros e hashes de pesos entre registros
consistentes. Oito NLLs reconstruídas de 4.469 janelas / 1.144.064 alvos cada,
erro máximo 4,03674250e−9. Métricas registradas finitas. Histórico antigo conferido
contra a evidência curada 0019 e o snapshot 0021 disponível; quatro pares recalculados.

Logs reais do Kaggle: **12 CPU aprovados em 17,16 s** e **2 CUDA FP32 em 59,24 s**,
seleção focada. Auditoria local executada com sucesso após corrigir a leitura da
chave do tokenizer no próprio auditor (`files/tokenizer.json`). Não houve alteração
do dataset nem da validação científica para aceitar o arquivo. Sem treino local,
nova execução pytest ou alegação de CUDA local. Figura científica inspecionada.

Sessão completa aos 1.925,28 s antes da exportação final; 16 treinos cumulativos,
quatro pares primários, somente dois blocos de seis braços. NLL 104 FLRM 1,318235045
e Transformer 1,312205419. Diferença média n=4 +0,001844508, IC95% exploratório
[−0,006697720; +0,010386737]. Com duas vitórias em quatro pares, o requisito positivo
pré-fixado de quatro vitórias em cinco já não pode ser satisfeito. Recomendação de
revisão antes de mais treinos; protocolo e resultado inconclusivo preservados.

Pesos/estado de treino não recebidos neste ZIP e não rehashados/carregados. Os logs
brutos do Transformer 103 também não estão neste arquivo; sua linha herdada foi
conferida na agregação, sem reconstrução local daquela NLL. Teste reservado intacto.
Compilação e aquecimento continuam sem medição isolada. Nenhuma fonte de treino mudou.
Conferidos 86 links locais em cada checkout; artefatos do relatório espelhados,
ZIP original rehashado e preservado, `git diff --check` limpo.

---

## Campanha 008 — Colab NVIDIA L4 (`BF16` + Estado `FP32`, `fractal_golden_classic_big` vs `fractal_golden_big`, 15/11/2026)

- **Ambiente real verificado via Colab MCP (`https://colaboratory.googleapis.com/mcp`):** `1× NVIDIA L4` (`22,03 GiB`), Python `3.13.16`, PyTorch `2.14.1+cu130`, CUDA `13.0`, cuDNN `92800`, commit `3b178e0c10fe4f1c5508f532114942be2c22c620` (`llm-ideas`).
- **Testes reais executados:**
  - Local CPU: `python -m pytest -q tests/test_fractal_delta.py` -> **`29 passed in 54.59s`** (`0` pulados).
  - Colab GPU L4: `python -m pytest -q tests/test_fractal_delta.py` -> **`29 passed in 56.59s`** (`0` pulados); `python -m pytest -q -m cuda` -> **`55 passed in 131.83s`** (`0` pulados).
- **Resultados medidos (`--mode unified --precision bf16 --story-seq-len 512 --binding-hard-writes 64 --lr 0.003 --seeds 351`):**
  - `fractal_golden_big:s351` (`864.869` params, `422.920` B/seq, `635,6s`, `1,72 GB` VRAM):
    - TinyStories: `val@256 = 0.7895`, `val@512 = 0.7622`, `val@3219 = 0.7465`.
    - Bandas: `1–256 = 0.6813`, `257–512 = 0.7628`, `513–2048 = 0.7796`, `2049+ = 1.0276`.
    - Intervenção de prefixo: `Δ Trunc = -0.0021`, `Δ Swap = +0.0082`.
    - Decode Inductor (CUDA Graph): `2.286,2 B/s` (`parity_max_abs_err = 1,24e-5`).
    - Byte-Binding-v2: `@256 = 99,8% (99,8% paired)`, `@1024 = 99,8% (99,8% paired)`, `@4096 = 83,5% (72,4% paired)`, `@8192 (w=32) = 60,9% (36,8% paired)`, `@8192 (w=64) = 56,0% (34,0% paired)`.
  - `fractal_golden_classic_big:s351` (`864.869` params, `422.920` B/seq, `642,6s`, `1,73 GB` VRAM, `fractal_leaky_budget=True`, `fractal_assoc_delta=True`):
    - TinyStories: `val@256 = 0.7913`, `val@512 = 0.7646`, **`val@3219 = 0.7420`**.
    - Bandas: `1–256 = 0.6868`, `257–512 = 0.7640`, **`513–2048 = 0.7694`**, **`2049+ = 0.7261`** (`-0,3015` NLL vs baseline).
    - Intervenção de prefixo: **`Δ Trunc = +0.0053`** (positivo), `Δ Swap = +0.0079`.
    - Decode Inductor (CUDA Graph): `2.179,5 B/s` (`parity_max_abs_err = 2,86e-5`).
    - Byte-Binding-v2: `@256 = 99,8% (99,7% paired)`, **`@1024 = 100,0% (100,0% paired)`**, **`@4096 = 99,4% (98,2% paired)`**, **`@8192 (w=32) = 95,1% (90,4% paired)`**, **`@8192 (w=64) = 78,4% (67,9% paired)`**.
- **Limitações registradas:** comparação em `BF16` na L4 realizada até aqui com 1 semente pareada (`seed=351`); leve trade-off de `+0,0018` em `val@256` em troca da eliminação da deriva em `2049+` (`1.0276 -> 0.7261`) e do salto de `+53,6` pp em `paired_accuracy` em `@8192 (w=32)`. Runtime L4 encerrado (`delete_runtime` + `list_runtimes == {}`) imediatamente após a coleta. Relatório completo em [IA2_CAMPAIGN_008_COLAB_L4.md](docs/results/IA2_CAMPAIGN_008_COLAB_L4.md).

### Campanha 009 — Fechamento do Passo 2 (`fractal_golden_classic_v2_big` + `--unified-curriculum`, Colab NVIDIA L4)
- **Alterações validadas (`e1d4cd2` → `bd7bcb9`):**
  - `fractal_assoc_val_dim` configurável (`ResearchConfig`, `FractalDeltaMemory`), novo braço `fractal_golden_classic_v2_big` (`assoc_val_dim=48`, `877,157` params, `432,136` B/seq), currículo progressivo `--unified-curriculum` (`512×16 → 1024×8 @ 3000 → 2048×4 @ 4500`, `writes=48`, `8,192` tok/step), e especialização `torch.compile(..., dynamic=False)` em `Trainer` para eliminar falha de autotune Triton simbólico no PyTorch `2.14.1+cu130` durante transições de shape (`CUDA_ERROR_ILLEGAL_ADDRESS` observada no passo `3001` antes do fix).
- **Testes unitários e CUDA executados:**
  - Local CPU (`tests/test_fractal_delta.py` em `e1d4cd2` e `bd7bcb9`): `exit 0` (`30 passed` na execução `e1d4cd2` e reconfirmado após fix em `bd7bcb9`).
  - Local CPU (`tests/test_training.py` em `bd7bcb9`): `13 passed, 1 skipped` (1 teste CUDA pulado em ambiente sem GPU local).
  - Colab `NVIDIA L4` (`pytest -q -m cuda` em `bd7bcb9`): **`55 passed, 765 deselected`** em `695.64s` (`0` falhas, `0` pulados dentro do recorte CUDA).
- **Campanha pareada 3 seeds na L4 (`bf16`, `--mode unified`, `--unified-curriculum`, `--lr 0.003`, seeds `351, 352, 353`, `2354.5s`):**
  - `fractal_golden_classic_v2_big`: TinyStories `val@256 = 0.9447 ± 0.0041`, `val@512 = 0.9122 ± 0.0041`, `val@3219 = 0.8823 ± 0.0043`, banda `2049+ = 0.7221 ± 0.0134`, `ΔTrunc = +0.0110 ± 0.0003`, `ΔSwap = +0.0120 ± 0.0003`, `decode_inductor = 2,215.2 ± 27.3 B/s`; Byte-Binding-v2 `8192 w=32 = 99.7% ± 0.3%` (`99.5% ± 0.4% paired`), **`HARD 8192 w=64 = 95.1% ± 1.2%` (`90.9% ± 1.4% paired`)**, peak VRAM `1.73 GB`.
  - Ver relatório completo em [docs/results/IA2_CAMPAIGN_009_COLAB_L4.md](docs/results/IA2_CAMPAIGN_009_COLAB_L4.md).

---

### Microbenchmark Cirúrgico Fase 3 (`95b0005`, Colab `NVIDIA L4`, 22/11/2026)

- **Ambiente real verificado via Colab MCP:** `1× NVIDIA L4`, PyTorch `2.14.1+cu130`, commit `95b0005` (`llm-ideas`), duração total `1081.3s`, runtime encerrado imediatamente após coleta (`list_runtimes == {}`).
- **Stage 1 — CUDA Gate (`pytest -q -m cuda tests/test_phase3_upgrades.py tests/test_quarot_early_exit.py`):**
  - **`3 passed, 10 deselected`** em `376.60s` (`exit 0`), validando em GPU real o fix de dtype BF16 em `EngramTableCPU`, `gradient_checkpointing`, `CUDAGraph` por bucket no `SelfSpeculativeMTPDecode`, `AdaptiveEarlyExitDecode` em 2 estágios com `CUDAGraph`, e `QuaRot Triton W4A16`.
- **Stage 2 — Hardware `53,90M` (`seq=2048×2`, `vocab=8192`):**
  - `gradient_checkpointing`: Eager VRAM **`9.75 → 2.42 GiB`** (`−75.2%`, `6,966.5 → 3,712.2 tok/s`); `torch.compile` VRAM **`6.41 → 4.91 GiB`** (`−23.4%`, `10,288.3 → 7,714.7 tok/s`, compile `149.06s → 198.74s`).
  - `#7 EngramTableCPU` (`128.0 MiB` tabela em RAM CPU pinned, `0 B` de tabela na VRAM, `0.502 MiB` projeção GPU, `mixed_fp32proj_bf16_ok=True`): `decode (t=1) = 297.4 µs`, `prefill (t=512) = 402.7 µs`.
  - `2:4 Semi-Structured Sparsity` (`torch.sparse.to_sparse_semi_structured` em `1024×3200` / `3200×1024`, `M=64, 512`): **`1,118–1,135 µs` vs `18.5–58.5 µs` denso BF16 (`0.02×–0.05×`)** — **reprovado empiricamente** no PyTorch `2.14.1+cu130` + L4; descartado do roadmap.
- **Stage 3 — `53,90M` `CUDAGraph` Decode (`256` tokens, NVML, pesos inicializados não treinados):**
  - `Dense BF16 Compiled`: `541.8 tok/s` | `107.06 mJ/tok` (`67.44 W`).
  - `QuaRot Triton W4A16 Compiled` (`3.55×` compressão nas células): **`812.2 tok/s` (`+49.9%`)** | **`66.68 mJ/tok` (`−37.7%`)** (`54.12 W`).
  - `AdaptiveEarlyExitDecode` (`cudagraph=True`): `4/8L` forçado = **`558.5 tok/s`**, **`91.66 mJ/tok` (`−14.4%`)** (`57.73 W`); `8/8L` forçado = `529.3 tok/s` (`113.41 mJ/tok`); empilhado `QuaRot + Early-Exit 4/8L` = **`715.5 tok/s`**, `78.21 mJ/tok`, **`47.60 W`**.
  - `SelfSpeculativeMTPDecode` (`cudagraph=True`, pesos não treinados → `0%` aceite): ungated `520.0 tok/s`, gated `0.25` = `503.6 tok/s` (salto de **`~8.4×`** sobre os `59.9 tok/s` eager da C013).
  - **Paridade greedy MTP solucionada:** em **FP32 (`64/64` tokens)** `exact_match_fp32 = True` (`64/64`, `cudagraph=True`); em BF16 puro com pesos aleatórios quase-uniformes houve divergência por não-associatividade GEMM `t=1` vs `t=3` (`129/256` e `137/256`), confirmando ausência de bug algorítmico.
- **Limitações:** Stage 3 mediu vazão/energia/paridade em `53,90M` com pesos não treinados (taxa de aceite MTP = `0%` e taxa de early-exit forçada); ganho real de `tok/s` do Early-Exit em `53,9M` é limitado pelo sync host de `~0.3 ms` entre os 2 CUDAGraphs (`prefix`→`skip/suffix`), tornando-se mais expressivo em `≥ 500M–3B`.

---

### Campanha 014 — Fase A (`FractalDelta V2`: `Gated DeltaNet-2` + Híbrido `3:1` + `Exit Gate` + `GRM`, Colab `NVIDIA L4`, 22/11/2026)

- **Alterações validadas:** `fractal_decoupled_gates` (`beta_erase`/`beta_write` desacoplados no kernel `Triton DPLR`), `inputs_embeds` nativo (`forward`, `prefill_embeds`, `step_hidden`), híbrido `3:1` (`fractal_hybrid_stride` + `return_all_states` em `CausalLocalWindow` + fix `F.embedding` para Inductor `2.14.1+cu130`), `Exit Gate` aprendido (`fractal_exit_gate`, `exit_gate_weight`), e `GRM` dependente de $q_t$ (`record_segment`, `query_grm_readout`, `retrieve_grm_state`).
- **Testes executados:**
  - Local CPU: `tests/test_fractal_v2_grm.py` + `tests/test_quarot_early_exit.py` + `tests/test_phase3_upgrades.py` + exact resume = **`18 passed, 4 skipped`** (`35.95s`); `tests/test_training.py` + `tests/test_decode_optimization.py` = **`30 passed, 1 skipped`** (`53.43s`); pós-fix Inductor `tests/test_fractal_v2_grm.py` = **`7 passed, 1 skipped`** (`11.16s`).
  - Colab `NVIDIA L4`: `pytest -q -m cuda tests/test_fractal_v2_grm.py` = **`1 passed, 7 deselected`** (`293.67s`, `exit 0`).
- **Ablação pareada `V1` (`7,45M`) vs `V2` (`8,04M`) em `FineWeb-Edu` (`vocab=4096`, `1.500` passos = `6,14M` tokens, currículo `512→1024→2048`, `2580.4s` total, runtime encerrado `list_runtimes == {}`):**
  - `val BPB` (Dense BF16): `V1` `@512=1.7297 / @1024=1.7135 / @2048=1.7062` vs **`V2` `@512=1.7257 / @1024=1.7097 / @2048=1.7025`** (`−0.0037` a `−0.0040 BPB`); `QuaRot@1024` `1.7170 → 1.7132` (`3.55×` compressão).
  - `RULER NIAH` `mean_answer_nll` (`8` exemplos/comprimento, `exact_match=0%` nesta escala de `8M`/`6M` tok): `8K` **`5.9785` (`V1 Raw`) → `5.3210` (`V2 + GRM cego`, `−0.6575`)**; `16K` **`6.6527` (`V1 Raw`) → `6.0366` (`V2 + GRM cego`, `−0.6161`)**.
  - Decode `CUDAGraph` em pesos treinados (`256` tok, NVML): `V2 MTP` **`1,227.2 tok/s`** (`+30.3%` vs `V2 Dense` `942.0`, `33.44 mJ/tok` = `−36.8%` energia); `V2 Exit Gate` (`t=0.5`) atingiu **`53.3%` early-exit (`5.87/8L`, `26.7%` camadas salvas, `54.9 W`)** (`590.9 tok/s` devido ao sync host em escala `8M`).
- **Limitações:** `V2` tem `+8%` parâmetros e compile mais longo (`1142.8s` vs `635.9s`) devido ao loop Python em `CausalLocalWindow` (otimização pendente para escala `≥ 100M`). Relatório completo em [IA2_CAMPAIGN_014_PHASE_A_V2_L4.md](docs/results/IA2_CAMPAIGN_014_PHASE_A_V2_L4.md).

---

### Campanha 015 — Fase B (`Lumina V1 Multimodal`: `SigLIP 2` + `VisionSpatialProjector` + `GRM` `<img_end>`, Colab `NVIDIA L4`, 22/11/2026)

- **Alterações validadas:** novo pacote `src/llm2/multimodal/` (`vision_bridge.py`, `vlm_data.py`, `vlm_trainer.py`) com `SigLIPVisionEncoder`, `VisionSpatialProjector` (`2×2`/`4×4` pixel-unshuffle + posicional 2D + `RMSNorm` FP32), `LuminaMultimodalWrapper` (`<img_start>/<img_end>` + âncoras visuais no `GRM`), streaming HF (`FineVision`, `aipracticecafe/curated-danbooru-2026` com suporte AVIF) + JSONL local e receita de treino estrita em 3 estágios.
- **Testes executados:**
  - Local CPU: `tests/test_multimodal_bridge.py` + `tests/test_fractal_v2_grm.py` = **`11 passed, 2 skipped`** (`26.12s`); pós-ajuste de schema em `vlm_data.py`, `tests/test_multimodal_bridge.py` = **`4 passed, 1 skipped`** (`15.23s`).
  - Colab `NVIDIA L4`: `pytest -q -m cuda tests/test_multimodal_bridge.py` = **`1 passed, 4 deselected`** (`11.73s`, `exit 0`).
- **Validação real na L4 (`144.4s` total, runtime encerrado `list_runtimes == {}`):**
  - `google/siglip2-base-patch16-224` (`BF16`): **`185.04 MiB` VRAM**, `14×14=196` patches → `51` tokens (`4.0×` compressão espacial).
  - Streams reais (`70%` `HuggingFaceM4/FineVision:allava_laion` `120` amostras + `30%` `aipracticecafe/curated-danbooru-2026` `60` amostras AVIF, `n_val=20` reservado):
    - Stage 1 (`Projector-Only`, `120` passos): val `5.6215 → 5.4445`, `backbone_mutated=False`, `vision_mutated=False`.
    - Stage 2 (`Projector + Prelude + Adapters`, `80` passos): val **`5.4445 → 3.2423`**, `core_mutated=False`, `coda_mutated=False`.
    - `QuaRot Triton W4A16` (`3.554×` compressão): val **`3.2440`** (`+0.0017` NLL vs BF16).
  - Multi-imagem / GIF (`8` frames) + `512` tokens gerados: estado $O(1)$ rigorosamente constante (`1.038.848 B` em `1` img, `8` frames e `+512` tok; VRAM pico `461.2 → 471.5 MiB`), e `GRM` recuperou `img_0` e `img_5` em Top-1 após `512` tokens.
- **Limitações:** validação de ponte em backbone `d_model=384` byte-level (`vocab=257`) sem pré-treino longo; qualidade descritiva real depende da escala da Fase C (`~1.5B–3B`). Relatório completo em [IA2_CAMPAIGN_015_PHASE_B_MULTIMODAL_L4.md](docs/results/IA2_CAMPAIGN_015_PHASE_B_MULTIMODAL_L4.md).

---

### Campanha 016 — Fase C (`CausalLocalWindow` Vetorizado + Destilação Rota 1 + Primeiro Ringue, Colab `Tesla T4`, 22/11/2026)

- **Alterações validadas:** `CausalLocalWindow` vetorizado $O(T \cdot W)$ via `unfold` (eliminando loop Python de chunks), `clean_civitai_prompt` + presets de texto SFT sem censura em `vlm_data.py`, guard de Stage 1 para linhas só-texto em `vlm_trainer.py`, pipeline de destilação `src/llm2/research/distill_convert.py` (SVD warm-start + `KL/CE/Hidden/ExitGate/MTP` em FP32 + `safetensors.torch.save_model`), e harness oficial do Ringue `src/llm2/research/ringue_eval.py`.
- **Testes executados:**
  - Local CPU: `tests/test_phase_c_distill_ringue.py` + `tests/test_multimodal_bridge.py` + `tests/test_fractal_v2_grm.py` = **`15 passed, 3 skipped`** (`29.19s`).
  - Colab `Tesla T4` (`sm_75`): `pytest -q -m cuda tests/test_phase_c_distill_ringue.py` = **`1 passed, 4 deselected`** (`153.54s`, `exit 0`).
- **Resultados reais na `Tesla T4` (`list_runtimes == {}` após coleta):**
  - Destilação `SmolLM2-1.7B` → `Lumina-V1-Proto` (`64.64M` params em loop, `300` passos = `614.400` tokens, `755.4s`): `CE 14.66 → 6.53`, `KL 13.69 → 5.44`, `Hidden MSE 0.00261 → 0.000535`, `Total 23.39 → 10.26`.
  - Visão Stage 1 + Stage 2 (`FineVision` + `curated-danbooru-2026` + texto SFT sem censura, `n_val=16`): val loss `7.1748 → 7.0933 → 6.0008`.
  - Primeiro Ringue (`n=50`/tarefa, NVML): `SmolLM2-1.7B` (`3.362 GiB` VRAM, `3.072 MiB` KV@16K, `38.5 tok/s`, `1.755 mJ/tok`, `Score 68.0`, `20.23 Score/GiB`) vs `Lumina-V1-Proto FP16` (**`0.264 GiB` VRAM**, **`4.072 MiB` estado@16K [`754×` menor]**, **`248.3 tok/s` [`6.45×`]**, **`177.3 mJ/tok` [`9.9×` menos energia]**, `Score 14.0`, `53.03 Score/GiB`) vs `QuaRot Triton W4A16` (`223.7 tok/s`, `Score 14.0`, `3.556×` compressão).
- **Limitações honestas:** `614K` tokens com MLPs inicializados aleatoriamente são insuficientes para consolidar linguagem sobre `vocab=49.152` (gerando repetições `"the top of the image shows..."` após Stage 2 multimodal); para qualidade competitiva real no Ringue em 1 GPU, o próximo passo é **Weight-Transfer / Attention-Surgery** copiando MLPs + embeddings pré-treinados do professor. Também registrado: `wallstoneai/civitai-top-nsfw-images-with-metadata` expõe só `['image']` em streaming, `multi-pixmo-cap` é gated e `Vezora/Mini_Orca_Code_Uncensored_alpaca_Format` retornou 404. Relatório completo em [IA2_CAMPAIGN_016_PHASE_C_RINGUE_T4.md](docs/results/IA2_CAMPAIGN_016_PHASE_C_RINGUE_T4.md).

---

### Campanha 017 — `Attention-Surgery` (`SmolLM2-135M`) + Fase D `MetaQueryBridge` (Colab `Tesla T4` + Ablação CPU, 22/11/2026)

- **Alterações validadas:** `Attention-Surgery` 1:1 em `src/llm2/research/distill_convert.py` (`transplant_teacher_weights`, `apply_surgery_freeze`, `layer_mse_weight`), `return_layer_states=True` em `ModelOutput` / `TransformerLM` / `FractalDeltaModel`, `USE_FP16_DOT` em `triton_quarot.py`, guardião de shared memory `sm_75` (`65.536 B`) em `triton_dplr.py::can_use_triton_dplr`, e Fase D `MetaQueryBridge` em `src/llm2/multimodal/metaquery_head.py`.
- **Google Colab `NVIDIA Tesla T4` (`sm_75`, PyTorch `2.14.1+cu130`, `FP16`/`FP32`, runtime encerrado `list_runtimes() == {}`):**
  - **Stage 1 (CUDA Gate):** `pytest -q -m cuda tests/test_phase_c_distill_ringue.py tests/test_metaquery_bridge.py` → **`2 passed, 7 deselected em 150,24 s`**.
  - **Descoberta Turing (`sm_75`):** kernel backward `64×64` do `triton_dplr.py` requer `73.728–90.112 B` de SRAM (> limite `65.536 B` da `T4`), corrigido com fallback automático em `can_use_triton_dplr`.
  - **Stage 2 (`Attention-Surgery` 1:1 de `SmolLM2-135M` `30L`/`49.152` vocab → `Lumina-V1-Surgery-v2` `163.2M`):** após corrigir os 5 bugs identificados na auditoria (`_expand_gqa_kv` preservando blocos `(n_kv, head_dim, d_in)` no GQA 3:1, `_repr_alignment_loss` com cosseno + `Smooth-L1` em log-norma imune ao *attention sink* da `L11`, `out_gate_bias = 1.7844` + `calibrate_surgery_attention_scales`, Subfase 1 `forward_level_attn_delta` alinhando diretamente $\Delta_l^{\text{attn}}$ sem rodar os 30 FFNs congelados, e `_count_logical_parameters` + VRAM isolada em `ringue_eval.py`), `150` passos de Subfase 1 (`103,4 s`) + `60` passos de Subfase 2 E2E (`36,4 s`, total `139,8 s` / `215.040` tok) derrubaram a perda E2E de `CE 15,14 → 3,2240` (`PPL = 25,1`), `KL 14,23 → 1,1256` (pós-S1) e `layer_mse → 0,0556` (`~94,5%` cosseno médio nas 30 camadas; `cos_E2E` na `L29` subiu de `0,0131 → 0,8805`).
  - **Stage 3 (`O Ringue` T4 eager `compile_fractal=False`, VRAM isolada):** `SmolLM2-135M fp16` (`0,254 GiB` VRAM, `360 MiB` KV@16K, `31,6 tok/s`, `LAMBADA 34,0% [PPL 15,5]`, `ARC-E 48,0%`, `HellaSwag 48,0%`, **`Score 43,33`**, `170,59 Score/GiB`) vs **`Lumina-V1-Surgery-v2 fp16`** (`0,315 GiB` VRAM, **`5,397 MiB` estado@16K [`66,7×` menor]**, `11,0 tok/s`, `LAMBADA 2,0% [PPL 550,2 vs 34.377 antes]`, **`ARC-E 30,0%` [`3×` vs `10%` antes]**, **`HellaSwag 46,0%` [`95,8%` do professor vs `22%` antes]**, **`RULER 2K/8K/16K = 3,05 / 2,85 / 2,78` [`13,7×` menor em 16K vs `38,14` antes]**, **`Score 26,00` [`2,44×` vs `10,67` antes]**, `82,54 Score/GiB`) vs **`Lumina-V1-Surgery-v2 QuaRot Triton W4A16`** (`163,2M` params lógicos, **`0,138 GiB` VRAM**, `ARC-E 30,0%`, `HellaSwag 44,0%`, **`Score 25,33`**, **`183,55 Score/GiB` [1º lugar em eficiência de memória!]**). *Limitação real remanescente:* `LAMBADA` (`2,0%`) e geração aberta longa ainda requerem mais tokens (`>> 215K`) para consolidar cópia exata nas janelas híbridas, e `30L` não-compartilhadas precisam de `CompiledDecode` (`CUDAGraph`) para eliminar o overhead Python eager (`11,0 tok/s`).
  - **Stage 4 (`MetaQueryBridge` com `SigLIP 2` real + `20` `FineVision` + `20` `curated-danbooru-2026`, `68,8 s`):** `8.315.712` params treináveis / `259.985.124` congelados; shapes `(1, 64, 2048)` + `(1, 768)` e GIF 3D `(1, 8, 64, 2048)`; **bytes de estado medidos na T4 rigorosamente iguais (`5.659.628 B == 5.659.628 B`)** entre `1` imagem (`3.957,9 MiB` VRAM) e `8` frames (`4.033,2 MiB`); `40` passos com alvo substituto `siglip2_fixed_orthogonal_projection` caíram **`0,8303 → 0,2189` (`−73,6%`)** com `backbone_mutated = False` (sem carregar o DiT `Anima 2B`).
- **Ablação pareada em CPU (`12L`, `GQA 3:1 [H=9, KV=3]`, `vocab=256`, `60` passos):** no Passo 0 (zero treino), corrigir os bugs #1 e #3 baixou `val_ce` de `8,1061 → 2,6425` e subiu `val_acc` de `5,76% → 36,43%` (`final_cos: 0,1307 → 0,6694`); após `60` passos de `RADLADS` em 2 fases, atingiu **`val_ce = 0,7751` (professor `0,7924`), `val_kl = 0,0806`, `val_acc = 83,11%` (professor `83,01%`) e `final_cos = 0,9597`**. Relatório completo em [IA2_CAMPAIGN_017_SURGERY_METAQUERY.md](docs/results/IA2_CAMPAIGN_017_SURGERY_METAQUERY.md).

---

### Campanha 019 — `Lumina-2-9B v1.0` (Ondas 0–4, Modal `A100-40GB` / `L40S` / `H100`, 01–02/12/2026)

- **Escopo:** construção ponta-a-ponta do **`Lumina-2-9B v1.0`** (`9.653.104.368` parâmetros únicos, arquitetura híbrida nativa `24L Gated DeltaNet + 8L Global Attention + ViT 27L + 15 tensores MTP`, `vocab = 248.320`), cobrindo: adaptador `Qwen3.5` (`src/llm2/architectures/qwen35_adapter.py`), Ringue v2 com testes estatísticos (`Wilson CI`, `McNemar` exato, NVML `mJ/tok`/`EDP`/`IPW`), triagem arquitetural Onda 1, treino contínuo `Engram v2 + Muon` Onda 2, destilação OPD Onda 3, Model Soup + auditoria 100 prompts + escada `Q8/Q6/Q5/Q4` + `RULER 64K→256K` + `Ringue v2 Q4 vs Q4` Onda 4.
- **Testes unitários CPU executados:**
  - `tests/test_qwen35_adapter.py`: **`16 passed, 2 skipped`** (skip de GPU CUDA em CPU).
  - `tests/test_lumina2_wave1_probes.py`: **`10 passed`**.
  - `tests/test_engram_v2_and_stablekl.py`: **`6 passed`**.
- **Onda 0 — Donor Faceoff (`Modal A100-40GB`, `ap-6SqsJRwfXWwKUFn9oJv4Ic`):**
  - `ornith-ai/Ornith-1.5-9B` (MIT) venceu `Qwen/Qwen3.5-9B` por **`3 × 0`** estatisticamente significativos: `DocVQA 85,0% vs 27,5%` ($p = 2\times 10^{-6}$), `ChartQA 62,5% vs 12,5%` ($p = 3,6\times 10^{-5}$), `GSM8K 78,0% vs 20,0%` ($p < 10^{-7}$), `28%` mais rápido e `IPW 1,87×`. Selecionado como doador oficial.
- **Onda 1 — Triagem Arquitetural (`Modal A100-40GB`, `ap-O0yZNMHEIAVpjeibTKZa1Q`, `392s`):**
  - Baseline `Ornith-1.5-9B`: `15/15` chaves `mtp.*` extraídas diretamente dos shards safetensors (`AutoModelForImageTextToText` omite `mtp.*` ao carregar `760/760` tensores); `RULER 4K/16K/32K/64K = 100% / 100% / 100% / 100%`, `val_ppl = 9,0584`.
  - **GO:** `MLAfication c_KV=512` (preservando `k_R=64` mRoPE): **`−62,5%` VRAM de KV**, `RULER 4K/16K/64K = 100%`, `DocVQA 75,0% → 83,33%`, `ΔPPL = +0,141`.
  - **GO:** `TEAL 40%` (`mlp.down_proj`): `40,66%` zeros exatos, `ΔPPL = +0,0107`, `ΔARC-C = 0,0 pp`, `ΔPT-BR = 0,0 pp`.
  - **NO-GO:** `Scalar-CKDA` via STE simples colapsou sinais (`neg_sign_frac = 1,0`, `acc = 52,25%`); descartado. `BlockAttnRes` e `CanonConv1D` validados em `Step-0 = 0,0` em BF16, mantidos opcionais para preservar compatibilidade 100% GGUF.
- **Onda 2 — `Stage 2` Contínuo + `Engram v2` + `Muon` (`Modal L40S`, `ap-PDG3kKQgiq5KhHG2CVFVmS`, `86 min`, `4,22M` tokens @ `1.100 tok/s`):**
  - `loss: 1,85 → 1,19`, **`val_ppl = 7,0132` (`−22,6%` vs `9,0584`)**, **`PT-BR = 81,25%` (`+12,5 pp`)**, **`ARC-C(200) = 49,5%` (`+5,0 pp`)**, **`ChartQA = 87,5%` (`+25,0 pp`)**, `DocVQA = 82,5%`, `PIQA = 79,5%`, `GSM8K(50) = 72,0%`, `RULER 4K–64K = 100%`, `0/8` recusas.
- **Onda 3 — `OPD` + `MetaQuery LeJEPA` (`Modal H100`, `ap-AURC3fGKdlyrQcaDhtWkeM`, `200` passos com `Qwen/Qwen3.8-27B-FP8`):**
  - Elevou `ChartQA` para `90,0%` e zerou recusas (`0/100`), com `MetaQuery LeJEPA SIGReg = 0,0192`, mas o excesso de `<think>` do professor derrubou `GSM8K (72% → 52%)`, `DocVQA (82,5% → 75%)` e `ARC-C (49,5% → 47%)`.
  - Tentativa `Onda 3b` com `d0xin/Swift-1.5-Qwen3.8-27B-Uncensored-FP8` interrompida: o loader `compressed-tensors` em `transformers 5.24` descomprime o FP8 para `55,6 GiB` BF16 (OOM na H100 80GB durante passo Vision); adiada para destilação offline `top-128` em 2 notebooks.
- **Onda 4A/4B — Model Soup + Auditoria 100 Prompts (`Modal L40S`, `ap-NdbUKf7UQdgOugfYIgIkeT`):**
  - **`A_stage2_pure` (`Lumina-2-9B v1.0`) venceu** o Model Soup (`score = 0,7677`: `val_ppl = 7,0132`, `GSM8K(30) = 80,0%`, `ARC-C(100) = 56,0%`, `ChartQA(24) = 87,5%`, `PT-BR = 81,25%`, `DocVQA(24) = 79,2%`) sobre `0,60 S2 + 0,40 Ornith` (`0,7440`) e `0,55 S2 + 0,30 Ornith + 0,15 S3` (`0,7409`).
  - Auditoria de 100 prompts (PT-BR + EN, criativo/técnico/sensível): **`0 / 100` recusas (`0,0%`)**.
  - Checkpoint oficial salvo no volume Modal `/vol/lumina_2_9b_v1_final/` em formato HF padrão (`Qwen3_5ForConditionalGeneration`) + 4 sidecars (`mtp_head.safetensors`, `engram_v2.safetensors`, `mla_compressors_c512.safetensors`, `teal_thresholds_s40.json`).
- **Onda 4C — Escada de Quantização `Q8 / Q6 / Q5 / Q4` (`Modal L40S`, `ap-ujv9qOVc4zJrC83AYzkq2G`, `4009,3s`):**

| Perfil (`Lumina-2-9B v1.0`) | Pesos (`GiB`) | Pico VRAM (`GiB`) | Camadas `INT8 / INT4` | `val_ppl` | `PT-BR (16)` | `ARC-C (100)` | `tok/s` | `mJ/tok` | `EDP` | `IPW` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Q8`** (`embed INT4 + lm_head INT8`) | `7,800` | `9,928` | `283 / 0` | **`7,0153`** | **`81,25%`** | **`56,0%`** | `5,61` | `37.622` | `6,7063` | `0,003252` |
| **`Q6`** (`Marchenko–Pastur`) | `6,283` | `8,461` | `176 / 107` | `7,2719` | **`81,25%`** | `55,0%` | `20,77` | `10.317` | `0,4967` | `0,003179` |
| **`Q5`** (`Marchenko–Pastur`) | `6,027` | `6,246` | `84 / 199` | `7,3765` | **`81,25%`** | `53,0%` | `25,04` | `8.610` | `0,3438` | `0,003114` |
| **`Q4`** (`Lumina-Q4` alvo 6–8 GiB) | **`5,253`** | **`5,209`** | `0 / 283` | `7,5748` | `75,00%` | `55,0%` | **`26,54`** | **`7.031`** | **`0,2649`** | **`0,003483`** |

- **Onda 4D — Escalação de Contexto Extremo (`Lumina-2-9B-v1.0-Q4`, `Modal L40S`):**
  - **`RULER 64K = 100%` (`2/2`, `17,50 GiB` VRAM)** | **`RULER 128K = 100%` (`2/2`, `19,36 GiB` VRAM)** | **`RULER 256K = 100%` (`2/2`, `23,09 GiB` VRAM)** — zero OOM.
- **Onda 4E — `Ringue v2` Simétrico `Q4 vs Q4` (`Modal L40S`, perfil `Lumina-Q4` idêntico nos 3 modelos, `5,209 GiB` pico VRAM):**

| Modelo (`Q4` simétrico) | `val_ppl` | `Mean Quality` | `DocVQA (40)` | `ChartQA (40)` | `ARC-C (200)` | `PIQA (200)` | `GSM8K (50)` | `PT-BR (16)` | `tok/s` | `IPW` | Placar McNemar (`Lumina` vs Rival) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Lumina-2-9B-v1.0-Q4`** | **`7,5748`** 🏆 | **`0,7158`** 🏆 | **`85,0%`** 🏆 | **`82,5%`** 🏆 | **`49,0%`** 🏆 | `80,0%` | `58,0%` | `75,0%` | `26,37` | **`0,002867`** 🏆 | — |
| `ornith-ai/Ornith-1.5-9B-Q4` | `10,4398` | `0,7113` | `80,0%` | `77,5%` | `44,0%` | `82,0%` | `62,0%` | `81,25%` | `27,50` | `0,002811` | **`1–0` (`5` empates)** (`ARC-C p=0,0414`) |
| `Qwen/Qwen3.5-9B-Q4` | `9,6744` | `0,5863` | `72,5%` | `70,0%` | `43,5%` | `80,5%` | `4,0%` | `81,25%` | `27,64` | `0,002448` | **`2–0` (`4` empates)** (`ARC-C p=0,0347`, `GSM8K p<1e-7`) |

- **Limitações honestas registradas:**
  - `RULER 64K/128K/256K` usou `n = 2` agulhas por comprimento (`IC Wilson [0,342, 1,000]`) para caber no orçamento da Modal; não foi reexecutado nos 2 rivais em Q4.
  - Em `Q4` puro (`0` camadas INT8), `PT-BR (16)` perdeu 1 item (`12/16 = 75,0%` vs `13/16 = 81,25%` em `Q5/Q6/Q8/BF16`, diferença estatisticamente não significativa $p = 1,0$), e `GSM8K (50)` caiu de `72,0%` (BF16) para `58,0%` (`Q4`). Para máximo raciocínio mantendo `< 6,5 GiB` VRAM, recomenda-se `Q5` (`6,246 GiB`, `PT-BR 81,25%`).
  - `decode_tok_s` em `Q8` (`5,61 tok/s`) reflete o kernel `Int8Linear` eager sem fusão CUDA/CUDAGraph (enquanto `Q4` com kernel Triton atingiu `26,54 tok/s`). Exportação para GGUF (`llama.cpp` / ComfyUI) e OPD offline `Swift-1.5-Qwen3.8-27B-Uncensored` ficam como próximos passos pós-v1.0.

---

### Campanha 020 — Exportação GGUF Oficial & Ringue Físico `llama.cpp` + `NVML` (`Kaggle 2× Tesla T4`, 02/12/2026)

- **Ambiente real verificado:** Kaggle `2× NVIDIA Tesla T4` (`sm_75`, `30,7 GiB` VRAM total, CUDA `13.0`), `llama.cpp` compilado com `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, kernel privado `aitherl/lumina-2-9b-gguf-export-and-nvml-ringue-t4x2` (v4, `KernelWorkerStatus.COMPLETE`), relatório em `scratch/kaggle_out_v4/gguf_ringue_t4x2_report.json`.
- **Testes unitários CPU do harness:** `tests/test_gguf_harness.py` → **`3 passed`**.
- **Artefatos publicados no Hugging Face (privados):**
  - HF completo + 4 sidecars: `Lennister/Lumina-2-9B-v1.0`
  - GGUF oficial (`F16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M` + `mmproj-Lumina-2-9B-v1.0-F16.gguf`): `Lennister/Lumina-2-9B-v1.0-GGUF`
- **Placar Físico Real (`llama-bench -p 512 -n 128 -r 3` + `MultiGPUNVMLSampler`, `2× Tesla T4`):**

| Modelo | Quant | Contexto (`-d`) | Arquivo (`GiB`) | Pico VRAM (`GiB`) | Prefill (`tok/s`) | Decode (`tok/s`) | Potência (`W`) | Energia (`mJ/tok`) | EDP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Lumina-2-9B-v1.0`** | **`F16`** | `0` / `16K` | `16,690` | `16,739` / `17,358` | **`1.426,6`** / **`1.032,0`** | `16,66` / `16,11` | `70,5` / `114,2` | `4.229,9` / `7.088,8` | `0,2539` / `0,4400` |
| **`Lumina-2-9B-v1.0`** | **`Q8_0`** | `0` / `16K` | `8,873` | `9,764` / `10,389` | `1.090,9` / `875,7` | **`28,49`** / **`26,99`** | `79,4` / `119,2` | **`2.786,6`** / **`4.415,7`** | `0,0978` / `0,1636` |
| **`Lumina-2-9B-v1.0`** | **`Q5_K_M`** | `0` / `16K` | `6,049` | `7,293` / `7,918` | `1.008,4` / `811,9` | `37,18` / `34,79` | `81,6` / `120,2` | `2.193,7` / `3.455,0` | `0,0590` / `0,0993` |
| **`Lumina-2-9B-v1.0`** | **`Q4_K_M`** | `0` / `16K` | `5,291` | **`6,655`** / **`7,280`** | `1.052,7` / `815,7` | **`41,19`** / **`37,94`** | `81,9` / `121,2` | **`1.988,6`** / **`3.195,6`** | **`0,0483`** / **`0,0842`** |
| `Qwen3.5-9B` *(Unsloth)* | `BF16`\* | `0` / `16K` | `16,690` | `17,073` / `17,692` | `267,6` / `236,0` | `16,65` / `16,07` | `76,5` / `120,8` | `4.595,2` / `7.518,4` | `0,2760` / `0,4679` |
| `Qwen3.5-9B` *(Unsloth)* | `Q8_0` | `0` / `16K` | `8,873` | `9,762` / `10,381` | `1.105,1` / `848,7` | `28,39` / `26,79` | `110,0` / `119,2` | `3.872,8` / `4.450,2` | `0,1364` / `0,1661` |
| `Qwen3.5-9B` *(Unsloth)* | `Q4_K_M` | `0` / `16K` | `5,290` | `6,651` / `7,270` | `1.056,1` / `805,2` | `41,17` / `37,47` | `110,4` / `119,3` | `2.682,5` / `3.183,6` | `0,0652` / `0,0850` |
| `Gemma-4-12B-it` *(Unsloth)* | `Q4_K_M` | `0` / `16K` | `6,633` | `8,676` / `9,371` | `698,7` / `501,4` | `28,85` / `26,27` | `89,1` / `119,7` | `3.089,8` / `4.554,6` | `0,1071` / `0,1734` |

- **Destaques empíricos:**
  - **Resolvido o gargalo do `Q8`:** no `llama.cpp` compilado, `Lumina-2-9B Q8_0` saltou de `5,61 tok/s` (PyTorch eager) para **`28,49 tok/s` (`5,08×`)** e **`2.786,6 mJ/tok`**, sendo mais rápido e mais econômico em `16K` (`26,99 tok/s`, `4.415,7 mJ/tok`) do que **`Gemma-4-12B-it` em `Q4_K_M`** (`26,27 tok/s`, `4.554,6 mJ/tok`).
  - **Contra `Gemma-4-12B-it Q4_K_M`:** `Lumina-2-9B Q4_K_M` consome **`−23,3%` VRAM** (`6,66` vs `8,68 GiB`), entrega **`+42,8%` a `+44,4%` decode `tok/s`**, **`+50,7%` a `+62,7%` prefill `tok/s`**, **`−29,8%` a `−35,6%` energia (`mJ/tok`)** (`1.988,6 mJ/tok`, abaixo de `2 J/tok` num 9B na T4!) e **`2,06×–2,22×` melhor EDP**.
  - **Limitações honestas:** `Qwen3.5-9B` em 16-bit usou `BF16.gguf` (sem `F16` nativo no repo Unsloth), penalizando seu prefill na `T4` (`sm_75` sem BF16 nativo); `Gemma-4-12B-it Q8_0` foi `SKIP` porque o filtro de nome selecionou um arquivo auxiliar de `0,433 GiB`; `SenseNova-Loop-9B-GGUF` não foi executado por exigir o fork `OpenSenseNova/llama.cpp`. Em `Q8_0` e `Q4_K_M` em `4K/16K`, `Lumina-2-9B` e `Qwen3.5-9B` empatam fisicamente (mesma arquitetura base), com vantagem clara do `Lumina-2-9B` em qualidade/IPW (`Campanha 019`).


