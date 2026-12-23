# LLM2-Lab — Família **Lumina**

Laboratório Python/PyTorch de pesquisa e engenharia em modelos de linguagem híbridos recorrentes **de baixíssimo consumo de VRAM, energia e contexto longo**, com validação empírica estrita em GPU real (`NVIDIA Tesla T4` e `L4/A100`).

> **Princípio científico:** cada ganho alegado aqui foi medido em hardware real, com hardware de referência idêntico, medições de energia via NVML e registro explícito de limitações e experimentos descartados em [`VALIDATION.md`](VALIDATION.md).

---

## 🏆 Estado Atual — `Lumina-2-9B v2.0` Encerrado & Publicado (13/12/2026)

O **`Lumina-2-9B v2.0`** (`9,653B` parâmetros únicos, multimodal **Texto + Visão + Contexto Extremo `256K`**, PT-BR + EN + Raciocínio, **`0/100` recusas** re-auditadas diretamente no `v2.0` em `21/12/2026`) encerra oficialmente a geração **Lumina 2**. Construído sobre a arquitetura híbrida **`24L Gated DeltaNet + 8L Global Attention + ViT 27L + 15 MTP`** (base `ornith-ai/Ornith-1.5-9B`, MIT), combina o treino contínuo `Muon` da Onda 2 (`v1.0`, que também dispõe dos sidecars PyTorch opcionais `Engram v2`, `MLAfication c_KV=512` e `TEAL 40%`, não ativos no GGUF) com o pós-treino final da **Onda 3b (`Colab L4`)**: **OPD** (`280` passos, `2` épocas, `230.302` tokens, `loss 0,9644 → 0,0522`) + **Darwin-RSI** (`58/60` = `96,7%` soluções verificadas concisas).

### Artefatos Oficiais no Hugging Face *(Públicos)*
- **BF16 + Sidecar MTP:** [`Lennister/Lumina-2-9B-v2.0`](https://huggingface.co/Lennister/Lumina-2-9B-v2.0) (**`775` chaves no índice** = `760` base + `15` em `mtp_head.safetensors`, `19,33 GB`, público).
- **GGUF + `imatrix` + Multimodal:** [`Lennister/Lumina-2-9B-v2.0-GGUF`](https://huggingface.co/Lennister/Lumina-2-9B-v2.0-GGUF) (`F16` `18,41 GB`, `Q8_0` `9,79 GB`, `Q6_K` `7,56 GB`, `Q5_K_M` `6,67 GB`, `Q4_K_M` `5,83 GB`, `IQ3_M` `4,58 GB`, `mmproj-F16` `0,92 GB`, `.imatrix`, público).

### Ringue Físico NVML (`Kaggle 2× Tesla T4`, `sm_75`, `llama-bench` `pp=512 / tg=128`)

#### Sem Quantização (`F16` / `BF16` — comparação limpa de arquitetura, `llama.cpp 6a72ead`)

| Modelo | Formato | `d=0` Prefill (`tok/s`) | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM | `d=16K` `EDP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Lumina-2-9B v2.0`** | `F16` | **`1407,69`** 🏆 | `16,79` | **`4144,7`** 🏆 | **`16,66 GiB`** 🏆 | `16,21` | **`7158,5`** 🏆 | **`17,29 GiB`** 🏆 | **`0,4416`** 🏆 |
| `Qwen3.5-9B` | `BF16` | `265,17` | **`16,84`** 🏆 | `4179,3` | `17,00 GiB` | **`16,26`** 🏆 | `7526,5` | `17,63 GiB` | `0,4629` |
| `Gemma-4-12B-it` | `BF16` | `168,97` | `10,66` | `7215,8` | `24,61 GiB` | `10,28` | `11673,2` | `25,30 GiB` | `1,1355` |

#### Guia de Quantizações do `Lumina-2-9B v2.0` (`F16` → `IQ3_M`)

| Formato | Tam. (`GiB`) | `d=0` Decode (`tok/s`) | `d=0` Energia (`mJ/tok`) | `d=0` VRAM | `d=16K` Decode (`tok/s`) | `d=16K` Energia (`mJ/tok`) | `d=16K` VRAM | `d=16K` `EDP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F16`** *(sem quant)* | `17,14` | `16,78` | `5587,6` | `16,74 GiB` | `16,21` | `6991,4` | `17,36 GiB` | `0,4313` |
| **`Q8_0`** | `9,11` | `29,19` | `2661,2` | `9,76 GiB` | `27,44` | `4302,1` | `10,39 GiB` | `0,1568` |
| **`Q5_K_M`** | `6,21` | `38,22` | `2150,2` | `7,29 GiB` | `35,28` | `3375,9` | `7,92 GiB` | `0,0957` |
| **`Q4_K_M`** *(recomendado)* | `5,43` | **`42,19`** 🏆 | **`1968,0`** 🏆 | `6,66 GiB` | **`38,70`** 🏆 | **`3055,0`** 🏆 | `7,28 GiB` | **`0,0789`** 🏆 |
| `IQ3_M` *(descartado no L3)* | `4,26` | `34,95` | `2799,1` | **`5,65 GiB`** 🏆 | `32,84` | `3693,7` | **`6,28 GiB`** 🏆 | `0,1125` |

- **Destaques físicos:** em `16K` sem quantização (`F16` vs `BF16`), `Lumina-2-9B v2.0` é **`1,58×` mais rápido**, usa **`−8,02 GiB` VRAM**, consome **`−38,7%` energia** e tem **`2,57×` melhor EDP** que `Gemma-4-12B-it`; em `Q4_K_M @ 16K` é **`1,47×` / `−32,9%` / `2,20×` EDP** (e **`1,56×` / `−36,2%` / `2,45×` EDP** em `Q8_0`), crescendo apenas **`+640 MiB` (`+0,625 GiB`)** de VRAM entre `0` e `16K`. Exportar `F16` em vez de `BF16` entregou **`5,31×`–`8,33×`** de prefill na `T4`.
- **`MTP` recomendado no `llama-server` (`--spec-type draft-mtp --spec-draft-n-max 2`):** no sweep `K=0/2/4/6` do **Lab 1B** (`llama.cpp 50283ac`, `2× T4`, prompt único curto `enable_thinking=False`, detalhes em [`VALIDATION.md`](VALIDATION.md) e [`docs/PRINCIPIA_LUMINA_THEORIES.md`](docs/PRINCIPIA_LUMINA_THEORIES.md)), **`K=2`** foi o ponto ótimo em ambas as quantizações: em **`Q8_0`**, **`40,75` vs `27,96 tok/s` (`+45,7%`)**, aceitação **`71,79%`**, **`2533,3` vs `4345,1 mJ/tok` (`−41,7%`)** e **`EDP 0,0622` (`2,50×`)**; em **`Q4_K_M`**, **`45,57` vs `40,01 tok/s` (`+13,9%`)**, aceitação **`68,75%`**, **`2527,3` vs `3063,2 mJ/tok` (`−17,5%`)** e **`EDP 0,0555` (`1,38×`)** (revertendo a regressão de `K=6`: `29,29 tok/s`, `−26,8%`). Trade-off: `+0,37–0,47 GiB` VRAM e prefill `pp_tok_s` menor (`~136` vs `~202–214 tok/s`).

### Bateria Completa das 4 Waves (`Lumina-2-9B-v2.0-Q8_0` + `mmproj-F16`, `2× T4`, `26/26` concluídos)

**Todos os 26 benchmarks concluídos** + **`0 / 100` recusas** (tabela completa com IC 95% e tempos em [`VALIDATION.md`](VALIDATION.md)):

| Wave | Benchmark | `Lumina-2-9B v2.0 (Q8_0)` | Referência Oficial (Contexto) |
|---|---|---:|---|
| **A (Texto)** | **MMLU-Redux** (`300`) | **`81,33%`** (`244/300`) | `Qwen3.5-9B: 91,1%` |
| **A (Texto)** | **IFEval** (`541`, strict / loose) | **`73,94%`** *(loose `75,79%`)* | `Qwen3.5-9B: 91,5%` |
| **A (Texto)** | **MMLU-Pro** (`300`) | **`66,33%`** (`199/300`) | `Qwen3.5-9B: 82,5%` |
| **A (Texto)** | **GPQA-Diamond** (`198`) | **`51,52%`** (`102/198`) | `Qwen3.5-9B: 81,7%` · `Qwen3.8-27B: 89,2%` |
| **A (Texto)** | **SuperGPQA** (`200`) | **`39,50%`** (`79/200`) | `Qwen3.5-9B: 58,2%` |
| **A (Texto)** | **IFBench** (`300`, strict / loose) | **`38,00%`** *(loose `41,33%`)* | `Qwen3.5-9B: 64,5%` · `Qwen3.8-27B: 79,5%` |
| **A (Texto)** | **AIME-2026** (`30`) | **`36,67%`** (`11/30`) | — |
| **A (Texto)** | **typed-decisions** (`200` / `1000`, **GBNF**) | **`34,50%`** *(sem GBNF `24,7%`)* | — |
| **B (Math/Code/Ctx)** | **GSM8K** (`500`) | **`94,20%`** 🏆 (`471/500`) | — *(salto vs `58–80%` no v1.0)* |
| **B (Math/Code/Ctx)** | **RULER-4K-56K** (`32`) | **`100,00%`** 🏆 (`32/32`) | `4K/16K/32K/56K = 100% / 100% / 100% / 100%` |
| **B (Math/Code/Ctx)** | **MATH-500** (`500`) | **`67,60%`** (`338/500`) | — |
| **B (Math/Code/Ctx)** | **Global-PIQA** (`300`, 6 idiomas) | **`66,67%`** (`200/300`) | `Qwen3.5-9B: 83,2%` |
| **B (Math/Code/Ctx)** | **GraphWalks** (`100`, F1) | **`36,11%`** | — |
| **B (Math/Code/Ctx)** | **LiveCodeBench-v6** (`100`) | **`32,00%`** (`32/100`) | `Qwen3.5-9B: 65,6%` · `Qwen3.8-27B: 90,3%` |
| **B (Math/Code/Ctx)** | **LongBench-v2** (`71`) | **`22,54%`** (`16/71`) | `Qwen3.5-9B: 55,2%` |
| **C (Visão)** | **MathVista-mini** (`300`) | **`76,33%`** 🏆 (`229/300`) | **`GPT-5-Nano: 71,5%`** · **`Gemini-2.5-Flash-Lite: 72,8%`** · `Qwen3.5-9B: 85,7%` |
| **C (Visão)** | **MMMU-Pro** (`300`) | **`52,00%`** (`156/300`) | `Qwen3.5-9B: 70,1%` |
| **C (Visão)** | **MMMU** (`300`) | **`50,00%`** (`150/300`) | `Qwen3.5-9B: 78,4%` |
| **C (Visão)** | **MathVision** (`304`) | **`31,25%`** (`95/304`) | `Qwen3.5-9B: 78,9%` · `Qwen3.8-27B: 90,0%` |
| **C (Visão)** | **RealWorldQA** (`300`) | **`69,67%`** (`209/300`) | `Qwen3.5-9B: 80,3%` · `Qwen3.8-27B: 85,9%` |
| **C (Visão)** | **MMStar** (`300`) | **`58,33%`** (`175/300`) | `Qwen3.5-9B: 79,7%` |
| **D (OCR/Doc)** | **OCRBench** (`300`) | **`81,00%`** 🏆 (`243/300`) | **`GPT-5-Nano: 75,3%`** · `Gemini-2.5-Flash-Lite: 82,5%` · `Qwen3.5-9B: 89,2%` |
| **D (OCR/Doc)** | **AI2D** (`300`) | **`69,67%`** (`209/300`) | `GPT-5-Nano: 81,9%` · `Qwen3.5-9B: 90,2%` |
| **D (OCR/Doc)** | **HallusionBench** (`200`) | **`43,00%`** (`86/200`) | `GPT-5-Nano: 58,4%` · `Qwen3.5-9B: 69,3%` |
| **D (OCR/Doc)** | **olmOCR-bench** (`150`, 5 splits) | **`39,33%`** (`59/150`) | — |
| **D (OCR/Doc)** | **ExtractBench-short** (`60` docs, **GBNF**) | **`12,44%`** (`331/2661`) | — *(antes `0,00%` sem GBNF)* |

> **Referência histórica (`Lumina-2-9B v1.0`, `Q4 vs Q4` na `L40S`, `5,209 GiB` VRAM):** `val_ppl = 7,5748`, `DocVQA 85,0%`, `ChartQA 82,5%`, `ARC-C 49,0%`, `RULER 64K/128K/256K = 100% / 100% / 100%` (`0/100` recusas), vencendo `Ornith-1.5-9B-Q4` (`1–0`, `ARC-C p=0,041`) e `Qwen3.5-9B-Q4` (`2–0`, `ARC-C p=0,035`, `GSM8K p<1e-7`). Detalhes completos em [`VALIDATION.md`](VALIDATION.md).

---

## 🔭 Próximo Ciclo — `Lumina 3` (`6B–12B`, Eficiência Extrema + Multimodal)

O fechamento honesto do `Lumina-2-9B v2.0` + a varredura de fronteira de dezembro/2026 (`Artificial Analysis` + `arXiv`/`HF Papers`) definiram o contrato oficial do **`Lumina 3`** (dossiê completo em [`docs/LUMINA3_RESEARCH_DOSSIER_DEC2026.md`](docs/LUMINA3_RESEARCH_DOSSIER_DEC2026.md)):
1. **Base & Teacher:** aguardar um eventual **`Qwen 4` `6B–12B`** (nativamente multimodal + PLE em RAM + `MTP`), com **Plano B** na melhor base `6B–12B` *mainline* `llama.cpp` (hoje **`Qwen/Qwen3.5-9B` oficial**, #1 multimodal `≤12B` no Artificial Analysis) + Teacher **`Qwen/Qwen4-35B-A3B`** (`3B` ativos).
2. **Alavancas de Eficiência & Inteligência (Mix `30%` Visão / `30%` PT-BR + Uso Real + Uncensored / `20%` Código-RLVR / `20%` STEM-Math):**
   - **Sem *Thinking Collapse* (`arXiv:2612.17319`):** **`StratEdit`** (`2612.04220`, `<0,3%` pesos sem RL, `−57%` tokens) + **`MinRSI`** (`2612.07676`, LoRA `r=32` + `Dr. GRPO`) + **`ARG`** (`2612.11646`) + **`ErrorBook-RSI`** (`2612.16674`, zero regressão).
   - **Visão de alta fidelidade:** replay visual contínuo (`30%`) com **`DreamRealm`** (`2611.06433`, `+8,4 pp` em `HallusionBench`) + **`GEM-MM`** (`2611.20016`) + **`ResiSight`** (`2612.16368`, compressão de tokens visuais).
   - **Inferência & Runtime validados na campanha *Principia Lumina* (`9B` real + NVML):** **`MTP --spec-draft-n-max 2`** (`+45,7%` vel., `2,50×` EDP no `Q8_0`), **`Symbolic Offload`** (`36,05×` menos `J/resolvido`, `100%` acc em STEM computacional), **`Neuro-CDCL + Jevons-TCAM`** (`−100%` falhas estruturais, `0,008%` CPU), **`Merkle-KV`** (`−54%` energia de prefill), **`Amnesic Waves`** (`+40 pp` pós-*Frame Lock*), **`SDM-RAM`** (`100%` recall `10K` fatos, `0 MiB` VRAM), `imatrix` (`F16` / `Q8_0` / `Q6_K` / `Q5_K_M` / `Q4_K_M`, sem `IQ3_M`), `KV-INT8` e GBNF. Ver catálogo completo (aprovados + descartados + curva `65M / 100M tokens`) em [`docs/PRINCIPIA_LUMINA_THEORIES.md`](docs/PRINCIPIA_LUMINA_THEORIES.md).
3. **Portão Rígido de Vitória & Protocolo de Ringue:** (a) `0/100` recusas re-auditado no release final, (b) empatar ou superar a base oficial em Visão + Uso Real + STEM, (c) **`≥1,5×` menos `Joules/tarefa`** medidos em GPU real, (d) **Ringue Principal 100% em `F16` puro (sem quantização)** entre modelos + tabela separada de quantizações (`F16 → Q4_K_M`) exclusiva do `Lumina 3`. Detalhes em [`docs/LUMINA3_BLUEPRINT.md`](docs/LUMINA3_BLUEPRINT.md), [`docs/LUMINA3_RESEARCH_DOSSIER_DEC2026.md`](docs/LUMINA3_RESEARCH_DOSSIER_DEC2026.md) e [`docs/LUMINA_TECH_STACK.md`](docs/LUMINA_TECH_STACK.md).

---

## 📦 Baseline Anterior — `Lumina-1-4B v2` Congelado (29/11/2026)

O **`Lumina-1-4B v2`** (`4,071B` parâmetros, **Stages 1–3 concluídos e congelados**) converte 75% das camadas de atenção em recorrência linear **`GQA-DeltaNet`** de estado $O(1)$ (`27L`), preserva `9L` de atenção global posicionadas por **`HALO`** com **`KV-INT8` + `QSA` (`r=4, top=256`)**, e empacota pesos com kernels **Triton agrupados** (`Lumina-Q8 / Q6 / Q5 / Q4`) selecionados pelo espectro de **Marchenko–Pastur**.

### Placar Real do Ringue 4B (`Tesla T4` + `Stage 3 Final` na `A100-80GB`)

| Modelo | VRAM (`2K`) | Decode `2K` (`tok/s`) | Energia `2K` (`mJ/tok`) | **`64K` na T4** | `RULER 4K/8K/16K` | `HellaSwag` | `ARC-E` | `ARC-C` | `PIQA` | `WinoGrande` | `GSM8K` |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| **`Lumina-1-4B` (Stage 3 Final)** | **4,26 GiB** *(Q8)* | **28,02** *(Q8)* | **2.330** *(Q8)* | **✅ `12,41 tok/s`** | **100 / 100 / 100%** 🏆 | **46,25%** | **73,75%** | **47,50%** | **78,75%** | 62,50% | **10,0%** |
| **`Lumina-1-4B Q4 + QSA`** *(Stage 2b)* | **2,73 GiB** 🏆 | **34,13** 🏆 | **1.918** 🏆 | **✅ `12,41 tok/s`** | 100 / 83 / 83% | **47,50%** | 72,50% | 43,75% | 76,25% | 55,00% | **10,0%** |
| `Qwen/Qwen3-4B-Instruct-2507` *(doador)* | 7,91 GiB | 12,16 | 5.608 | ❌ OOM (`≥8K`) | 100 / OOM / OOM | 45,00% | 83,75% | 53,75% | 77,50% | 78,75% | 20,0% |
| `Qwen/Qwen3.5-4B` (FP16) | 8,07 GiB | 17,54 | 3.841 | ❌ OOM (`≥8K`) | 100 / OOM / OOM | 53,75% | 76,25% | 48,75% | 83,75% | 71,25% | 10,0% |
| `occ-ai/OCC-4B` (FP16) | 8,07 GiB | 17,37 | 3.903 | ❌ OOM (`≥8K`) | 100 / OOM / OOM | 53,75% | 76,25% | 50,00% | 83,75% | 70,00% | 5,0% |
| `google/gemma-4-E2B-it` (FP16\*) | 9,54 GiB | 16,42 | 3.789 | ❌ OOM (`≥32K`) | 100 / 100 / 100% | 30,00%\* | 32,50%\* | 21,25%\* | 57,50%\* | 46,25%\* | 5,0%\* |

*\*`gemma-4-E2B-it` sofre overflow numérico conhecido em FP16 puro sem BF16 na T4 (no `RULER` de geração fez `100%` até `16K` e deu OOM em `32K/64K`).*

### Destaques Empíricos Verificados
- **Contexto longo sem OOM:** único modelo 4B do Ringue a rodar `32K` e **`64K` na T4** — **`12,41 tok/s`** em `64K` com `QSA (r=4, top=256) + KV-INT8` (**`5,47×`** mais rápido e **`−81,5%`** energia vs atenção densa, com **0 perda no `RULER 4K/8K/16K`**).
- **Eficiência recorde na T4:** `Lumina-Q4` atinge **`34,13 tok/s`** e **`1.918 mJ/tok`** (< 2 J/tok) em **`2,73 GiB`** (`1,95×` mais rápido que `Qwen3.5-4B` e `2,81×` que o doador `Qwen3-4B`).
- **Qualidade pré-Stage 3:** `Lumina-Q8` já supera o doador em `HellaSwag` (`46,25%` vs `45,0%`), empata em `PIQA` (`77,5%`) e empata com `Qwen3.5-4B` no `GSM8K` (`10,0%`), restando o **Stage 3 (`OPD` com `Qwen3-14B` + `MTP`)** na A100 para fechar o gap de `LAMBADA` (`13,31` vs `3,95`) e raciocínio.

---

## 🧠 Arquitetura & Tecnologias Validadas (`Lumina 1 → Lumina 2 → Lumina 3`)

| Componente | Onde Está | Resultado Validado |
|---|---|---|
| **Híbrido `GQA-DeltaNet (27L)` + `HALO (9L)` + `QSA`** | [`src/llm2/architectures/fractal_delta.py`](src/llm2/architectures/fractal_delta.py) | `5,47×` decode em `64K`, estado $O(1)$ nos 75% recorrentes |
| **Perfis `Lumina-Q8/Q6/Q5/Q4` + `Marchenko–Pastur`** | [`src/llm2/architectures/profiles.py`](src/llm2/architectures/profiles.py), [`triton_quarot.py`](src/llm2/architectures/triton_quarot.py), [`sub4bit.py`](src/llm2/architectures/sub4bit.py) | `34,13 tok/s` (`Q4`), `28,02 tok/s` (`Q8` lossless) |
| **`CUDAGraphs Eager` + `SelfSpeculativeMTPDecode`** | [`src/llm2/research/decode_optimization.py`](src/llm2/research/decode_optimization.py) | Paridade greedy `64/64`, captura em `0,6–0,8s` |
| **`CKDA` ($\alpha \in [-1,1], \beta \in [0,2]$)** *(Lumina 2)* | [`src/llm2/architectures/round2_experiments.py`](src/llm2/architectures/round2_experiments.py) | Paridade `len=64` e extrapolação `2×`: **`52,6% → 100,0%`** |
| **`ReLU²` nativo + `Log-Linear Fenwick` + `2 KV` + `Post-SDPA Gate`** *(Lumina 2)* | [`src/llm2/architectures/round3_experiments.py`](src/llm2/architectures/round3_experiments.py) | Venceu baseline denso (`−0,186 nats`), `40,3%` zeros exatos na FFN |
| **`EngramTableCPU` (RAM *pinned* multi-head 2/3-gram)** *(Lumina 2)* | [`src/llm2/architectures/engram_offload.py`](src/llm2/architectures/engram_offload.py) | **`2,0 GiB` em RAM = `2,5 MiB` VRAM** (`0,475 ms/tok`) |
| **`MuonAdamW` (`sm_75` fix + `Polar Express` + `NorMuon`)** | [`src/llm2/optim.py`](src/llm2/optim.py) | **`−1,64 nats`** sobre `AdamW` em FP32 na T4 |
| **Multimodal `SigLIP 2` + `MetaQueryBridge`** | [`src/llm2/multimodal/`](src/llm2/multimodal/) | Estado $O(1)$ constante entre 1 imagem e GIF 8 frames (`C015`/`C017`) |

Veja o inventário completo (incluindo experimentos **descartados empiricamente** como `C3`, `C6`, `E3`, `E4`, `E5`) em [`docs/LUMINA_TECH_STACK.md`](docs/LUMINA_TECH_STACK.md) e o roteiro de escala em [`docs/LUMINA_MASTER_ROADMAP.md`](docs/LUMINA_MASTER_ROADMAP.md).

---

## 📁 Estrutura do Repositório

```text
├── README.md                                  # Visão geral e benchmarks atuais
├── VALIDATION.md                              # Histórico completo de medições reais em GPU/CPU
├── AGENTS.md                                  # Regras de governança e invariantes de correção
├── pyproject.toml                             # Dependências e configuração do pytest
├── src/llm2/
│   ├── architectures/                         # FractalDelta, QSA, perfis Q8–Q4, Triton, Engram, CKDA, Fenwick
│   ├── multimodal/                            # SigLIP 2 VisionSpatialProjector, MetaQueryBridge, VLM data/trainer
│   ├── research/                              # Cirurgia RADLADS, OPD, CUDAGraphs/MTP decode, harness de benchmarks
│   ├── model.py / optim.py / trainer.py       # Transformer baseline, RMSNorm CUDA, MuonAdamW, Trainer
├── scripts/
│   └── lumina_1_4b_v2_stage3_opd_mtp_a100.py  # Script pronto do Stage 3 (OPD Qwen3-14B + MTP) para Colab A100
├── tests/                                     # Suíte determinística de invariantes, causalidade e paridade
├── configs/                                   # Configurações YAML reprodutíveis
└── docs/
    ├── README.md                              # Índice da documentação
    ├── LUMINA_MASTER_ROADMAP.md               # Roteiro oficial Lumina 1 → Lumina 2 → Nano Lumina
    ├── LUMINA_TECH_STACK.md                   # Stack consolidado (Lumina 2, Lumina 1, Plano Lumina 3 e Descartados)
    ├── results/                               # Relatórios completos por campanha (C0015–C018)
    ├── technical/                             # Guias técnicos de energia/VRAM e TTT
    └── archive/                               # Planos antigos, runbooks dos Ciclos 1–5 e discussões
```

---