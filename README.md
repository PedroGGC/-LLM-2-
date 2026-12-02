# LLM2-Lab — Família **Lumina**

Laboratório Python/PyTorch de pesquisa e engenharia em modelos de linguagem híbridos recorrentes **de baixíssimo consumo de VRAM, energia e contexto longo**, com validação empírica estrita em GPU real (`NVIDIA Tesla T4` e `L4/A100`).

> **Princípio científico:** cada ganho alegado aqui foi medido em hardware real, com hardware de referência idêntico, medições de energia via NVML e registro explícito de limitações e experimentos descartados em [`VALIDATION.md`](VALIDATION.md).

---

## 🏆 Estado Atual — `Lumina-2-9B v1.0` Finalizado (02/12/2026)

O **`Lumina-2-9B v1.0`** (`9,653B` parâmetros únicos, multimodal **Texto + Visão + Contexto Extremo `256K`**, PT-BR + EN + Raciocínio, **`0/100` recusas**) combina a arquitetura híbrida nativa **`24L Gated DeltaNet + 8L Global Attention + ViT 27L + 15 MTP`** (base `ornith-ai/Ornith-1.5-9B`, MIT) com **`Engram v2` em RAM CPU**, **`Muon` contínuo (Onda 2)**, **`MLAfication c_KV=512` (`−62,5%` KV)**, **`TEAL 40%`** e perfis **`Lumina-Q8/Q6/Q5/Q4`** (cabendo em **`5,209 GiB` de VRAM** no perfil `Q4`).

### Placar Simétrico `Ringue v2` (`Q4 vs Q4` na `NVIDIA L40S`, `5,209 GiB` VRAM)

| Modelo (`Lumina-Q4` idêntico) | `val_ppl` | `Mean Quality` | `DocVQA` | `ChartQA` | `ARC-C (200)` | `PIQA (200)` | `GSM8K (50)` | `PT-BR` | `IPW` | McNemar (`Lumina` vs Rival) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Lumina-2-9B-v1.0-Q4`** | **`7,5748`** 🏆 | **`0,7158`** 🏆 | **`85,0%`** 🏆 | **`82,5%`** 🏆 | **`49,0%`** 🏆 | `80,0%` | `58,0%` | `75,0%`\* | **`0,002867`** 🏆 | — |
| `ornith-ai/Ornith-1.5-9B-Q4` | `10,4398` | `0,7113` | `80,0%` | `77,5%` | `44,0%` | `82,0%` | `62,0%` | `81,25%` | `0,002811` | **`1–0`** (`ARC-C p=0,041`) |
| `Qwen/Qwen3.5-9B-Q4` | `9,6744` | `0,5863` | `72,5%` | `70,0%` | `43,5%` | `80,5%` | `4,0%` | `81,25%` | `0,002448` | **`2–0`** (`ARC-C p=0,035`, `GSM8K p<1e-7`) |

*\*Em `Q5/Q6/Q8/BF16`, `Lumina-2-9B v1.0` mantém **`81,25%`** em `PT-BR` e **`7,0132–7,3765`** de `val_ppl` (`Q5` cabe em `6,246 GiB` de VRAM a `25,04 tok/s`).*

### Escada de Quantização (`Q8 → Q4`) & Contexto Extremo (`256K`)
- **Escada `Lumina-2-9B v1.0` (`L40S`):** `Q8` (`9,93 GiB`, `ppl=7,0153`, `ARC-C(100)=56%`) → `Q6` (`8,46 GiB`, `ppl=7,2719`, `20,77 tok/s`) → **`Q5`** (`6,25 GiB`, `ppl=7,3765`, `25,04 tok/s`, `PT-BR=81,25%`) → **`Q4`** (**`5,209 GiB` VRAM**, **`26,54 tok/s`**, **`7.031 mJ/tok`**, **`IPW=0,003483`**).
- **Contexto Extremo (`Lumina-2-9B-v1.0-Q4`):** **`RULER 64K = 100%`** (`17,50 GiB`) → **`128K = 100%`** (`19,36 GiB`) → **`256K = 100%`** (`23,09 GiB`), sem OOM.
- **Alinhamento limpo:** **`0 / 100` recusas (`0,0%`)** na auditoria de 100 prompts (PT-BR + EN).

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

## 🧠 Arquitetura & Tecnologias Validadas para o `Lumina 2`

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
    ├── LUMINA_TECH_STACK.md                   # Stack consolidado (Produção, Lumina 2 e Descartados)
    ├── results/                               # Relatórios completos por campanha (C0015–C018)
    ├── technical/                             # Guias técnicos de energia/VRAM e TTT
    └── archive/                               # Planos antigos, runbooks dos Ciclos 1–5 e discussões
```

---