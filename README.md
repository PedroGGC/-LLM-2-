# LLM2-Lab — Família **Lumina**

Laboratório Python/PyTorch de pesquisa e engenharia em modelos de linguagem híbridos recorrentes **de baixíssimo consumo de VRAM, energia e contexto longo**, com validação empírica estrita em GPU real (`NVIDIA Tesla T4` e `L4/A100`).

> **Princípio científico:** cada ganho alegado aqui foi medido em hardware real, com hardware de referência idêntico, medições de energia via NVML e registro explícito de limitações e experimentos descartados em [`VALIDATION.md`](VALIDATION.md).

---

## 🏆 Estado Atual — `Lumina-1-4B v2` (28/11/2026)

O **`Lumina-1-4B v2`** (`4,071B` parâmetros) converte 75% das camadas de atenção em recorrência linear **`GQA-DeltaNet`** de estado $O(1)$ (`27L`), preserva `9L` de atenção global posicionadas por **`HALO`** com **`KV-INT8` + `QSA` (`r=4, top=256`)**, e empacota pesos com kernels **Triton agrupados** (`Lumina-Q8 / Q6 / Q5 / Q4`) selecionados pelo espectro de **Marchenko–Pastur**.

### Placar Real do Ringue 4B (`1× NVIDIA Tesla T4 — 14,56 GiB VRAM`)

*(Lumina-1-4B em `Stage 2b`, **antes** do `Stage 3 OPD` com `Qwen3-14B` na Colab A100)*

| Modelo | VRAM (`2K`) | Decode `2K` (`tok/s`) | Energia `2K` (`mJ/tok`) | **`64K` na T4** | `HellaSwag` | `ARC-E` | `ARC-C` | `PIQA` | `WinoGrande` | `GSM8K` *(0-shot)* |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`Lumina-1-4B Q8 + QSA`** *(lossless)* | **4,26 GiB** | **28,02** | **2.330** | **✅ `12,41 tok/s` (`4,15 GiB`)** | **46,25%** | **73,75%** | **46,25%** | **77,50%** | **67,50%** | **10,0%** |
| **`Lumina-1-4B Q4 + QSA`** *(Fast)* | **2,73 GiB** | **34,13** | **1.918** | **✅ `12,41 tok/s` (`4,15 GiB`)** | **47,50%** | 72,50% | 43,75% | 76,25% | 55,00% | **10,0%** |
| `Qwen/Qwen3-4B-Instruct-2507` *(doador FP16)* | 7,91 GiB | 12,16 | 5.608 | ❌ OOM (`≥8K`) | 45,00% | 83,75% | 53,75% | 77,50% | 78,75% | 20,0% |
| `Qwen/Qwen3.5-4B` (FP16) | 8,07 GiB | 17,54 | 3.841 | ❌ OOM (`≥8K`) | 53,75% | 76,25% | 48,75% | 83,75% | 71,25% | 10,0% |
| `occ-ai/OCC-4B` (FP16) | 8,07 GiB | 17,37 | 3.903 | ❌ OOM (`≥8K`) | 53,75% | 76,25% | 50,00% | 83,75% | 70,00% | 5,0% |
| `google/gemma-4-E2B-it` (FP16\*) | 9,54 GiB | 16,42 | 3.789 | ❌ OOM (`≥32K`) | 30,00%\* | 32,50%\* | 21,25%\* | 57,50%\* | 46,25%\* | 5,0%\* |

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

## ⚡ Início Rápido

### Instalação & Testes
```bash
pip install -e ".[dev]"
python -m pytest -q                  # Suíte completa em CPU
python -m pytest -q -m cuda          # Testes dedicados em GPU CUDA
```

### Stage 3 do `Lumina-1-4B v2` na Colab A100 (`OPD` com `Qwen3-14B` + `MTP`)
```bash
export HF_TOKEN="hf_..."
export LUMINA_STAGE2B_CKPT="/content/lumina_1_4b_v2_stage2b_ckpt"
export LUMINA_STAGE3_OUT="/content/lumina_1_4b_v2_stage3_final_ckpt"
python scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py
```

---

## 🔬 Limitações Conhecidas e Próximos Passos

1. **Stage 3 (`02/12/2026`, Colab A100):** rodar `OPD` contra `Qwen/Qwen3-14B` + 1 camada `TiedMTPHead` para elevar `LAMBADA` e `GSM8K` e congelar o `Lumina-1-4B`.
2. **Escala do `E7` (`ReLU² + Fenwick + 2 KV`):** os ganhos da Rodada 3 foram medidos em `30M FP32` (`300` passos) e serão revalidados em `BF16` na A100 ao iniciar o **`Lumina 2` (`8B–14B` multimodal)**.
3. **Sem promessas sem benchmark:** todos os números de eficiência, memória e qualidade dependem do hardware e precisão testados (detalhes e ressalvas em [`VALIDATION.md`](VALIDATION.md)).
