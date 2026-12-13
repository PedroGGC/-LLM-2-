# Dossiê Estratégico de Fronteira — **`Lumina 3`** (`6B–12B`, Dezembro/2026)

> **Data da varredura:** 13 de dezembro de 2026  
> **Fontes primárias verificadas ao vivo:** `artificialanalysis.ai/models/open-source` (`All`, `Small 4B–40B`, `Tiny ≤4B`), `arxiv.org` e `huggingface.co/papers` (Nov–Dez 2026), cruzadas com [`docs/technical/GUIA_ALAVANCAS_ENERGIA_VRAM.md`](technical/GUIA_ALAVANCAS_ENERGIA_VRAM.md), [`docs/LUMINA_TECH_STACK.md`](LUMINA_TECH_STACK.md) e os resultados empíricos do fechamento do `Lumina-2-9B v2.0` ([`VALIDATION.md`](../VALIDATION.md)).

---

## 1. Contrato de Design Fechado do **`Lumina 3`** (`6B–12B`)

1. **Base & Janela de Espera:** aguardar primeiro a janela de um eventual **`Qwen 4` menor (`6B–12B`, nativamente multimodal + PLE offloadable em RAM + `MTP`)**.
2. **Plano B (com gatilho):** se a Qwen não lançar `6B–12B`, partir da melhor base aberta `6B–12B` com suporte *mainline* `llama.cpp` (hoje **`Qwen/Qwen3.5-9B` oficial**, Apache 2.0) destilada do **`Qwen/Qwen4-35B-A3B`** (ou `Qwen4-27B`). *(Descartados como base: `MyEcoria/olala-VL` e `WebBrain-LingLoop-VL-8B-A1.3B` — ambos exigem forks custom do `llama.cpp`, e `olala-VL` ficou em `46,6%` médio de visão.)*
3. **Alvo de Eficiência (sem sacrificar nota):** notas e uso real **iguais ou superiores** com **menor consumo (`Joules/tarefa`) e maior `tok/s`**, multiplicando 3 alavancas em software puro: **raciocínio adaptativo conciso** (`StratEdit` + `MinRSI` + `reasoning_effort`) × **`MTP` nativo validado no `llama-server`** × **`imatrix` + `KV-INT8`** (`F16` / `Q8_0` / `Q6_K` / `Q5_K_M` / `Q4_K_M`, sem `IQ3_M`).
4. **Mix de Pós-Treino (em todas as fases):** **30%** Visão / OCR / Anti-alucinação *(replay contínuo — zero drift)* · **30%** PT-BR + Uso Real + Uncensored (`0/100`) · **20%** Código / Terminal / JSON *(RLVR executável + GBNF)* · **20%** STEM / Math conciso.
5. **Portão Rígido de Vitória (Gate):** (a) `0/100` recusas re-auditado no release final, (b) empatar ou superar a base oficial em Visão + Uso Real + STEM (zero regressão), (c) **`≥1,5×` menos `Joules/tarefa`** medidos em GPU real.

---

## 2. Mapa Real do `Artificial Analysis` (Open-Source, 13/12/2026)

### 2.1 Top Teachers de Fronteira (`All Open Source Models`)
| Modelo | Intelligence Index | Progress Index | Parâmetros (Total / Ativos) | Contexto | Velocidade |
|---|---:|---:|---|---:|---:|
| **Kimi K3.1 Pro** | **47** | 337 | 2,8T / **104B** | 1M | 29 tok/s |
| **Amazon Ergo** | **38** | 327 | 1,1T / **55B** | 1M | 335 tok/s |
| **Tencent Hy4** | **35** | 326 | 774B / **50,2B** | 1M | 97 tok/s |
| **Ling 3.2 Flash** | **33** | 320 | 560B / **25B** | 1M | 111 tok/s |
| **DeepSeek V4.1 Flash 1017** | **32** | 321 | 552B / **16B** | 1M | 211 tok/s |
| **GLM-5.3 (Max)** | **32** | 320 | 753B / **40B** | 1M | 86 tok/s |

### 2.2 Faixa `Small (4B–40B)` — 152 modelos (`65` multimodais)
| Modelo | Modalidade | Intelligence | Progress Index | Parâmetros (Total / Ativos) | Contexto | Velocidade | Papel no `Lumina 3` |
|---|---|---:|---:|---|---:|---:|---|
| **Qwen4 35B A3B** *(Xhigh/Low)* | **Multimodal** | **25 / 23** | **305 / 302** | 35B / **3B** (+PLE RAM) | 984K–1M | 117 tok/s | **🏆 Teacher #1 para Colab A100** (supera `Qwen3.8-27B` denso com 1/9 dos ativos) |
| **Inkling 2 Mini** | **Multimodal** | **20** | **300** | 26B / **5,4B** | 1M | 150 tok/s | Referência de raciocínio (`15%` HLE-Diamond) |
| **Nanbeige4.3-33B** | Texto | **20** | **299** | 33B denso | 524K | — | Referência de dados/RLVR |
| **Qwen3.8 27B** *(Xhigh)* | **Multimodal** | **20** | **298** | 27B denso | 256K | 65 tok/s | Teacher alternativo |
| **MiniCPM5-15B-A2.5B** | Texto | **11** | **264** | 15B / **2,8B** | 524K | 111 tok/s | Só texto (sem visão) |
| **K2 Horizon 7B** | Texto | **11** | **256** | **7B denso** | 524K | — | Teto 7B denso só-texto |
| **Qwen3.5-9B (Reasoning)** | **Multimodal** | — | **240** | **9,7B denso** (3:1 híbrido) | 262K | 83–125 tok/s | **🏆 #1 Multimodal ≤12B hoje (Plano B oficial)** |
| **Ling 3.0 Tiny** | Texto | — | **236** | 7,9B / **1,3B** | 262K | 204 tok/s | Referência MoE ultra-fino |
| **Apriel-v1.6-15B-Thinker** | **Multimodal** | — | **234** | 15B denso | 128K | — | Acima de 12B e atrás do Qwen3.5-9B |
| **Gemma 4 12B (Reasoning)** | **Multimodal** | — | **231** | **12B** (encoder-free) | 262K | — | Forte em código/AIME, mas `2,45×` pior EDP na T4 |
| **Qwen3.5-4B (Reasoning)** | **Multimodal** | — | **231** | 4,7B | 262K | — | Eficiência da família Qwen3.5 |
| **Nemotron Nano 12B v2 VL** | **Multimodal** | — | **201** | 13,2B | 128K | 124 tok/s | Atrás do Qwen3.5-9B |
| **Gemma 4 E4B** | **Multimodal** | **5** | **187** | 8B / **4,5B** (+PLE) | 128K | — | Compacto, teto STEM menor |

### 2.3 Destaques `Tiny (≤4B)`
- **`Nanbeige4.3-3B` (`4,2B`, só texto):** Intelligence **15** / Progress Index **281** (supera modelos 15B–32B).
- **Tiny Multimodal:** `Qwen3.5-2B` (PI 178), `Qwen3-VL-4B` (PI 174), `LFM3-VL-2B` (Int 2, PI 173, `236 tok/s`), `MiniCPM-V 4.6 1.3B` (PI 157).

---

## 3. Descobertas Recentes (Nov–Dez 2026) Selecionadas para o `Lumina 3`

### Pilar 1 — Raciocínio Conciso & Adaptativo
- **`StratEdit` (`arXiv:2612.04220`, 2 dez 2026):** edição estática de **`<0,3%` dos pesos** via direções de Fisher acopladas ao comprimento (sem RL, zero overhead). Corta `<think>` em **`57%`**, amplia razão difícil/fácil para `4,3×`, preserva `Qwen3-8B` e sobe **`+10,1 pp` em MATH** no `Qwen3.5-35B-A3B`.
- **Fine-Grained Controllability (`arXiv:2612.10965`, 7 dez 2026):** mascaramento seletivo de atenção em arquiteturas híbridas + multimodais → **`−32,9%` (texto) / `−35,4%` (multimodal)** tokens (até `−77,6%`) com **`+2,3 pp` / `+0,4 pp`** acurácia.
- **`ARG` (`arXiv:2612.11646`, 7 dez 2026):** crédito por token só em falhas (`A_i < 0`) → **`+7,42 pp`** acurácia e **`−8,58 pp`** erros em código/API com `1,39%` overhead.
- **Closed-Loop RLVR (`arXiv:2612.11854`, 7 dez 2026):** diagnóstico e reparo da degeneração de RLVR pós-SFT em agentes pequenos de ferramentas (`UltraTerminal` / `UltraCyber`).

### Pilar 2 — `MTP` Nativo & *Self-Speculative Decoding*
- **`DMTP` (`arXiv:2611.37561`, nov 2026):** combina MTP nativo (1º token) com rascunho em bloco (*DFlash*) → **`+35,6%`** comprimento aceito e **`+17–24%`** throughput em `Qwen3.6/3.8`.
- **`SPIRIT` (`arXiv:2612.08211`, 4 dez 2026):** *self-speculative decoding* sem treino otimizando `tok/s` real → **`1,74×`** em FP16 e **`2,48×`** com self-draft NF4/quantizado preservando distribuição exata.
- **`Bi-SSD` (`arXiv:2612.05672`)** e **`LoopExit` (`arXiv:2612.17080`)**: sub-redes bloco+canal e saída antecipada em prefill *Looped*.

### Pilar 3 — Visão Eficiente & Anti-Alucinação (`30%` do Mix)
- **`ResiSight` (`arXiv:2612.16368`, 10 dez 2026):** auto-destilação *on-policy* com *Cross-Budget Compatibility Gate* — validado no **`Qwen3.5-9B`** retendo apenas **`11,1%` dos tokens visuais** e reduzindo alucinações mesmo a `1%`.
- **`DreamRealm` (`arXiv:2611.06433`, 2 dez 2026):** contrafactuais de alucinação + contraste bidirecional — validado no **`Qwen3.5-9B`** com **`+8,4 pp` no `HallusionBench`** (`Alibaba-VELLDEPTH/DreamRealm`).
- **`GEM-MM` (`arXiv:2611.20016`, nov 2026):** alinhamento guiado por entropia em apenas `3.000` prompts → **#1 no `HallusionBench`** em `Qwen3-VL-4B`.

### Pilar 4 — KV-Cache Sub-4bit, Rotações & Embeddings em RAM
- **`GHA` — Greedy Hadamard Alignment (`arXiv:2612.01389`, 1 dez 2026):** *training-free*, substitui sinais aleatórios do Hadamard por permutações calibradas, elevando qualidade do KV-cache quantizado.
- **`BitDecoding-FP4` (`arXiv:2611.09825`)** e **`Dovetail` (`arXiv:2612.04377`)**: KV-cache nativo em **FP4** dentro de `0,5 pt` do BF16 KV com `2,4×–3,0×` throughput.
- **`N-gram PLE` (`arXiv:2612.13575`)**, **`Chorus` (`arXiv:2611.23386`, `87%` menor que Engram)** e **`Youtu-VL 2.0 Text-Selective Engram` (`arXiv:2611.40926`)**: validam a arquitetura PLE em RAM introduzida no `Qwen 4`.

### Pilar 5 — OPD Seguro, `MinRSI` & Zero Regressão (`ErrorBook-RSI`)
- **OPD Thinking Collapse (`arXiv:2612.17319`, 10 dez 2026):** prova que OPD com contexto longo causa colapso de raciocínio (explicando os gaps do `Lumina 2` em `GPQA`/`LiveCodeBench`).
- **`MinRSI` (`arXiv:2612.07676`, 4–9 dez 2026):** base + verificador binário + **LoRA `r=32`** + **`Dr. GRPO`** sem SFT warmup → iguala RSI pesado em **`1/10` do compute** (`<30h` A100) com **`>2×` eficiência interna de tokens**.
- **`ErrorBook-RSI` (`arXiv:2612.16674`, 10 dez 2026):** caderno duplo de regressões vs ganhos + portão calibrado por ruído → **`−4,0 pp`** regressões colaterais e **`−90%`** perda excedente.
- **`CoRed` (`arXiv:2612.15433`, 9 dez 2026):** TTT aprendendo apenas com falhas (`2×+` problemas resolvidos em `Qwen3-4B`).

---

## 4. Cinco Hipóteses Experimentais Próprias do Lab (`Lumina 3`)

| ID | Hipótese | Experimento A/B Enxuto | Gate de Aprovação |
|---|---|---|---|
| **H-L3.1** | **`StratEdit` antes de `MinRSI` elimina *Thinking Collapse*** — `<0,3%` peso editado via Fisher corta overthinking fácil enquanto `MinRSI` (`LoRA r=32` + `Dr. GRPO`) sobe o teto difícil. | 100 itens (`GPQA` + `MATH-500` + `LiveCodeBench`): Base vs `+StratEdit` vs `+StratEdit+MinRSI`. | `Δ ≥ 0 pp` em acurácia com **`≥1,8×` menos tokens** (`−40%` `Joules/tarefa`). |
| **H-L3.2** | **`ErrorBook-RSI` + `30%` Replay Visual (`DreamRealm` + `GEM-MM`) zera drift visual.** | 1 ciclo com gate a cada 50 passos em `HallusionBench-mini (100)` + `AI2D (100)` + `OCRBench (100)`. | **Zero regressão** vs base oficial e **`≥+3 pp` em `HallusionBench`**. |
| **H-L3.3** | **`ResiSight` leve corta prefill visual mantendo detalhe fino.** | Comparar `100%` vs `25%` tokens visuais em `OCRBench`, `MathVista` e imagens reais. | **`≥2×` prefill visual mais rápido** com queda **`≤1,0 pp`**. |
| **H-L3.4** | **`MTP` nativo validado no `llama-server` + `imatrix` 4-domínios + `KV-INT8`** entrega speedup real multiplicativo com H-L3.1. | Gate Onda 0: Ringue NVML `MTP ON vs OFF` em `Q8_0` e `Q4_K_M` na `2× T4`. | **`≥1,35×` `tok/s`** e **`≥25%` menos `mJ/tok`** com `100%` paridade (`temp=0`). |
| **H-L3.5** | ***Selective-OPD* curto do `Qwen4-35B-A3B`** (só PT-BR, uso real, `0/100` uncensored e JSON/GBNF) sem tocar no raciocínio longo evita *Thinking Collapse*. | A/B vs OPD longo medindo razão difícil/fácil de tokens + `0/100` recusas + `IFBench`/`typed-decisions`. | **`0/100` recusas**, razão difícil/fácil **`≥3,0×`** e **`+10 pp`** em `IFBench`/`typed-decisions`. |

---

## 5. Regra Oficial de Ringue & Tabelas (`Lumina 3`)

- **Ringue Principal (entre modelos):** sempre em **`F16` puro (sem quantização)** para o `Lumina 3` e todos os competidores, com **1 métrica por coluna** (sem células empilhadas com `/`).
- **Tabela de Quantizações (exclusiva do `Lumina 3`):** tabela separada comparando apenas o próprio `Lumina 3` entre `F16`, `Q8_0`, `Q6_K`, `Q5_K_M` e `Q4_K_M` para mostrar o que se ganha/perde em VRAM, velocidade, energia e qualidade.
