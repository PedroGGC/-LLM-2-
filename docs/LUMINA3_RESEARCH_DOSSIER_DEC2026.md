# Dossiê Estratégico de Fronteira — **`Lumina 3`** (`6B–12B`, Dezembro/2026)

> **Data da varredura:** 13 de dezembro de 2026 *(atualizado em **27 de dezembro de 2026** — Seção 6)*  
> **Fontes primárias verificadas ao vivo:** `artificialanalysis.ai/models/open-source` (`All`, `Small 4B–40B`, `Tiny ≤4B`, `v5.1.1`), `huggingface.co/spaces/OpenEvals/local-llm-leaderboard`, `arxiv.org`, `huggingface.co/models?sort=trending` e `huggingface.co/papers` (Nov–Dez 2026), cruzadas com [`docs/technical/GUIA_ALAVANCAS_ENERGIA_VRAM.md`](technical/GUIA_ALAVANCAS_ENERGIA_VRAM.md), [`docs/LUMINA_TECH_STACK.md`](LUMINA_TECH_STACK.md), [`docs/PRINCIPIA_LUMINA_THEORIES.md`](PRINCIPIA_LUMINA_THEORIES.md) e os resultados empíricos do fechamento do `Lumina-2-9B v2.0` ([`VALIDATION.md`](../VALIDATION.md)).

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
- **Tabela de Quantizações (exclusiva do `Lumina 3`):** tabela separada comparando apenas o próprio `Lumina 3` entre `F16`, `Q8_0`, `Q6_K`, `Q5_K_M` e `Q4_K_M` *(além de avaliar `GSQ-RCO` `2,5–3,2 bpw` como possível substituto superior ao `IQ3_M` descartado)* para mostrar o que se ganha/perde em VRAM, velocidade, energia e qualidade.

---

## 6. Atualização de Fronteira — Fim de Dezembro (`21–27/12/2026`)

> **Verificação ao vivo (27/12/2026):** `OpenEvals/local-llm-leaderboard` (`v0.1`, atualizado `27/12/2026 22:09 UTC`), `artificialanalysis.ai` (`Intelligence Index v5.1.1`, `23/12/2026`), `huggingface.co/models?sort=trending` e `huggingface.co/papers`.

### 6.1 Novo Benchmark Local: `OpenEvals/local-llm-leaderboard` vs. `Artificial Analysis`

| Dimensão | `OpenEvals/local-llm-leaderboard` *(HF Space, 20/12/2026)* | `Artificial Analysis` *(v5.1.1, 23/12/2026)* |
|---|---|---|
| **Escopo** | **148 execuções** (~12 famílias abertas locais + APIs de referência para medir perda de quantização) | **250+ modelos ativos** (`828` totais: fechados + `155` open-weight) |
| **Artefatos** | Quants reais locais (**`GGUF`**, **`EXL3`**, **`FP8/NVFP4`**, **`GSQ-RCO`**, **`Ora`**, **`QAD`**) em `llama.cpp`, `TabbyAPI` e `vLLM` | Endpoints de API hospedados (precisão de provedor: `FP8`/`BF16`/`FP4`) |
| **Índice** | **`Index v0.1`:** `50% DeepSWE` (`113` tarefas) + `50% Terminal-Bench 2.1` (`88` tarefas), harness único **`Pi 1.10.0`**, **`262K` contexto** (+ `TB 4.1` 50 tarefas) | **`Index v5.1.1`:** 9 provas em 4 pilares (`25%` Knowledge Work, `25%` Coding, `25%` Science, `25%` General — inclui `HLE-Diamond`, `FrontierPhysics`, `TB 4.1`, `FrontierCode 2.0`) |
| **Hardware/Memória** | Reporta `GGUF (GB)`, **`Min. VRAM (GB)` em `262K`**, `Min. unified (GB)`, filtro `Fits in 16–96 GB` e offload de tabelas em RAM/SSD | Sem VRAM/disco/quant local; foco em `$/1M tok`, `Cost/Task`, `tok/s` e `TTFT` |

- **Líderes locais (`OpenEvals`, `27/12/2026`):**
  - **Geral:** `DeepSeek-V4.1-Flash UD-Q2_K_XL` (**`81,4 prov.`**; `201,3 GB` VRAM) · `NemoChonk-Nano-95B-A7B UD-Q4_K_XL` (**`75,9 prov.`**; `56,7 GB` VRAM).
  - **Faixa `≤35B`:** **`Muse-Glimmer-1.5-30B`** (Meta, `29,6B` denso + `1,8B` visão) lidera com folga: **`Q8_0` `75,3`** (`33,3 GB` VRAM), **`UD-Q5_K_M` `74,95`** (`23,2 GB`), **`Ora 2.5bpw` `73,4`** (**`8,9 GB` GGUF / `13,5 GB` VRAM**), **`GSQ-RCO IQ3_S` `72,3`** (`13,4 GB` GGUF / `15,8 GB` VRAM) e **`GSQ-RCO IQ2_XS` `69,8`** (`13,4 GB` VRAM). Em seguida vem **`Qwen4-35B-A3B`**: `NVFP4` **`62,9 prov.`** (`116,2 tok/s`), `ThinkingCap FP8` **`61,7`**, `GSQ-RCO IQ3_XXS` **`60,6 prov.`** (`21,7 GB` VRAM com tabela PLE `20B` em RAM).
  - **Lacuna crítica em `6B–12B`:** **zero modelos densos `6B–12B`** ranqueados na `OpenEvals` até `27/12/2026`. Abaixo disso, `Nanbeige4.3-3B` faz `31,95` (`BF16`) / `25,2` (`Q4_K_M`, mas exige **`51,1 GB` VRAM em `262K`** por KV denso!) e `LFM3-1.7B` faz `5,7` (`Q8_0`). *(Nota: `FermionResearch/Neutrino-2` `1,45 bpw` ficou incompleto com `0,0% DeepSWE / 12,8 TB 2.1`.)*
- **Utilidade para o `Lumina 3`:** complementar o `Artificial Analysis` (visão/ciência ampla) com o protocolo **`OpenEvals`** (`DeepSWE` + `Terminal-Bench 2.1` + `Min. VRAM em 262K`), onde nossa arquitetura híbrida `O(1)` tem vantagem estrutural brutal sobre modelos densos em `262K`.

### 6.2 Novos Modelos Abertos (`21–27/12/2026`) & Status da Espera por Doador `6B–12B`

- **Status do doador prioritário:** **nenhum `Qwen 4 6B–12B` ou `Qwen 4 VL`** lançado entre `21` e `27/12/2026` (`Qwen/Qwen4-35B-A3B` de `08/12` continua sendo o único Qwen4, com `35B core + 20B n-gram PLE + 2B MTP = 57B` totais). Mantém-se a janela de espera para **jan–mar/2027**, com **`Qwen/Qwen3.5-9B`** (Apache 2.0) preservado como Plano B.
- **Lançamentos relevantes da semana (`21–27/12/2026`):**
  1. **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** (`23/12`, `OpenMDW-1.1`, `30B/3B` ativo híbrido `nemotron_h`): `75,7` SWE-Verified, `73,1` SWE-Multilingual, `95,3` SWE Pro V2 → **novo candidato a Teacher #2 (Código & Agentes)** complementar ao `Qwen4-35B-A3B` (multimodal).
  2. **`ISTA-DASLab/*-GSQ-RCO-GGUF`** (`22–24/12`, `Apache-2.0`): quantização mista não-uniforme guiada por sensibilidade de gradiente (`2,50–3,24 bpw`) em GGUF nativo (`llama.cpp`), mantendo `~96%` da nota de `Q8_0` em `~40%` do tamanho → **candidato #1 para substituir o `IQ3_M` descartado** no pacote sub-4-bit do `Lumina 3`.
  3. **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** (`22/12`, `OpenMDW-1.1`, texto puro, `256K`): `4B` híbrido *looped* **`Gated DeltaProduct (GDP) + Attention`** com recorrência latente elástica (`k=1..4` passos em tempo de inferência) — referência arquitetural direta para recorrência híbrida.
  4. **`inclusionAI/Ling-3.3-flash`** (`25/12`, `MIT`, `560B/25B` ativo, texto+imagem+vídeo, `1M`): **`41`** no `AA Index v5.1.1` (`#2` open-weight geral, atrás apenas de `Kimi K3.1 Pro Max` `43` e à frente de `DeepSeek V4.1 Flash` `40`).
  5. **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`21/12`, `95,2B/6,7B` ativo, multimodal `1M`): híbrido **GDP linear-attention + 3-token MTP + shortcut MoE**.
  6. **Outros compactos de nicho (não candidatos a doador geral):** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`8,49B` bidirecional p/ classificação/JSON), `BILGEM-AI/Bilge-9B-base` (turco/inglês), `FermionResearch/Neutrino-2` (`1,45 bpw` instável).

### 6.3 Papers Selecionados (`21–27/12/2026`) Adicionados ao Radar do `Lumina 3`

| Paper (`hf.co/papers`) | Data | Ideia Central Verificada | Aplicação Direta no `Lumina 3` |
|---|---|---|---|
| **`The 2KB Token`** (`2612.40502`) | `23–25/12` | Comprime o KV de **todas as camadas** em `64–72×` num código `int4` compartilhado de `2 KB/tok` com **kernel Triton fundido** (`98,8–99,3%` do `BF16` em LongBench e paridade `32K RULER`; treinado em horas em pesos congelados no `Qwen3-4B` e `Llama-3.1-8B`) | Alternativa/evolução muito superior ao `MLAfication` para compressão extrema de KV-cache nas camadas globais |
| **`ReSink`** (`2612.32186`, `#3` de `25/12`) | `18–25/12` | Mostra por que evicção de KV em **LLMs híbridos recorrentes + atenção** causa loops de repetição (quebra o gatilho de *attention sink* de estado zero) e resolve **sem treino** avaliando o token de fronteira a partir de estado linear zero | Correção *training-free* crítica para contexto infinito / streaming em híbridos `DeltaNet + Attention` |
| **`Concentrated Gradients Amplify Forgetting`** (`2612.32044`) | `18–24/12` | Projeção de gradientes em direção dominante para ajuste contínuo multimodal via **LoRA** sem esquecimento catastrófico | Reforça o nosso **mix `30%` Visão + `ErrorBook-RSI`** nas fases de pós-treino LoRA do `Lumina 3` |
| **`What Drives On-Policy Self-Distillation?`** (`2612.40749`) | `23–25/12` | Formaliza a **Lei de Contraste Epistêmico** explicando quando OPSD/OPD eleva modelos compactos acima de baselines maiores | Guia teórico para o nosso ***Selective-OPD* curto (`H-L3.5`)** |
| **`Demystifying Thinking With Images`** (`2612.12272`, `#1` de `21/12`) | `07–21/12` | Ablação mostra que *crop-and-zoom* iterativo funciona sobretudo como compensação de resolução, não como raciocínio geral | Valida priorizar alta resolução dinâmica + **`ResiSight`** + **`DreamRealm`** em vez de cadeias visuais longas |
| **`Looping Can Improve LLM Self-Assessment`** (`2612.36998`) & **`Looped Weight-Space Programming`** (`2612.41432`) | `21–25/12` | Profundidade recorrente latente melhora calibração/raciocínio com menos tokens que CoT explícito | Alinha com `Dory2.0-4B` e nossa trilha de pesquisa `DEQ-Anderson` (`Nano Lumina`) |
| **`LLaVA-OneVision-2.5`** (`2612.38897`), **`SingVL`** (`2612.33738`), **`Nested-MoE`** (`2612.37744`), **`Agent-Venus`** (`2612.39625`) | `19–25/12` | Streaming visual *codec-native*, unificação de especialistas VLM, sub-modelos MoE aninhados e agentes compactos `35B-A3B` | Referências de dados multimodais/agênticos para a revisão de datasets em jan/2027 |
