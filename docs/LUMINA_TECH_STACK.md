# Stack Tecnológico Consolidado da Família Lumina

> **Atualizado em 13/12/2026** com o fechamento oficial do **`Lumina-2-9B v2.0`** (Onda 3b `OPD + Darwin-RSI`, publicação HF BF16 + GGUF/`imatrix`, Ringue Físico NVML `2× Tesla T4`, bateria completa de **4 Waves / 26 benchmarks**) e o plano concreto de P&D do **`Lumina 3` (`6B–12B`)**. Ver evidências brutas e limitações completas em [`../VALIDATION.md`](../VALIDATION.md).

---

## 1. Produção Atual — `Lumina-2-9B v2.0` (Encerrado & Publicado em 13/12/2026)

- **Artefatos HF:** `Lennister/Lumina-2-9B-v2.0` (`19,33 GB` BF16, **`775` chaves no índice** = `760` base + `15` em `mtp_head.safetensors`) e `Lennister/Lumina-2-9B-v2.0-GGUF` (`F16` `18,41 GB`, `Q8_0` `9,79 GB`, `Q6_K` `7,56 GB`, `Q5_K_M` `6,67 GB`, `Q4_K_M` `5,83 GB`, `IQ3_M` `4,58 GB`, `mmproj-F16` `0,92 GB`, `.imatrix`).

| Tecnologia | Papel no `Lumina-2-9B v2.0` | Código / Artefato | Evidência Empírica Real (`L4` / `L40S` / `2× T4`) |
|---|---|---|---|
| **Híbrido `24L Gated DeltaNet + 8L Global + ViT 27L`** | Backbone `9,653B` multimodal sobre `ornith-ai/Ornith-1.5-9B` (MIT) | [`src/llm2/architectures/`](../src/llm2/architectures/) | `Q4_K_M`: **`42,19 tok/s` (`d=0`)**, **`38,70 tok/s` (`16K`)**, **`1968 mJ/tok`**, **`EDP 0,0466`**, VRAM sobe só **`+640 MiB` (`+0,625 GiB`)** de `0→16K`; **`1,47×–1,56×`** mais rápido e **`2,20×–2,45×`** melhor EDP que `Gemma-4-12B-it` em `16K` |
| **Onda 2 (`MuonAdamW` + `LoRA r=32` + `Engram v2`)** | Adaptação PT-BR + Visão + Uncensored sem abliteration *(base `v1.0`)* | [`optim.py`](../src/llm2/optim.py), [`engram_offload.py`](../src/llm2/architectures/engram_offload.py) | `val_ppl 9,058 → 7,013` (`−22,6%`), `ChartQA 62,5% → 87,5%`, `PT-BR 68,75% → 81,25%`, **`0/100` recusas (`0,0%`)** *(verificado na Onda 4 sobre `v1.0`; não re-auditado pós-Onda 3b)* |
| **Onda 3b (`OPD` enxuto + `Darwin-RSI` conciso)** | Refino de raciocínio verificado sem *overthinking* (`Colab L4`) | `Lennister/Lumina-2-9B-v2.0` | `280` passos (`230.302` tok, `loss 0,9644 → 0,0522`), **`58/60` (`96,7%`)** verificadas concisas → **`GSM8K 94,20%`**, **`MathVista-mini 76,33%`** (> `GPT-5-Nano` `71,5%` e `Gemini-2.5-Flash-Lite` `72,8%`), **`OCRBench 81,00%`** (> `GPT-5-Nano` `75,3%`) |
| **Sidecars Cirúrgicos (`MLAfication` + `TEAL 40%` + `MTP 15/15`)** | `MTP` incluído no índice `v2.0`; `MLAfication`/`TEAL`/`Engram` como sidecars PyTorch opcionais da `v1.0` *(não ativos em GGUF)* | `mtp_head.safetensors` (`v2.0`); `mla_compressors_c512`, `teal_thresholds_s40` (`v1.0`) | `MLAfication c_KV=512`: `RULER 4K–64K = 100%`, `DocVQA +8,33 pp`; `TEAL 40%`: `40,66%` zeros exatos (`ΔPPL +0,011`); `MTP` exportado (`15/15`), **speedup GGUF ainda não medido** (`--spec-type` ausente no `llama-completion`) |
| **Exportação GGUF `F16` + `imatrix` (`Q8_0 → IQ3_M`)** | Inferência universal de baixa VRAM/energia em GPUs consumidoras | `Lennister/Lumina-2-9B-v2.0-GGUF` | `F16` deu **`5,38×`** de prefill vs `BF16` na `T4` (`1438` vs `268 tok/s`); `IQ3_M` cabe em **`5,65 GiB`** (`34,95 tok/s`); `Q4_K_M` melhora v1.0 (`42,19` vs `41,19 tok/s`, `EDP 0,0466` vs `0,0483`) |

---

## 2. Baseline Congelado — `Lumina-1-4B v2` (Validado em `Tesla T4` / `A100`, 29/11/2026)

| Tecnologia | Raiz Matemática / Física | Código | Evidência Real (`Tesla T4` / `A100`) |
|---|---|---|---|
| **Híbrido `GQA-DeltaNet (27L)` + `Global HALO (9L)`** | Widrow–Hoff (1960), Kálmán (1960), `HALO` (2026) | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py), [`state_kernels.py`](../src/llm2/architectures/state_kernels.py) | `4,071B` params, estado $O(1)$ nos 75% recorrentes, único 4B que rodou `64K` na T4 (`RULER 4K/8K/16K = 100%` pós-Stage 3) |
| **Fases Áureas (`_GOLDEN_PHI`)** | Hurwitz (1891), Teoria KAM | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py) | Evita ressonâncias entre escalas |
| **`KV-INT8` Estático + `QSA` (`r=4, top=256`)** *(E1 ✅)* | Quantização simétrica + micro-blocos esparsos | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py) | **`64K`: `2,27 → 12,41 tok/s` (`5,47×`), `−81,5%` energia, `4,15 GiB`, 0 perda no RULER** |
| **`CUDAGraphs Eager` Zero-Clone** | Captura estática sem overhead Python | [`decode_optimization.py`](../src/llm2/research/decode_optimization.py) | Paridade `64/64`, capture `0,6–0,8s` |
| **Perfis `Lumina-Q8/Q6/Q5/Q4` + `Marchenko–Pastur` (`C1` ✅)** | Hadamard (1893) + RMT Marchenko–Pastur (1967) | [`profiles.py`](../src/llm2/architectures/profiles.py), [`sub4bit.py`](../src/llm2/architectures/sub4bit.py), [`triton_quarot.py`](../src/llm2/architectures/triton_quarot.py) | **`Q4`: `34,13 tok/s`, `1.918 mJ/tok`, `2,73 GiB`**; **`Q8` lossless: `28,02 tok/s`, `4,26 GiB`**; `mp` venceu curtose em `Q6` e `Q5` |
| **`RMSNorm` CUDA Fundido + `dplr_chunked` GQA `matmul`** | FP32 interno + solver triangular por blocos | [`model.py`](../src/llm2/model.py), [`state_kernels.py`](../src/llm2/architectures/state_kernels.py) | Erro `0.0` (`RMSNorm`) e `1e-7` (`dplr_chunked`, `9,45 ms` em `T=1024`) |
| **Cirurgia 1:1 (`RADLADS`) + `LoRA` + `OPD` + `TiedMTPHead`** | Kullback–Leibler (1951), Destilação on/off-policy | [`distill_convert.py`](../src/llm2/research/distill_convert.py), [`lumina_3b_pipeline.py`](../src/llm2/research/lumina_3b_pipeline.py) | Stage 3 concluído na A100 (`RULER 16K 50%→100%`, `PIQA 78,75%`, `GSM8K 10%`) |
| **`MuonAdamW` com Fix `sm_75` (`C5` ✅)** | Iteração polar (NS5 / `Polar Express` + `NorMuon`) | [`optim.py`](../src/llm2/optim.py) | `−1,64 nats` sobre `AdamW` em `30M FP32` na T4 (`7,69` vs `9,33`) |

---

## 3. Caixa de Ferramentas Validada em Sondas (Pronta para o `Lumina 3`)

| ID | Tecnologia | Código | Evidência Real |
|---|---|---|---|
| **E2 ✅** | **`CKDA` ($\alpha \in [-1,1], \beta \in [0,2]$)** | [`round2_experiments.py`](../src/llm2/architectures/round2_experiments.py) | Paridade `len=64` e extrapolação `2×` (`len=128`) saltaram **`52,6% → 100,0%`**, `mod-4` **`27,6% → 52,5%`**, mesmo tempo (`3,7s`) e $O(1)$ *(usar parametrização contínua estável, nunca STE simples)* |
| **E7 ✅** | **`ReLU²` nativo + `Log-Linear Fenwick 3:1` + `2 KV heads` + `Post-SDPA Gate`** | [`round3_experiments.py`](../src/llm2/architectures/round3_experiments.py) | Venceu todos os modelos na Rodada 3 (`val_nll 7,5050` vs `7,6914` baseline denso, `−0,186 nats`) com `4×` menos KV-cache e **`40,3%` de zeros exatos na FFN** |
| **C4 ✅** | **`EngramTableCPU` (RAM *pinned* pré-alocado, 2/3-gramas)** | [`engram_offload.py`](../src/llm2/architectures/engram_offload.py) | **`2,0 GiB` em RAM = apenas `2,50 MiB` VRAM** na T4; custo `0,443 ms/tok` (`< 1,5%` do decode; gargalo é dispatch Python → desprezível em Rust) |
| **MM ✅** | **`SigLIP 2` + `MetaQueryBridge` + `LeJEPA SIGReg`** | [`vision_bridge.py`](../src/llm2/multimodal/vision_bridge.py), [`metaquery_head.py`](../src/llm2/multimodal/metaquery_head.py) | Estado $O(1)$ constante entre 1 imagem e GIF 8 frames (`C015`/`C017`); `SIGReg = 0,0192` finito em `CUDA BF16` |

---

## 4. Plano de Pesquisa & Desenvolvimento — `Lumina 3` (`6B–12B`, Eficiência Extrema + Multimodal)

### A. O que tiramos de bom do `Lumina 2` (Manter como Lei)
1. **Eficiência arquitetural real vence força bruta:** o híbrido `3:1` (`DeltaNet + Global`) manteve `+640 MiB` (`+0,625 GiB`) de crescimento entre `0→16K` e `2,20×–2,45×` melhor EDP que um `12B` denso/sliding (`Gemma-4-12B-it`).
2. **Qualidade de dados > volume cego:** `280` passos de OPD enxuto + `58/60` soluções verificadas concisas (`Darwin-RSI`) entregaram o maior salto real do projeto (`GSM8K → 94,2%`, `MathVista-mini → 76,33%`, `OCRBench → 81,0%`) em poucas horas de `L4`, enquanto `200` passos de OPD com professor verboso (`Qwen3.8-27B`) na Onda 3 haviam degradado `GSM8K` (`72% → 52%`).
3. **Empacotamento físico conta tanto quanto treino:** exportar `F16` + `imatrix` (`Q8_0/Q5_K_M/Q4_K_M/IQ3_M`) garantiu `5,38×` de prefill em `sm_75` e `< 2 J/tok` em `9B` (`42,19 tok/s`, `1968 mJ/tok`).
4. **Avaliação honesta de 4 Waves revelou exatamente onde investir** — sem o relatório completo dos 26 benchmarks, os gaps abaixo ficariam invisíveis.

### B. Gaps Expostos pelas 4 Waves & Contramedidas Obrigatórias no `Lumina 3`

| Gap Medido no `Lumina-2-9B v2.0` | Causa Raiz Diagnosticada | Contramedida no `Lumina 3` |
|---|---|---|
| **Código & Ciência PhD / Raciocínio Longo:** `LiveCodeBench-v6` (`32,0%` vs `65,6%`), `GPQA-Diamond` (`51,5%` vs `81,7%`), `SuperGPQA` (`39,5%` vs `58,2%`), `MathVision` (`31,25%` vs `78,9%`), `LongBench-v2` (`22,5%` vs `55,2%`) | Doador `Ornith-1.5-9B` tem orçamento curto de `<think>` e faltou RLVR dedicado em código/ciência/long-ctx | **1)** Partir de doador de próxima geração com base RLVR forte; **2)** **RLVR multi-verificador** (sandbox de testes unitários de código + matemática simbólica + QA longo); **3)** **Orçamento adaptativo de `<think>`** (*adaptive thinking budget*) por dificuldade |
| **Instruções Estritas & JSON:** `IFEval` (`73,9%` vs `91,5%`), `IFBench` (`38,0%` vs `64,5%`), `typed-decisions` (`24,7%`, exact `0,5%`), `ExtractBench-short` (`0/2661`) | Sem pós-treino com verificador programático de restrições/schema e sem decodificação restrita por gramática | **1)** Treino RLVR direto contra verificadores `IFEval/IFBench` e JSON Schema; **2)** **Decodificação restrita por gramática (`GBNF` / Pāṇini)** obrigatória no runtime para extração estruturada |
| **Alucinação Visual & Diagramas:** `HallusionBench` (`43,0%` vs `69,3%`), `AI2D` (`69,7%` vs `90,2%`), `MMMU` (`50,0%` vs `78,4%`) | ViT congelado, SFT multimodal curto e ausência de pares negativos/contrastivos anti-alucinação | **1)** Dados multimodais contrastivos (perguntas onde o objeto/fato **não** está na imagem); **2)** Alta resolução dinâmica para diagramas científicos e PDFs densos |
| **Gaps de Runtime & Harness:** `MTP A/B` pulado (`--spec-type`), `RealWorldQA/MMStar` OOM de RAM, `olmOCR-bench` `0/0`, `RULER 4K = 25%` | Versão não pinada de `llama.cpp`, datasets carregados inteiros em RAM, falha de schema em `datasets` (`olmOCR`) e anomalia não diagnosticada em `RULER 4K` | **1)** Trava de CI pré-release: validar `MTP` real no `llama.cpp` antes de publicar GGUF; **2)** *Streaming* com `gc.collect()` em evals visuais; **3)** Fixar loader `olmOCR` e auditar logs por tentativa de `RULER 4K` |

### C. O que Pesquisar & "Esperar para Ver" (Radar de Doadores `6B–12B`)

Antes de iniciar o treino principal do **`Lumina 3`**, manter disciplina de **espera estratégica + validação de Onda 0**:
- **Candidato prioritário a observar — eventual `Qwen 4` / `Qwen 4 VL` / `Qwen 4 9B`:** acompanhar se a geração 4 traz: (i) atenção híbrida linear/GDN evoluída ou MLA nativo com baixíssimo KV (`≤ 2–4 KV heads`), (ii) ViT nativo unificado de alta resolução / vídeo com baixo *token count*, (iii) cabeça **MTP nativa** suportada de fábrica no `llama.cpp`, e (iv) base RLVR forte em código (`LiveCodeBench`), ciência (`GPQA`), instruções (`IFBench`) e JSON estruturado.
- **Outros doadores `6B–12B` a monitorar em paralelo:** sucessores abertos das linhas **`Gemma 4/5`**, **`Nemotron` (híbrido Mamba/ReLU²)**, **`MiMo`** e arquiteturas **MoE fino (`~10–12B` total / `2–3B` ativo)** com licença permissiva (`Apache-2.0` / `MIT`).
- **Gate Objetivo da Onda 0 (critério Go/No-Go para o doador do `Lumina 3`):** nenhum doador entra sem vencer `Lumina-2-9B v2.0` + `Qwen3.5-9B` no **mesmo Ringue simétrico**:
  1. Qualidade base competitiva (`MMLU-Pro ≥ 85%`, `GPQA-Diamond ≥ 80%`, `LiveCodeBench ≥ 65%`, `MathVista-mini ≥ 85%`, `OCRBench ≥ 88%`, `HallusionBench ≥ 70%`);
  2. Crescimento de KV/estado em `16K–256K` compatível com GPU de `8–16 GiB` (híbrido linear ou MLA);
  3. Compatibilidade verificada de ponta a ponta com **GGUF + `mmproj` + MTP + GBNF** no `llama.cpp`.

### D. Frentes de P&D Independentes do Doador (Adiantáveis Agora)
- **Pipeline `RLVR` compacto (evolução do `Darwin-RSI`):** construir e testar o loop unificado de 4 verificadores objetivos (código em sandbox, `IFEval/IFBench`, JSON schema, math/visão contrastiva) + controle de orçamento de `<think>`.
- **Runtime `lumina-rs` & Inferência Extrema:** alocação estática *zero-copy* (`DeltaNet/CKDA + KV-INT8/Turbo4+QJL + Engram DRAM`), decodificação restrita por gramática (**GBNF / Pāṇini**), validação real de **MTP** em `llama.cpp`, layout *cache-oblivious* (**Peano/Hilbert Z-order**), aproximações racionais (**Bhāskara/Padé**) e `Ozaki CRT` em GEMMs compute-bound.
- **Micro-experimentos arquiteturais (`30M–500M` em `BF16`):** validar `CKDA` contínuo estável (sem STE ingênuo), escalar o bloco `E7` (`ReLU² + Fenwick + 2 KV + Post-SDPA Gate`) em `BF16`, e testar apostas de longo prazo (`Nano Lumina`: Atenção Tropical, `BusemannFormer`/$p$-ádico, `AKOrN`/Kuramoto, projetor `Clifford 2D`, `BitNet b1.58`/`BitPlaneLinear`).

---

## 5. Descartados Empiricamente (Registro Negativo — Não Repetir)

| ID / Técnica | Evidência Real de Reprovação (`Tesla T4` / `A100` / `H100`) |
|---|---|
| **`Exp A` — `Scalar-CKDA` via STE simples** | Onda 1 (`A100`): em `150` passos na Paridade-64 colapsou sinais (`neg_sign_frac=1,0`, `acc=52,25%`). Não aplicar em blocos GDN sem parametrização contínua estável. |
| **`OPD` com professor verboso sem controle de `<think>` (`Qwen3.8-27B-FP8`)** | Onda 3 (`H100`): herdou *overthinking* longo e derrubou `GSM8K` (`72% → 52%`), `DocVQA` (`82,5% → 75%`) e `val_ppl` (`7,01 → 7,12`). Substituído com sucesso pelo `OPD + Darwin-RSI` conciso da Onda 3b (`GSM8K → 94,2%`). |
| **Exportação GGUF `BF16` em GPUs `sm_75` (`Tesla T4`)** | Ringue NVML: `BF16` emulado na Turing entregou só `267,6 tok/s` em `pp512` vs **`1438,4 tok/s` (`5,38×`)** em `F16` nativo. Sempre exportar `F16` como base GGUF para GPUs pré-Ampere. |
| **Extração JSON rígida sem GBNF / grammar-constrained decoding** | Wave D (`ExtractBench-short`): `0/2661` campos em exact-match rígido de chaves JSON (`typed-decisions` `exact_record=0,5%`). Usar GBNF + pós-treino de schema no Lumina 3. |
| **`C3` — `triton_dplr` V-tiled (`sm_75`)** | Paridade `1e-7`, mas `15,37 ms` vs **`9,45 ms`** do cuBLAS `matmul` (`0,61×`). Desativado em `triton_dplr.py`. |
| **`C6` — Triton INT4 `u32` + `SwiGLU` fundido (`sm_75`)** | Estouro de registradores na T4: `298 µs` vs **`135 µs`** do kernel `uint8` agrupado (`0,45×`); `swiglu_fused` `255 µs` vs `226 µs` unfused (`0,89×`). Removido de `triton_quarot.py`. |
| **`E3` — `ChainDoRA` (`tt_rank=4`) vs `LoRA r=32`** | `7,5×` menos params, mas loss pior (`1,650` vs `1,349`), `1,67×` mais lento (`77,9s` vs `46,5s`) e mesma VRAM (`8,79` vs `8,84 GiB`). |
| **`E4` — `LLVQ24` (Golay 24D) / `E8-240` PTQ puro** | `LLVQ24` (`PPL 18.435`, `2,735 GiB`) ficou atrás de `Lumina-Q4` (`PPL 17,65`, `2,676 GiB`, `34,13 tok/s`). |
| **`E5` — `mHC-lite` (4 streams) + `CanonConv1D`** | Rodada 3: `val_nll 8,1796` (`+0,49` pior que baseline `7,6914`) e `1,49×` mais lento (`121,9s` vs `81,7s`). *(Mantido apenas o `Post-SDPA Gate` leve).* |
| **`Turbo4` KV sem correção `QJL`** | Economizou `560 MiB` em `64K`, mas derrubou `RULER 4K/8K` (`66,7% / 33,3%`). Reabrir apenas com kernel fundido `QJL 1-bit`. |
| **`ParetoQ` 2-bit / `MPO-FFN` pós-hoc / `ReLU²` zero-shot FP16 / `HALO` KV-sharing / `Titans` FP16** | Ondas 2–3 na T4: colapso em PTQ puro, overflow FP16 ou `34×` lentidão. (`ReLU²` só funciona em treino nativo — validado em `E7`!). |
