# Roteiro Mestre — Família Lumina (`Lumina 1` → `Lumina 2`)

> **Atualizado em 28/11/2026** após conclusão do `Stage 2b`, otimização Triton INT4/INT8, Rodadas 1–3 (`C1–C6`, `E1–E7`) e **Ringue 4B real na Tesla T4**.

**Objetivo científico central ("LLM 2"):** construir modelos substancialmente mais econômicos em VRAM, RAM, contexto longo e energia que Transformers densos equivalentes, mantendo ou superando a precisão de modelos parelhos/maiores (`Qwen3-4B`, `Qwen3.5-4B`, `OCC-4B`, `Gemma 4`).

---

## 1. Arquitetura Validada Empiricamente (`Lumina-1-4B v2` na Tesla T4)

- **Backbone híbrido (`4,071B` params):** `27` camadas `GQA-DeltaNet` (`32 Q / 8 KV`, `QK-Norm`, `out_gate_rank=256`, estado $O(1)$) + `9` camadas Globais escolhidas por **`HALO`** (`[0, 1, 6, 7, 12, 23, 24, 34, 35]`).
- **Contexto longo (`64K` em `4,15 GiB` na T4):** Atenção Global com **`KV-INT8` estático** + **`QSA` (`block_size=4, top_blocks=256`)** → **`12,41 tok/s` em `64K`** (`5,47×` mais rápido que denso, `−81,5%` energia, **0 perda no RULER 4K–16K**; todos os rivais 4B deram OOM em `8K–32K`).
- **Perfis de Empacotamento (com seletor espectral Marchenko–Pastur `mp`):**
  - **`Lumina-Q8` (lossless):** `4,26 GiB`, **`28,02 tok/s`** (`2.330 mJ/tok`), qualidade idêntica/superior ao FP16.
  - **`Lumina-Q6 / Q5`:** `3,50 / 3,11 GiB`, **`29,95–30,25 tok/s`** (melhorado por `C1` Marchenko–Pastur).
  - **`Lumina-Q4 Fast`:** `2,73 GiB`, **`34,13 tok/s`** (`1.918 mJ/tok` — abaixo de `2 J/tok` na T4!).

---

## 2. Estado das Fases

### ✅ Fase 1 — `Lumina-1-4B v2` Base Textual SFW (`Kaggle 2× T4`) — **CONCLUÍDA**
- **Stage 1 (`AttnDelta` + `HALO`) + Stage 2a (`3,28M` tok):** concluídos.
- **Stage 2b (`4,92M` tok SFW, `seq=1024`, `LoRA r=32`, `8h44m`):** concluído (`RULER 8K: 40% → 90%`, recorde `34,13 tok/s` em Q4, checkpoint `lumina_1_4b_v2_stage2b_ckpt/` salvo no Kaggle).
- **Ringue 4B real na Tesla T4 (`7` competidores):** `Lumina-1-4B Q8+QSA` já bateu o doador em `HellaSwag` (`46,25%` vs `45,0%`), empatou em `PIQA` (`77,5%`) e empatou com `Qwen3.5-4B` no `GSM8K` (`10,0%`), sendo **`1,60×–2,81×` mais rápido** e o **único a rodar `32K/64K` sem OOM**.

### ✅ Fase 2 — Fechamento do `Lumina-1-4B` (`Modal A100-80GB BF16`, 29/11/2026) — **CONCLUÍDA & CONGELADA**
- **Scripts:** [`scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py`](../scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py) + [`scripts/modal_stage3_opd_mtp.py`](../scripts/modal_stage3_opd_mtp.py).
- **Resultados Stage 3 (`OPD` `Qwen/Qwen3-14B` `BF16` + `TiedMTPHead`):** **`RULER 4K/8K/16K = 100% / 100% / 100%`** (`18/18` perfeito!), **`PIQA = 78,75%`** (bateu o doador `77,50%`!), **`ARC-C = 47,50%`**, **`GSM8K = 10,0%`** (`2×` Stage 2b FP16, empatado com `Qwen3.5-4B`). Checkpoint final salvo no volume privado Modal `/vol/lumina_1_4b_v2_stage3_final_ckpt/` → **`Lumina-1-4B` congelado como v1.0 final; próximo passo: `Lumina 2`!**

### 🚀 Fase 3 — `Lumina 2` (`8B–14B` Multimodal, `128K–512K`, `Colab L4 / A100`) — **STACK TRAVADO POR EVIDÊNCIA**
Todas as tecnologias abaixo foram **aprovadas empiricamente** nas Rodadas 1–3 na T4 e entram no `Lumina 2`:
1. **`CKDA` (`E2` — $\alpha \in [-1,1], \beta \in [0,2]$):** paridade `len=64` e extrapolação `2×` saltaram de `52,6% → 100,0%` no mesmo estado $O(1)$ e latência zero extra.
2. **`QSA` (`E1` — micro-blocos `r=4, top=256`) + `KV-INT8`:** `5,47×` speedup em `64K`, zero perda de precisão.
3. **Seletor `Marchenko–Pastur` (`C1`) + Perfis `Lumina-Q8/Q6/Q4`:** quantização mista espectral ótima.
4. **Bloco `E7` (`ReLU²` nativo + `Log-Linear Fenwick 3:1` + `2 KV heads` + `Post-SDPA Gate`):** venceu o baseline denso na Rodada 3 (`−0,186 nats`) com `4×` menos KV-cache e `40,3%` de zeros exatos na FFN *(a revalidar na escala `BF16` da A100)*.
5. **`MuonAdamW` (`C5` fix `sm_75`):** `−1,64 nats` sobre `AdamW` em FP32.
6. **`EngramTableCPU` (`C4`):** tabela factual de **`2,0 GiB` em RAM *pinned*** consumindo só `2,5 MiB` de VRAM (`0,475 ms/tok`, otimizar com buffer pinned pré-alocado).
7. **Multimodal (`SigLIP 2` + `MetaQueryBridge`):** já validado com estado $O(1)$ constante (`C015`/`C017`) para `Lumina-2-4B/8B` e depois **`Nano Lumina`** + runtime Rust **`lumina-rs`**.

---

## 3. Escada de Tamanhos (`Colab L4 / A100` + `Kaggle T4`)

| Versão | Escopo | Tamanho | Doador / Professor | GPU Principal | Status |
|---|---|---|---|---|---|
| **`Lumina-1-4B`** | Texto puro SFW (`64K`) | `4,07B` (`2,73 GiB` Q4 / `4,26 GiB` Q8) | `Qwen3-4B-Instruct-2507` / `OPD: Qwen3-14B` | Kaggle T4 (S1–S2b) → Colab A100 (S3) | Stage 2b & Ringue **DONE**; S3 em 02/12 |
| **`Lumina-2-8B`** | Multimodal (`128K–512K`) | `8B–9B` (`~4,8 GiB` Q4) | Melhor doador aberto 2026 (`Qwen3.8` / `Gemma 4`) | Colab A100 (`BF16`) | Stack **definido** |
| **`Lumina-2-12B/14B`** *(teto)* | Multimodal Flagship *(opcional)* | `12B–14B` | Doador `12B/14B` com cirurgia + LoRA | Colab A100 80 GB | Opcional após `8B` |
| **`Nano Lumina` + `lumina-rs`** | Imagem/GIF (`MetaQueryBridge`) + inferência Rust | Compacto / Edge | Cérebro `Lumina 2` | Colab L4 + CPU/GPU local | Pós-`Lumina 2` |
