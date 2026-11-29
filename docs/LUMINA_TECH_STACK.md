# Stack Tecnológico Consolidado da Família Lumina

> **Atualizado em 28/11/2026** com TODOS os vereditos empíricos reais em `Tesla T4` (`Stage 2b`, Kernels Triton Agrupados, Rodadas 1–3 `C1–C6` / `E1–E7` e Ringue 4B). Ver evidências brutas em [`../VALIDATION.md`](../VALIDATION.md).

---

## 1. Em Produção Hoje (`Lumina-1-4B v2` — Validado em GPU Real)

| Tecnologia | Raiz Matemática / Física | Código | Evidência Real (Tesla T4) |
|---|---|---|---|
| **Híbrido `GQA-DeltaNet (27L)` + `Global HALO (9L)`** | Widrow–Hoff (1960), Kálmán (1960), `HALO` (2026) | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py), [`state_kernels.py`](../src/llm2/architectures/state_kernels.py) | `4,071B` params, estado $O(1)$ nos 75% recorrentes, único 4B que roda `64K` na T4 |
| **Fases Áureas (`_GOLDEN_PHI`)** | Hurwitz (1891), Teoria KAM | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py) | Evita ressonâncias entre escalas |
| **`KV-INT8` Estático + `QSA` (`r=4, top=256`)** *(E1 ✅)* | Quantização simétrica + micro-blocos esparsos | [`fractal_delta.py`](../src/llm2/architectures/fractal_delta.py) | **`64K`: `2,27 → 12,41 tok/s` (`5,47×`), `−81,5%` energia, `4,15 GiB`, 0 perda no RULER** |
| **`CUDAGraphs Eager` Zero-Clone** | Captura estática sem overhead Python | [`decode_optimization.py`](../src/llm2/research/decode_optimization.py) | Paridade `64/64`, capture `0,6–0,8s` |
| **Perfis `Lumina-Q8/Q6/Q5/Q4` + `Marchenko–Pastur` (`C1` ✅)** | Hadamard (1893) + RMT Marchenko–Pastur (1967) | [`profiles.py`](../src/llm2/architectures/profiles.py), [`sub4bit.py`](../src/llm2/architectures/sub4bit.py), [`triton_quarot.py`](../src/llm2/architectures/triton_quarot.py) | **`Q4`: `34,13 tok/s`, `1.918 mJ/tok`, `2,73 GiB`**; **`Q8` lossless: `28,02 tok/s`, `4,26 GiB`**; `mp` venceu curtose em `Q6` e `Q5` |
| **`RMSNorm` CUDA Fundido + `dplr_chunked` GQA `matmul`** | FP32 interno + solver triangular por blocos | [`model.py`](../src/llm2/model.py), [`state_kernels.py`](../src/llm2/architectures/state_kernels.py) | Erro `0.0` (`RMSNorm`) e `1e-7` (`dplr_chunked`, `9,45 ms` em `T=1024`) |
| **Cirurgia 1:1 (`RADLADS`) + `LoRA` + `OPD` + `TiedMTPHead`** | Kullback–Leibler (1951), Destilação on/off-policy | [`distill_convert.py`](../src/llm2/research/distill_convert.py), [`lumina_3b_pipeline.py`](../src/llm2/research/lumina_3b_pipeline.py), [`lumina_1_4b_v2_stage3_opd_mtp_a100.py`](../scripts/lumina_1_4b_v2_stage3_opd_mtp_a100.py) | Stage 2b concluído (`RULER 8K = 90%`); Stage 3 A100 pronto para 02/12 |
| **`MuonAdamW` com Fix `sm_75` (`C5` ✅)** | Iteração polar (NS5 / `Polar Express` + `NorMuon`) | [`optim.py`](../src/llm2/optim.py) | `−1,64 nats` sobre `AdamW` em `30M FP32` na T4 (`7,69` vs `9,33`) |

---

## 2. Aprovadas para o `Lumina 2` (Validadas nas Rodadas 1–3 na T4)

| ID | Tecnologia | Código | Evidência Real na Tesla T4 |
|---|---|---|---|
| **E2 ✅** | **`CKDA` ($\alpha \in [-1,1], \beta \in [0,2]$)** | [`round2_experiments.py`](../src/llm2/architectures/round2_experiments.py) | Paridade `len=64` e extrapolação `2×` (`len=128`) saltaram **`52,6% → 100,0%`**, `mod-4` **`27,6% → 52,5%`**, mesmo tempo (`3,7s`) e $O(1)$ |
| **E7 ✅** | **`ReLU²` nativo + `Log-Linear Fenwick 3:1` + `2 KV heads` + `Post-SDPA Gate`** | [`round3_experiments.py`](../src/llm2/architectures/round3_experiments.py) | Venceu todos os modelos na Rodada 3 (`val_nll 7,5050` vs `7,6914` baseline denso, `−0,186 nats`) com `4×` menos KV-cache e **`40,3%` de zeros exatos na FFN** |
| **C4 ✅** | **`EngramTableCPU` (multi-head 2/3-gramas + canônico + RAM *pinned*)** | [`engram_offload.py`](../src/llm2/architectures/engram_offload.py) | **`2,0 GiB` em RAM = apenas `2,50 MiB` VRAM** na T4; custo `0,475 ms/tok` (`< 1,6%` do decode). *(No Lumina 2, usar buffer pinned pré-alocado)* |
| **MM ✅** | **`SigLIP 2` + `MetaQueryBridge` (`VL-JEPA`)** | [`vision_bridge.py`](../src/llm2/multimodal/vision_bridge.py), [`metaquery_head.py`](../src/llm2/multimodal/metaquery_head.py) | Estado $O(1)$ rigorosamente constante entre 1 imagem e GIF 8 frames (`C015`/`C017`) |

---

## 3. Horizonte Futuro (`lumina-rs` / `Nano Lumina` / `Lumina 3`)

- **Runtime Rust `lumina-rs`:** alocação estática *zero-copy* (`DeltaNet` + `KV-INT8` + `Engram` DRAM), decodificação restrita por gramática (**Pāṇini**), layout *cache-oblivious* (**Peano/Hilbert Z-order**), aproximações racionais (**Bhāskara/Padé**) e `Ozaki CRT` apenas em GEMMs compute-bound (prefill grande / CPU `AMX-INT8`).
- **Apostas de pesquisa (`Nano Lumina` / `Lumina 3`):** Atenção Tropical, `BusemannFormer`/$p$-ádico, `AKOrN`/`Kuramoto`, projetor visual `Clifford 2D`, cabeça epistêmica paraconsistente, `BitNet b1.58`/LNS e `BitPlaneLinear` adaptativo sob *Active Inference*.

---

## 4. Descartados Empiricamente (Registro Negativo — Não Repetir)

| ID / Técnica | Evidência Real de Reprovação (Tesla T4) |
|---|---|
| **`C3` — `triton_dplr` V-tiled (`sm_75`)** | Paridade `1e-7`, mas `15,37 ms` vs **`9,45 ms`** do cuBLAS `matmul` (`0,61×`). Desativado em `triton_dplr.py`. |
| **`C6` — Triton INT4 `u32` + `SwiGLU` fundido (`sm_75`)** | Estouro de registradores na T4: `298 µs` vs **`135 µs`** do kernel `uint8` agrupado (`0,45×`); `swiglu_fused` `255 µs` vs `226 µs` unfused (`0,89×`). Removido de `triton_quarot.py`. |
| **`E3` — `ChainDoRA` (`tt_rank=4`) vs `LoRA r=32`** | `7,5×` menos params, mas loss pior (`1,650` vs `1,349`), `1,67×` mais lento (`77,9s` vs `46,5s`) e mesma VRAM (`8,79` vs `8,84 GiB`). |
| **`E4` — `LLVQ24` (Golay 24D) / `E8-240` PTQ puro** | `LLVQ24` (`PPL 18.435`, `2,735 GiB`) ficou atrás de `Lumina-Q4` (`PPL 17,65`, `2,676 GiB`, `34,13 tok/s`). |
| **`E5` — `mHC-lite` (4 streams) + `CanonConv1D`** | Rodada 3: `val_nll 8,1796` (`+0,49` pior que baseline `7,6914`) e `1,49×` mais lento (`121,9s` vs `81,7s`). *(Mantido apenas o `Post-SDPA Gate` leve).* |
| **`Turbo4` KV sem correção `QJL`** | Economizou `560 MiB` em `64K`, mas derrubou `RULER 4K/8K` (`66,7% / 33,3%`). Reabrir apenas com resíduo `QJL 1-bit`. |
| **`ParetoQ` 2-bit / `MPO-FFN` pós-hoc / `ReLU²` zero-shot FP16 / `HALO` KV-sharing / `Titans` FP16** | Ondas 2–3 na T4: colapso em PTQ puro, overflow FP16 ou `34×` lentidão. (`ReLU²` só funciona em treino nativo — validado em `E7`!). |
