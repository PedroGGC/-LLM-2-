# Principia Lumina — Relatório Unificado da Campanha de Falsificação (`21–22/12/2026`)

> **Status:** Campanha empírica **concluída** (`Lab 1`, `Lab 1B`, `Ondas 1–7` e `Onda 7B — 65M / ~100M tokens FineWeb-Edu`, todas em **`Kaggle 2× Tesla T4`** com NVML real).
> **Princípio:** Todos os conceitos investigados (da física, matemática, neurobiologia, fronteira dez/2026 e mecanismos históricos) estão agrupados **em um único catálogo unificado por veredito empírico real**, sem divisão artificial entre pilares e teorias.
> **Artefatos de origem (locais em `scratch/`):** `principia_lumina_lab1_report.json`, `principia_lumina_lab1b_report.json`, `principia_lab2a_report.json`, `principia_lab2b_report.json`, `principia_lab3a_report.json`, `principia_lab3b_report.json`, `principia_lab4a_report.json`, `principia_lab4b_report.json`, `principia_lab5_report.json` e `principia_lab5b_scaling_report.json`.

---

## 1. Grupo A — Validados em Escala Real (`9B` / Produção Hoje, `2× T4` + NVML)

Prontos para uso imediato no **`Lumina-2-9B v2.0`**, no futuro **`Lumina 3`** ou em qualquer modelo compatível (`Qwen3.5-9B`, `Qwen4-35B-A3B`) sem pré-treino:

| Técnica | Onde Rodou | Evidência Empírica Real (`2× T4` + NVML) | Impacto Prático |
|---|---|---|---|
| **`MTP --spec-draft-n-max 2`** (`H-Aut 3`) | Lab 1B (`Lumina-2-9B v2.0`, `llama.cpp 50283ac`) | `Q8_0`: **`40,75` vs `27,96 tok/s` (`+45,7%`)**, `71,79%` acc, **`2533` vs `4345 mJ/tok` (`−41,7%`)**, **`2,50×` EDP**. `Q4_K_M`: **`45,57` vs `40,01 tok/s` (`+13,9%`)**, `−17,5%` energia, **`1,38×` EDP** *(reverte regressão de `K=6`)* | Flag imediata no `llama-server` (trade-off: `+0,37–0,47 GiB` VRAM e prefill `pp` menor) |
| **`T4` `Symbolic Offload` (`KPR-Asym@3`)** | Onda 4 (`Lumina-2-9B v2.0 Q8_0`, 30 tarefas STEM duras) | `<think>` puro: `13,33%` (`4/30`, `32.969 J/res`) → **`Symbolic Offload`: `100,0%` (`30/30`), `914,6 J/res` (`+86,67 pp`, `36,05×` menos Joules/resolvido!)** | Substitui `<think>` longo em álgebra, combinatória, recorrências e código verificável |
| **`T23` `Kolmogorov-Loop`** *(auto-invariante `verify_small()`, 0 gabarito)* | Onda 4 (`Lumina-2-9B v2.0 Q8_0`, 30 tarefas STEM duras) | **`46,67%` (`14/30`)**, **`6.832 J/res`** (**`+33,34 pp` e `4,83×` menos Joules/resolvido** vs `<think>` puro, sem ver gabarito) | Auto-verificação em tarefas sem oráculo externo |
| **`T26 + T52` `Neuro-CDCL` + `Jevons-TCAM`** | Onda 4 (`Lumina-2-9B v2.0 Q8_0`, 30 tarefas SI + AST + JSON) | `93,33%` → **`100,0%` (`−100%` falhas)** com **`2,89 ms` totais de CPU (`0,008%` overhead)** | Elimina erros estruturais em JSON rígido (`ExtractBench`), Python tipado e física SI |
| **`T32` `Merkle-KV`** | Onda 4 (`Lumina-2-9B v2.0 Q8_0`, 20 turnos c/ prefixo) | `prompt_ms`: `29.438 → 12.737 ms` (**`−56,7%`**) · Energia NVML: `3.691 → 1.698 J` (**`−54,0%`**) · `92,5%` hit · **`100%` QA** | Corte de `~2×` em energia e latência de prefill em chat/agentes/RAG |
| **`T44` `Amnesic Waves`** | Onda 4 (`Lumina-2-9B v2.0 Q8_0`, 20 tarefas *Frame Lock*) | Histórico contaminado: **`0,0%`** → Onda Amnésica: **`40,0%` (`+40,0 pp` recuperação)** | Quebra espirais de erro em sessões longas de debug/agente |
| **`T14` `SDM-RAM`** *(Kanerva gravável em RAM pinned)* | Onda 6 & Onda 7 (`10.000` fatos dinâmicos) | **`100,0%` Recall Top-1** (`cos = 0,9642`), **`16,25 MiB` RAM host**, **`0,0 MiB` VRAM extra**, **`0,0235 ms/tok` PCIe** | Extensão episódica gravável de custo quase zero para o `EngramTableCPU` |
| **`Kauffman RAF` (`KPR-Asym` Pilot)** | Lab 1B (`Lumina-2-9B v2.0 Q8_0`, 25 tarefas Python) | `Pass@1 92,0%` → **`KPR-Asym@4 100,0%`** (`1,12` tentativas médias, `688,3 J/tarefa`) | Base validada para eventual ciclo full de pós-treino LoRA (`2–4h`) em tarefas mais difíceis |

---

## 2. Grupo B — Validados em Princípio (Dependem de Kernel Nativo ou Re-teste `SwiGLU` Puro)

| Técnica | Onde Rodou | Evidência Empírica Real | O Que Falta para Produção |
|---|---|---|---|
| **`T43 + T46` `MappedAttention / Loci-Palace`** | Ondas 3 & 7 (`T = 4K..64K` CUDA) | Em `64K`: **`1,40×–1,47×` speedup CUDA** vs `QSA`, índice **`64×` menor** (`1,0` vs `64 MiB`), **`1,0000` needle cosine** | Integrar no runtime de atenção esparsa (`Lumina 3` / `Qwen4-35B`) |
| **`T19` `MDL-Macro (LZ78)`** | Onda 4 (tokens reais do `Lumina-2-9B`) | Compressão real: **Código `3,842×`** (`27.008 → 7.030` passos), **JSON `2,883×`**, **Math `2,858×`** | Suporte a emissão de macro-tokens no loop de decode |
| **`T27` `ANS-Weights` (`DFloat11`)** | Ondas 1 & 7 (`Qwen2.5-0.5B` + `Principia-Core`) | **`10,60–10,78 bpw` BF16 bit-exato (`−32,6%` a `−33,7%`)**; **ternário `1,561 bpw` (`−21,9%` vs 2-bit)** | Kernel CUDA/C++ de decodificação em SRAM (PyTorch LUT ficou lento) |
| **`T3` `Matryoshka 2/4-bit QAT` + `H-Aut 1` (`EA-BP`)** | Ondas 5 & 7 (`WikiText-103` byte & BPE) | Ressuscitou `BP-SSD` de `α=0,233` (PTQ) para **`α_stoch = 0,9372`** (`BP-SSD 1,764×` banda vs 4b); **`EA-BP` `59,1%` em 2b com `99,77%` paridade** (`3,523 bpw` c/ escalas) | Kernel packed 2-bit/1-bit nativo + QAT em escala `≥1B` |
| **`T45` `Antikythera-Warp` (`SO(2)` 1 escalar/cabeça)** + **`T5` `Action-Angle CKDA`** | Lab 1, Ondas 3 & 7 (`WikiText-103` byte & BPE) | `Antikythera` venceu `theta_proj` denso em `−0,0484 BPB` e memória com `0` params de projeção; `Principia-Core Hybrid 3:1` foi **#1 em `33M` BPE (`253,01` vs `409,50 PPL`)** | Kernel Triton/chunked para tirar loop Python (`824 tok/s`) e teste `100M+` tokens |
| **`T20` `DEQ-Anderson (m=2)`** & **`T48b` `Ying-Buzu`** | Ondas 5, 7 & 7B (`65M`, `100M` tokens `FineWeb-Edu`) | Na Onda 7B (`100M` tokens): **`12,0×` menos backbone (`3,41M` vs `40,91M`)**, **`−35,8%` `mJ/tok`**, **`1,64×` eval mais rápido**, **`−28,1%` VRAM**, mas **`+35,2%` `FW_PPL` (`98,52` vs `72,86`)** | Re-testar com **`SwiGLU` puro** (na Onda 7B estava acoplado ao `Haar-FFN`, que sozinho piorou `+9,9%` PPL) |
| **`T7` `Morpho-Cheby K=2`** + **`T50` `Babbage-Diff`** | Lab 1, Ondas 2, 7 & 7B (`65M`, `95M` tokens) | `Babbage-Diff`: erro `6e-8`, zero mults. Em byte (`3,80×` menor, `−0,18 BPB`); na Onda 7B (`94,77M` tokens, acoplado a `Haar`): `90,54` vs `72,86 FW_PPL` (`+24,3%`) com `2,36×` menos backbone | Re-testar com **`SwiGLU` puro** (sem `Haar-FFN`) e kernel fundido para zerar overhead de VRAM/tempo |
| **`T7` `MonarchLinear`**, **`T31` `RevNet-L8`**, **`T18` `RG-Stride2`**, **`DASCA + RMSNorm`** | Lab 1, Ondas 2, 5 & 7 (`33M` BPE / `14M` byte) | `Monarch`: `2,785×` CUDA `B=1 d=1024`; `RevNet-L8`: `4×` menor backbone (`263,2` vs `409,5 PPL` em `2,3M` tok); `RG-Stride2`: `1,42×` mais rápido; `DASCA`: `−0,12 BPB` byte | Ainda sem validação de saturação em `100M+` tokens `FineWeb-Edu` |
| **`T21` `LSH-VocabHead`**, **`T33` `HDC-VSA`**, **`T10` `Trop-Branch`**, **`T28` `LUT-MAC`** | Ondas 1, 5 & 6 | `LSH`: `3,69×` CUDA em `B1` (`81,6%` top-1); `HDC`: `16×` menor, `0%` colisões; `Trop`: `−0,03 BPB` byte; `LUT-MAC`: erro `3,2e-5` | Exigem kernel nativo C++/Rust (`AVX2`/`POPCNT`) ou Triton — lentos em PyTorch |

---

## 3. Grupo C — Falsificados / Descartados em GPU Real (`2× Tesla T4`)

Mantidos registrados para **nunca desperdiçar tempo de engenharia novamente**:

| Técnica / Hipótese | Onde Foi Falsificada | Motivo Empírico Exato do Descarte |
|---|---|---|
| **`T34b` `Haar-FFN` (Wavelet Causal 2-tap)** | **Onda 7B (`65M`, `100M` tokens `FineWeb-Edu`)** | Falso positivo de regime sub-treinado! Parecia `−0,48 BPB` em byte e `−17,4%` PPL em `2,3M` tok BPE, mas em **`100M` tokens reais** (mesmos `66,64M` params) **perdeu por `+9,9%` em `FW_PPL` (`80,09` vs `72,86`) e `+11,7%` em `WT_PPL` (`242,48` vs `217,15`)**, sendo mais lento e gastando mais energia |
| **`H-Aut 2` `<think>` Quenching + `T51` `Watt-Maxwell`** | **Onda 4 (`Lumina-2-9B`, `MATH-500 L3–5`, `n=40`)** | Só funcionou no piloto fácil `GSM8K` (`100%` baseline); em `MATH-500` com `/completion` simétrico derrubou **`−35,0 pp`** (`67,5% → 32,5%`) e **piorou** `J/resolvido` (`3.723 → 4.771–5.246 J`) |
| **`BP-SSD` / `EA-BP` em PTQ Zero-Shot** + **`T29` `Channel-Waterfill`** + **`T40` `Sub-1-Bit` PTQ** | Lab 1 Track C & Onda 1 (`Qwen2.5-0.5B`) | `α_stoch = 0,233` (`0,52×` speedup); `Channel-Waterfill` falhou `<18 PPL` (`28,05` em `5,0 bpw`); `Sub-1-Bit` PTQ colapsou (`PPL 926.022`). Bit-planes exigem **QAT (`T3`)** |
| **`T2` `PC-Sparse` (`k25 / k15`)** | Onda 2 (`WikiText-103`) | Colapso severo de qualidade (`3,57` e `4,40 BPB` vs `2,59` denso) |
| **`T6` `SlowAstrocyticMLP` & `Spine+Astrocítico+LB`** | Lab 1 & Onda 2 (`WikiText-103`) | Mesmo curando o roteador (`entropia 0,9518`, `block64_union=0,25`), perdeu **`+0,36 BPB`** (`2,9465` vs `2,5865`) |
| **`T1` `Morpho-ODE L=16`**, **`T41` `mHC+Morpho`**, **`T30` `I/P-Frame G=4`** | Onda 2 (`WikiText-103`) | `ODE L=16` (`2,4739`) pior que `L=8` (`2,4051`); `mHC` não melhorou (`2,4092`) com mais VRAM; `I/P-Frame` (`2,6872`) pior que denso |
| **`T12` `Welch-DAM`**, **`T13` `ECC-State`**, **`T48` `Diff-CKDA`**, **`T15` `Koopman`**, **`T16` `Poincaré`**, **`T9` `FMM-Mixer`** | Onda 3 (`Overload Recall`, Chomsky, Árvore `d=12`, `64K`) | Nenhum quebrou a parede `rank(S)≤D` iso-bytes (`5%–17%`); `Koopman` ficou no acaso (`~50%` paridade, `~1%` `S_5`); `Poincaré d=32` (`76,2%`) perdeu p/ `Euclidiano d=32` (`87,4%`); `FMM` apagou agulha (`cos=0,075`) |
| **`T17` `Event-Delta` PTQ**, **`T49` `Llull-Volvelle` `94×` PTQ** | Onda 1 (`Qwen2.5-0.5B`) | `Event-Delta` degradou PPL (`+1,3 a +7,2`); `Llull` `94×` colapsou (`PPL 73.325`) |
| **`T22` `VOI-Tree`**, **`T25` `Gauge-Ensemble SO(2)`** | Onda 4 (`Lumina-2-9B` & `Qwen2.5-0.5B`) | `VOI-Tree` perdeu `−10 pp` (`25%` vs `35%` `Maj@3`); `Gauge-Ensemble` piorou NLL em todos os `ε` |
| **`T11` `GB-Basis`**, **`T36` `VIB-Bits` (p/ Q2)**, **`T39` `SinkLoop` (zero-shot)**, **`T37` `K-FFT-Linear`** | Onda 5 (`Qwen2.5-0.5B` & `WikiText-103`) | `GB-Basis` só ganhou `0,2%` sobre `Hadamard-64` fixo; `VIB` piorou degradação `2-bit` *(bônus FP16 não testado em `100M` tok)*; `SinkLoop` recuperou só `1%` zero-shot; `K-FFT` `109×` mais lento e `+0,34 BPB` |
| **`T8` `MPOLinear` (PTQ & from-scratch)** | Wave 3 & Onda 6 (`WikiText-103`, `d=1024`) | Encerrado definitivamente: `6,38×` mais lento que denso em `B=1 d=1024` (`166` vs `26 μs`) |
| **`T34` `Energy-Spec K=6`**, **`T35` `kNN-Residual` (`12K`)**, **`T42` `CTAL` (não-SPD)**, **`T24` `Denoise-CoT`**, **`T38` `Gibbs 3-SAT`** | Onda 6 (`Qwen2.5-0.5B` & sintéticos) | `Energy-Spec` (`+0,88 pp` vs gate `+12 pp`); `kNN-12K` piorou PPL (`−2,5%` a `−10,2%`); `CTAL` não-SPD estagnou em `600` iters (`0,17×`); `Denoise-CoT` `AUC 0,663` (`0%` reparo); `Gibbs` (`71%`) perdeu p/ `Best-of-64` (`79%`) |
| **Pré-campanha (CPU falsificados)** | Baterias iniciais CPU | `ABSC` Butterfly (`5,15×` lento, pior que `looped`), estado complexo $\mathbb{C}^{d\times d}$ (perdeu p/ Real iso-byte em $M>32$), `KPR` simétrico e fotônica MZI densa para `10B` |

*(Nota: `T47 Panini-Anuvritti` reduziu `−25%` tokens de prompt na Onda 4, mas ficou **inconclusivo** por `0%` acc em aritmética decimal mental sem `<think>` em ambos os braços.)*

---

## 4. Curva Definitiva de Saturação — Onda 7B (`65M`, `~100M` Tokens Únicos `FineWeb-Edu`, `2× T4`)

Protocolo de pré-treino real (`dim=512, L=12, n_heads=8, hidden=1536, seq=512, V=50.257 GPT-2 BPE`, batch efetivo `16.384 tok/step`, `AdamW lr=6e-4 + warmup + cosine decay`, `RoPE/RMSNorm/loss FP32`, NVML por GPU):

| Modelo | Params (Total / Backbone) | Tokens | `FW_PPL` (↓) | `WT_PPL` (↓) | Treino (`tok/s`) | Energia (`mJ/tok`) | Eval (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline_dense_bpe`** (`RoPE + SwiGLU`) | `66,64M` / `40,91M` | `99,94M` | **`72,86`** 🏆 | **`217,15`** 🏆 | `15.799` | `4,13` | `25.348` | `5.379 MiB` |
| `haar_only_bpe` (`T34b`) | `66,64M` / `40,91M` | `99,94M` | `80,09` (`+9,9%`) | `242,48` (`+11,7%`) | `14.509` | `4,51` | `20.621` | `5.482 MiB` |
| `morpho_haar_bpe` (`Morpho K=2 + Haar`) | `43,10M` / `17,36M` | `94,77M`* | `90,54` (`+24,3%`) | `300,60` (`+38,4%`) | `12.141` | `5,38` | `14.762` | `5.947 MiB` |
| `deq_anderson_bpe` (`K=4 Anderson + Haar`) | `29,14M` / **`3,41M`** | `99,94M` | `98,52` (`+35,2%`) | `317,19` (`+46,1%`) | **`25.006`** | **`2,65`** | **`41.535`** | **`3.867 MiB`** |

*(\*`morpho_haar_bpe` atingiu o teto de `7.800s` em `94,77M` tokens. Lição metodológica: validações arquiteturais abaixo de `~10M` tokens geram falsos positivos de convergência inicial — como `Haar-FFN`, que venceu em `2,3M` tokens na Onda 7 mas perdeu por `+9,9%` em `100M` tokens.)*
