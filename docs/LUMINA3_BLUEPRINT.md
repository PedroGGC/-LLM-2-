# Blueprint Operacional — `Lumina 3` (`6B–12B`, Multimodal + Eficiência Extrema)

> **Status:** **PRÉ-EXECUÇÃO (Regras Invariantes Travadas em 13/12/2026)**
> Este guia fixa **as regras de engenharia, protocolo de benchmarks, ringue físico e portões *go/no-go*** que **não mudam** com o lançamento de novos modelos. A escolha definitiva de **Doador, Teacher, Datasets e Lista Final de Benchmarks** fica aberta até a revisão de **início de janeiro/2027** (janela para eventual `Qwen 4` `6B–12B`).
> Pesquisa científica de suporte e 5 hipóteses experimentais: [`docs/LUMINA3_RESEARCH_DOSSIER_DEC2026.md`](LUMINA3_RESEARCH_DOSSIER_DEC2026.md).

---

## 1. Regras Invariantes de Benchmarks & Validade Comparativa

> **Princípio inegociável:** alterar qualquer detalhe de um benchmark (`max_tokens`, amostragem, prompt, parser, formato numérico ou verificador) **invalida a comparação 1:1** com placares publicados por terceiros.

### 1.1 Dois Modos Claros (Nunca Misturar)
1. **Modo Oficial (Comparação Externa 1:1):**
   - **Dataset 100% completo** (sem amostragem reduzida).
   - **Parâmetros oficiais exatos** (`max_tokens` oficial do benchmark — incluindo `32K–64K` para raciocínio longo quando exigido — temperatura/amostragem oficiais e verificador/juiz oficial).
   - **Sem corte por tempo de sessão:** se uma prova oficial não couber em 12h do Kaggle, o script deve suportar **retomada por item (*sharding* + checkpoint JSONL incremental)** em 2+ sessões, **nunca** reduzir `max_tokens` nem cortar questões.
   - **Precisão:** rodar no formato full sem quantização (**`F16`** validado sem overflow, ou **`BF16`** se a arquitetura exigir).
2. **Modo A/B Interno (Pilotos & *Gate* Base vs `Lumina 3`):**
   - Usado apenas para decisões rápidas de engenharia entre a **Base Oficial** e o **`Lumina 3`** (Onda 0 vs Pilotos).
   - **Obrigatório:** rodar **a Base Oficial e o `Lumina 3` exatamente no mesmo harness, mesmo hardware, mesma precisão, mesmos `max_tokens`, mesma semente e mesmo verificador** — nunca comparar nota de harness interno contra número de blog externo.
   - Toda tabela em `VALIDATION.md` e `README.md` deve declarar explicitamente no cabeçalho se o resultado é **`[Protocolo Oficial 1:1]`** ou **`[A/B Interno — mesmo harness]`**.

### 1.2 Regra Oficial do Ringue Físico NVML
- **Ringue Principal (entre modelos):** **100% em `F16` puro (sem quantização)** para o `Lumina 3` e todos os competidores (salvo se a Onda 0 detectar overflow numérico em `F16`, caso em que todo o Ringue Principal usa `BF16`).
- **Legibilidade obrigatória:** **1 métrica por coluna** — proibido empilhar múltiplos valores separados por `/` na mesma célula.
- **Tabela de Quantizações (separada e exclusiva do `Lumina 3`):** compara apenas o próprio `Lumina 3` entre **`F16`**, **`Q8_0`**, **`Q6_K`**, **`Q5_K_M`** e **`Q4_K_M`** (sem `IQ3_M`, descartado no Lumina 2 por ser mais lento e gastar `+42%` mais energia que `Q4_K_M`) para documentar exatamente o que se ganha/perde em VRAM, velocidade, energia e acurácia.

---

## 2. Checklist de Infraestrutura (Antes da Onda 0)

Quatro pendências herdadas do `Lumina 2` que devem ser corrigidas antes de rodar qualquer GPU do `Lumina 3`:

| # | Alvo | Problema registrado no `Lumina 2` | Correção obrigatória antes da Onda 0 |
|---|---|---|---|
| **1** | `scripts/lumina2_pro_eval_wave_c.py` *(ou sucessor L3)* | Morreu com `SIGKILL (9)` por OOM de RAM do container Kaggle ao carregar `RealWorldQA` após 4 datasets PIL em memória. | Liberar listas/imagens (`del` + `gc.collect()`) entre benchmarks e fatiar/iterar sob demanda sem materializar todas as imagens PIL juntas. |
| **2** | `scripts/lumina2_pro_eval_wave_d.py` *(ou sucessor L3)* | `allenai/olmOCR-bench` falhou nos 5 splits por conflito de schema em `load_dataset`; `ExtractBench-short` zerou (`0/2661`) por *exact-match* rígido sem GBNF. | Ler `olmOCR-bench` diretamente via `hf_hub_download` (JSONL/PDF) e avaliar extração estruturada com GBNF / schema oficial do benchmark. |
| **3** | `scripts/lumina2_pro_eval_wave_b.py` *(ou sucessor L3)* | Anomalia não diagnosticada no `RULER`: `16K/32K/56K = 100%`, mas `4K = 25%`. | Inspecionar amostra a amostra (prompt/stop/truncamento) e corrigir o harness antes de usar `RULER` no Gate Onda 0. |
| **4** | `scripts/lumina2_gguf_harness.py` + scripts de eval | `MTP A/B` falhou (`--spec-type` inválido no `llama-completion`); provas longas precisaram reduzir `max_tokens` ou `n`. | Validar flag oficial de **`MTP ON vs OFF`** no `llama-server` / `llama-speculative` + adicionar **checkpoint incremental por questão** (`resume`) em todas as Waves. |

---

## 3. Contrato de Treino, Fases & Portões *Go/No-Go*

### 3.1 Mix Obrigatório em Todas as Fases de Treino
- **`30%` Visão, OCR & Anti-Alucinação** (replay visual contínuo — proibido rodar fase longa só-texto como no NB2 do Lumina 2).
- **`30%` PT-BR + Uso Real + Uncensored** (alvo `0/100` recusas).
- **`20%` Código, Terminal & JSON/Ferramentas** (`RLVR` com verificador executável + GBNF).
- **`20%` STEM & Matemática Concisa** (raciocínio adaptativo sem *Thinking Collapse*).

### 3.2 Sequência de Execução (Ondas 0 → 4)
1. **Onda 0 — Baseline Oficial & Calibração:**
   - Verificar paridade numérica **`F16` vs `BF16`** da base escolhida na GPU alvo.
   - Validar **`MTP ON vs OFF`** em `llama-server` (Hipótese `H-L3.4`).
   - Rodar **Ringue Físico NVML (`F16`)** + **Bateria de Benchmarks** + **`0/100` recusas** na **Base Oficial** para estabelecer a linha de corte exata.
2. **Onda 1 — Pilotos A/B Baratos (Hipóteses `H-L3.1` a `H-L3.5`):**
   - Testar cada alavanca isoladamente (`StratEdit`, `MinRSI`, `ErrorBook-RSI` + `DreamRealm`/`GEM-MM`, `ResiSight`, *Selective-OPD* curto) com portão numérico próprio antes de combinar. **Alavanca que não passa no A/B é descartada.**
3. **Onda 2 — Treino Completo `Lumina 3` (`30/30/20/20`):**
   - Somente com as alavancas aprovadas na Onda 1 + gate de drift visual (`ErrorBook-RSI`) a cada checkpoint.
4. **Onda 3 — Exportação & Empacotamento:**
   - Checkpoint HF `BF16` + sidecar/head `MTP`.
   - GGUF oficial com `imatrix` 4-domínios + `mmproj-F16`: **`F16`**, **`Q8_0`**, **`Q6_K`**, **`Q5_K_M`**, **`Q4_K_M`**.
5. **Onda 4 — Gate Final (Critérios de Aprovação do Release):**
   - [ ] **`0 / 100` recusas** re-auditado **no checkpoint final** (EN + PT-BR).
   - [ ] **Zero regressão:** empatar ou superar a Base Oficial no mesmo protocolo em **Visão**, **Uso Real/PT-BR** e **STEM/Código**.
   - [ ] **Eficiência física comprovada:** **`≥1,5×` menos `Joules/tarefa`** medidos via NVML em GPU real (`MTP` + raciocínio conciso).
   - [ ] **Ringue Principal `F16`** + **Tabela de Quantizações do `Lumina 3`** publicados em `VALIDATION.md` e `README.md`.

---

## 4. Slots Abertos — Fechar na Revisão de Janeiro/2027

Estes 4 itens são intencionalmente deixados em aberto durante a pausa de 2–3 semanas para capturar lançamentos de fim de dezembro/2026:

- **Doador (`6B–12B`, multimodal, mainline `llama.cpp`):** *TBD Jan/2027* — Preferência: eventual **`Qwen 4` `6B–12B`**; Plano B já validado: **`Qwen/Qwen3.5-9B` oficial** (Apache 2.0).
- **Teacher (para *Selective-OPD* curto):** *TBD Jan/2027* — Candidato atual #1: **`Qwen/Qwen4-35B-A3B`** (Apache 2.0, multimodal, `3B` ativos).
- **Lista Final de Datasets (`30/30/20/20`):** *TBD Jan/2027* (auditar novidades de fim de dez/2026 + candidatos já levantados no dossiê).
- **Lista Final de Benchmarks Oficiais:** *TBD Jan/2027* (revisar quais benchmarks entram no Modo Oficial 1:1 com *sharding* completo e quais ficam no A/B rápido).
