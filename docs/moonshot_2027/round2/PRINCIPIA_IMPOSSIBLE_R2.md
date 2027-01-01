# PRINCIPIA IMPOSSIBLE — Rodada 2: Síntese Adversarial das Fronteiras Remanescentes (Moonshot 2027)

> **Missão:** Atacar exclusivamente as **3 Fronteiras Duras não resolvidas na Rodada 1** (`F1: DNA Neural na SRAM`, `F2: Pensamento Silencioso em Linguagem Aberta`, `F3: Plasticidade de Habilidades a ~20W`) sem repetir `H-P1`..`H-P10` e respeitando integralmente os teoremas de conservação, os limites de Shannon/Landauer, a física do silício CMOS/GPU (`sm_75`/`sm_80`/`sm_89`) e o **Cemitério Científico** do repositório `LLM2-Lab`.  
> **Data:** `31/12/2026` · **Status:** **Debate Adversarial + Falsificação Empírica & Protótipo Validado em CPU Concluídos (`1/9` Sobrevivente Validado em CPU, `8/9` Mortos Arquivados)**  
> **Artefatos de Origem (Rodada 2 & Rodada 1):**  
> - `docs/moonshot_2027/PRINCIPIA_IMPOSSIBLE.md` (Rodada 1: `3/10` sobreviventes — `SU2-Chunk`, `Hadamard-Syndrome`, `Typed-EGraph-MDL`)  
> - `docs/moonshot_2027/round2/debate_r2_polimata.md` (9 hipóteses radicais `H2-1`..`H2-9`)  
> - `docs/moonshot_2027/round2/debate_r2_cetico.md` (falsificações físicas/informacionais e amputações cirúrgicas)  
> - `scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py` (único sobrevivente validado em CPU)

---

## 1. Contexto e Metodologia Adversarial (Rodada 2)

A Rodada 1 (`PRINCIPIA_IMPOSSIBLE.md`) quebrou parcialmente os cinco axiomas clássicos do Transformer por meio de três sobreviventes validados em CPU (`SU2-Chunk` `H-P2`, `Hadamard-Syndrome + SDM-RAM` `H-P5` e `Typed-EGraph-MDL` `H-P8`), mas deixou explícitas **três fronteiras duras** que nenhum dos três mecanismos cobria:

| Fronteira | Problema Físico / Informacional Remanescente | Por Que a Rodada 1 Não Resolveu |
|---|---|---|
| **F1 — Pesos como Programas ("DNA Neural") na SRAM** | Em `batch=1`, `y = W x` tem intensidade aritmética $\sim 1\text{ FLOP/byte}$ (`5–20 pJ/bit` na DRAM vs. `0,2 pJ` na FMA), deixando $>98\%$ dos Tensor Cores ociosos. | `H-P2`/`H-P5`/`H-P8` não sintetizam transformações densas de camada a partir de poucas dezenas de KiB residentes na SRAM/L2 sem perder expressividade em `100M+` tokens. |
| **F2 — Pensamento Silencioso em Linguagem Aberta (Sem Oráculo)** | Gerar `~2.000` tokens de `<think>` custa `~2.000` leituras completas da DRAM em `batch=1`, mas prosa aberta e raciocínio ambíguo não possuem verificador formal. | `Typed-EGraph-MDL` (`H-P8`) exige DSL tipada e oráculo/verificador executável; em linguagem natural aberta, `T51` (`-35 pp`) e `T24` (`AUC 0,663`) falharam. |
| **F3 — Plasticidade de Habilidades a `~20W` (Além de Lookup)** | Adquirir novos circuitos/operadores algorítmicos continuamente sem *backpropagation* global (fita de ativações $O(LTd)$ em DRAM), sem explosão de norma e sem esquecimento catastrófico. | `Hadamard-Syndrome` (`H-P5`) grava e recupera pares discretos `(key -> value)` em $O(1)$, mas é memória associativa estática incapaz de generalizar regras algorítmicas em entradas inéditas. |

### 1.1 Protocolo Adversarial, Blindagem contra o Cemitério e Balanço Honesto Final

O protocolo de quatro papéis da Rodada 1 (Polímata $\to$ Físico Cético $\to$ Matemático/Prototipador em CPU $\to$ Curador) aplicou na Rodada 2 uma filtragem ainda mais rígida:

- **Proibição estrita de repetição ou disfarce:** Vetado reutilizar `H-P1`..`H-P10` ou disfarçar mecanismos já mortos no Cemitério Científico (`MPOLinear T8` `6,38×` lento, `ABSC` `5,15×` lento, `Haar-FFN T34b` armadilha `<10M` tokens, `K-FFT T37` `109×` lento, `Morpho-Cheby T7`, `BPMQ H3` `0,275×`, `Denoise-CoT T24`, `Watt-Maxwell / <think> Quenching T51` `-35,0 pp`, `VOI-Tree T22`, `T42 CTAL` não-SPD, `T6 SlowAstrocyticMLP`, explosão `Titans`, EqProp/adiabático impossível em CMOS).
- **Invariantes físicos invioláveis:** Parede de micro-kernel (`~12 μs/kernel`, Onda 8 H1), assimetria Tensor Core (`65–312 TFLOP/s`, `mma.m16n8k16` exigindo $M \ge 16$) vs. SIMT ALU/SFU (`8–19 TOP/s`), sub-ocupação de SMs em `batch=1` (`T4` `40` SMs / `L4` `58` SMs / `A100` `108` SMs), **Teorema No-Go Causal-Ortogonal** ($u_s \in O(2d)\cap\text{Causal} \implies \text{diag}(A,D)$), e parede de capacidade de Shannon em `100M+` tokens únicos (`FineWeb-Edu`, `V=50.257`).
- **Regra anti-trapaça na execução em CPU (`SPEC.md` §3.2.B):** Se um sobrevivente condicional da análise do Físico Cético falhar no testbench honesto de CPU sob um único ciclo limpo sem relaxamento de *gates*, é **rebaixado imediatamente a `MORTO`**.

| Fronteira Atacada | Hipóteses Propostas | Mortos pelo Cético | Mortos na Falsificação CPU | Sobreviventes Validados em CPU |
|---|---:|---:|---:|---:|
| **F1 — DNA Neural na SRAM** | `3` (`H2-1`, `H2-2`, `H2-3`) | `3` | `0` *(bloqueado para protótipo)* | **`0/3`** |
| **F2 — Pensamento Silencioso Aberto** | `3` (`H2-4`, `H2-5`, `H2-6`) | `2` (`H2-4`, `H2-5`) | `1` (`H2-6` `IB-Latent-Jacobi`) | **`0/3`** |
| **F3 — Plasticidade de Habilidades `~20W`** | `3` (`H2-7`, `H2-8`, `H2-9`) | `2` (`H2-7`, `H2-8`) | `0` | **`1/3`** (`H2-9` `Dendritic-Cone-Kaczmarz`) |
| **Total da Rodada 2** | **`9`** | **`7`** | **`1`** | **`1/9` Sobrevivente · `8/9` Mortos** |

---

## 2. Mapa das 8 Ideias Mortas (`H2-1`..`H2-8`) e Autópsias Técnicas

Oito das nove propostas da Rodada 2 foram falsificadas (`7` na auditoria analítica do Físico Cético e `1` na falsificação empírica estrita em CPU) e arquivadas permanentemente sem alocação de horas de GPU.

| ID | Hipótese | Fronteira | Estágio da Morte | Motivo Primário da Falsificação (Álgebra / Silício / Informação / CPU) |
|---|---|---|---|---|
| **H2-1** | `Clifford-Cayley DNA` | F1: SRAM DNA | Cético (Teoria/Silício) | Homomorfismo de $Cl_{4,0}$ colapsa $K=\lambda I + L(g)+\frac{1}{2}L(g)^2 \equiv L(\tilde{g})$ (16 GDL de 256); `M=1` desperdiça `93,75%` do `mma.m16n8k16`; prende `1` SM ou bate em `12 μs/kernel`; `16 KiB` viola Shannon |
| **H2-2** | `IFS-TensorCore` | F1: SRAM DNA | Cético (Teoria/Silício) | Disfarce de Kronecker/MPO (`vec(LXR^T)=(R⊗L)vec(X)`, família `T8`/`ABSC`); em `batch=1`, matriz `32×32` ocupa `1/108` SMs (`A100`) ou paga sync cross-SM (`12 μs`); `34 KiB` (`60×` comp.) viola Shannon |
| **H2-3** | `SIREN-Tile` | F1: SRAM DNA | Cético (**Kill-Switch F1-A**) | Termo $H+\alpha H^{\odot 2}$ obriga sintetizar $O(d^2)$ elementos em ALU/SFU (`~45M` elem. / `~135M` FMAs escalares para `4096×11008`) por token só para multiplicar por `1` vetor $x$ em `batch=1`; INR suave viola Shannon |
| **H2-4** | `SB-Latent` | F2: Pensamento | Cético (**Kill-Switch F2-A/B**) | Flow Matching ODE ($\sigma_k=0, K\le 3$) colapsa bifurcações na média modal borrada ($0{,}5A+0{,}5B$); SDE $K\gg 3$ perde economia; atenção cruzada de `M=16` slots lê `KV-cache` `48×` |
| **H2-5** | `Galerkin-Think` | F2: Pensamento | Cético (Numérica/Silício) | Fenômeno de Gibbs ($O(1)$ overshoot) em saltos lógicos discretos expandidos em $M\le 8$ polinômios globais; Picard $K=1\text{–}2$ não converge para Transformer não-contrativo; `Q=16` lê KV `16K×` |
| **H2-6** | `IB-Latent-Jacobi` | F2: Pensamento | **CPU Empírica (`SPEC` §3.2.B)** | Aprovada após amputar `lm_head` $B L_c V$ e Jacobi no backbone; **falsificada na CPU**: dispersão não-supervisionada de `sigma_tilde` inverteu (`coupled_s0_p90 > fork_s0_med` em todo `beta_ib`) e Jacobi colapsou na média modal |
| **H2-7** | `Stiefel-Oja-Skill` | F3: Plasticidade | Cético (Teoria/Silício) | DFA $B_l e_{\text{out}}$ desalinhado ($\cos\le 0$) em profundidade; exaustão permanente do núcleo nulo em $K=d/r$ tarefas ($I_d-P_{\text{old}}\to 0$); `P_old` $O(d^2)$ + Woodbury $2r\times 2r$ por passo; `M_l` único desprotegido |
| **H2-8** | `Lyapunov-TargetProp` | F3: Plasticidade | Cético (Teoria/Silício) | Inverso local $g_l \neq f_l^{-1}$ dessincroniza sob plasticidade rápida (e inexiste em `ReLU`/retangular); recalibração viola `~20W`; `3–4×` tráfego DRAM (`W, V, R, Omega`); $W_l$ único esquece |

### 2.1 Fronteira 1 (`H2-1`, `H2-2`, `H2-3`) — Conclusão Estrutural de `0/3` em DNA Neural na SRAM

As três hipóteses da Fronteira 1 fracassaram antes mesmo da prototipação por colidirem simultaneamente com **duas leis físicas acopladas**:

1. **Paradoxo `batch=1` entre Ocupação de SMs/Tensor Cores e Síntese em ALU/SFU:**
   - Se o método comprime a matriz dobrando o vetor de ativação $x \in \mathbb{R}^d$ em uma pequena matriz `16×32` (`H2-1`) ou `32×32` (`H2-2`) para rodar dentro de 1 bloco de Shared Memory e evitar a parede de `~12 μs/kernel`, toda a camada fica confinada a **1 único SM** — deixando **`39/40` (`T4`), `57/58` (`L4`) ou `107/108` (`A100`) SMs 100% ociosos**! Distribuir sub-operações entre SMs reintroduz sincronização em memória global (`~12 μs/kernel`). Além disso, em `H2-1`, como $L: Cl_{4,0} \to \mathbb{R}^{16\times 16}$ é um homomorfismo de álgebra associativa ($L(a)L(b)=L(ab)$), o termo polinomial $\lambda I_{16} + L(g) + \frac{1}{2}L(g)^2$ colapsa identicamente para $L(\lambda + g + \frac{1}{2}g^2)$, mantendo `93,75%` dos 256 graus de liberdade da matriz `16×16` inacessíveis e operando a `M=1` por coluna.
   - Se, inversamente, o método tenta preencher os SMs sintetizando tiles `64×64` não-lineares (`H2-3`, onde $H_{u,v} + \alpha H_{u,v}^{\odot 2}$ impede aplicar $(U \text{diag}(\gamma) V^\top) x$ diretamente em $O(dr)$), ele é forçado a materializar todos os $O(d^2)$ elementos em ALU/SFU (`~45M` elementos e `~135M` FMAs escalares para uma FFN `4096×11008`) apenas para multiplicar por **1 único vetor $x$** em `batch=1`, sendo derrotado em velocidade e energia pelo streaming direto de **`Lumina-Q4`** (`151–179 GB/s` na `T4`, Onda 8 H3).
2. **A Parede de Shannon em `100M+` Tokens (`T34b`):**
   - Comprimir matrizes densas `W_FFN` em **`16–80 KiB`** de parâmetros procedurais por camada (`25×–60×` de compressão) impõe um teto estrito de bits incapaz de sustentar a entropia lexical e factual de `100M+` tokens únicos em `FineWeb-Edu` (`V = 50.257`). Toda proposta puramente procedural de poucas dezenas de KB para substituir `W_FFN` reencena a armadilha `<10M` tokens de **`T34b Haar-FFN`** (`-17,4%` em `2,3M` tok $\to$ **`+9,9% FW_PPL`** em `99,94M` tok) e **`T7 Morpho-Cheby`** (`+24,3%`).

**Diagnóstico de `0/3` na F1:** O caminho físico real para reduzir o desperdício de DRAM em `batch=1` **não** é encolher `W_FFN` abaixo da entropia da língua por síntese procedural, e sim: (i) descarregar entropia factual discreta para fora dos pesos em **`Hadamard-Syndrome + SDM-RAM`** (`H-P5`, `0 MiB` VRAM), (ii) elevar o *batch* efetivo por leitura de pesos via emissão especulativa/paralela verificada (`MTP K=2` + `Typed-EGraph-MDL`), e (iii) aplicar compressão **sem perda** compatível com L2 (`T27 ANS` / `Onda 8 H1`).

### 2.2 Fronteira 2 (`H2-4`, `H2-5`, `H2-6`) — Autópsia da Falsificação Empírica de `H2-6` em CPU

Enquanto `H2-4` (`SB-Latent`) e `H2-5` (`Galerkin-Think`) caíram já na análise física (média modal $0{,}5 A + 0{,}5 B$ sem oráculo, fenômeno de Gibbs em raciocínio descontínuo, e amplificação de `48×` / `16K×` no tráfego de `KV-cache`), **`H2-6` (`IB-Jacobi-CoT`)** foi cirurgicamente amputada pelo Cético para **`IB-Latent-Jacobi`**:
- **Amputações aplicadas:** Remoção de `lm_head` ($B\cdot L_c\cdot V$) e `JSD` em 50K classes por passo; confinamento da relaxação de Jacobi ($K=2$) a uma cabeça latente leve (`<= 15%` dos params do backbone, sobre `h_t = sg(Backbone_AR(x))`); **1 única chamada** a `lm_head` após portão variacional-Jacobi $\delta_j = \tilde{\sigma}_j + \lambda_{\text{jac}}\delta_j^{\text{jac}} \le \tau_{\text{lat}}$ sem nenhum rótulo supervisório de bifurcação.

Submetida ao testbench honesto de CPU (`toy_r2_h26_ib_jacobi.py`, `seed=202702`, `VAL_CUE_PAIRS` disjuntos, onde o `Backbone_AR` isolado obteve `100%` em *spans* acoplados e bifurcações), **`H2-6` foi falsificada empiricamente** conforme a regra de `SPEC.md` §3.2.B:

| Execução / Varredura (`beta_ib`, `d_ff_ib=160`, `ratio=0.1396 <= 0.15`) | `coupled_s0_delta_p90` | `fork_slot0_delta_med` (`min`) | `coupled_acc` | `fork_validity` | `overall_acc` *(gap vs AR `1.0`)* | `concepts/pass` (`cpp`) | `dram_speedup` | Status vs. Gates (`SPEC` §3.2.B) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Execução Base** (`beta_ib=0.010`) | `0.8573` | `0.6609` (`0.5365`) | — | — | — | `1.0000` *(`< 2.0`)* | `0.8836×` *(`< 1.6×`)* | **FALHOU** (`exit code 1`) |
| `beta_ib = 0.001` *(sweep)* | `0.2765` | `0.2289` | — | — | — | — | — | **FALHOU** (`p90_coupled > med_fork`) |
| `beta_ib = 0.002` *(sweep)* | `0.4290` | `0.4040` | — | — | — | — | — | **FALHOU** (`p90_coupled > med_fork`) |
| `beta_ib = 0.003` *(melhor trade-off)* | `0.5060` | `0.4470` | `0.9062` | `0.9844` | `0.9453` *(`-5.47 pp` > `2.0 pp`)* | `2.3415` | — | **FALHOU** (gap `-5.47 pp` + inversão de $\delta_0$) |
| `beta_ib = 0.004` *(sweep)* | `0.6484` | `0.5424` | — | — | — | — | — | **FALHOU** (`p90_coupled > med_fork`) |
| `ungated_all_b` *(Jacobi sem portão)* | — | — | `0.9375` *(`+17.19 pp` vs `k0` `0.7656`)* | `0.5312` | — | — | — | Colapso em bifurcações (`0.5312`) |

**As 3 causas mecanicistas provadas pela falsificação de `H2-6`:**
1. **Saturação de Slot-0 por atalho linear (`u_t = W_ctx(h_t)`):** Nos *spans* determinísticos acoplados, a projeção contextual direta resolve cedo a perda $\mathcal{L}_{\text{NLL}}$ do slot 0, deixando o termo KL dominante empurrar a dispersão relativa $\tilde{\sigma}_0$ para cima (`0.33–0.39`) mesmo quando a continuação é unimodal.
2. **Compromisso da projeção linear `W_enc` entre âncoras unimodais e bimodais:** Sem sinal supervisório de bifurcação nem busca discreta, o codificador variacional linear não separa a variância epistêmica de uma bifurcação (`50%/50%`) da variância residual de um *span* acoplado, mantendo **`coupled_s0_delta_p90 > fork_slot0_delta_med > fork_slot0_delta_min`** em **toda** a varredura de `beta_ib` (`0.0002` a `0.010`).
3. **Convergência suave de `JacobiBiBlock` determinístico para a média modal:** Em `eval` ($\tilde{z}_0 = \mu_0$), a relaxação de Jacobi $K=2$ estabiliza suavemente no ponto fixo médio $0{,}5 A + 0{,}5 B$ tanto em *spans* acoplados quanto em bifurcações (`delta_jac = 0.03–0.06` em ambos os regimes), fornecendo sinal **praticamente nulo** para detectar bifurcações sem oráculo — enquanto o modelo sem portão (`ungated_all_b`) acerta `93,75%` dos *spans* acoplados (`+17,19 pp` sobre `parallel_k0_no_relax` `76,56%`), mas despenca para `53,12%` nas bifurcações.

Por fidelidade estrita a `SPEC.md` §3.2.B (sem relaxar *gates* nem vazar rótulos de bifurcação), **`H2-6` foi rebaixada a `MORTO`**, encerrando a Fronteira 2 em **`0/3`**.

### 2.3 Fronteira 3 (`H2-7`, `H2-8`) — Por Que DFA Profundo e TargetProp Local Morreram

- **`H2-7` (`Stiefel-Oja-Skill`):** Além do desalinhamento direcional do DFA cego $e_l = B_l e_{\text{out}}$ ($\cos \le 0$ através de pilhas não-lineares), a projeção no complemento ortogonal $(I_d - P_{\text{old}, l})$ de um único bloco compartilhado $(U_l, M_l)$ **esgota permanentemente a capacidade** após apenas $K = d/r$ tarefas ($128/16 = 8$), exige $O(d^2)$ de estado para $P_{\text{old}, l}$, requer inversão densa de Woodbury $2r \times 2r$ em **cada passo de atualização**, e deixa $M_l$ desprotegido contra interferência entre habilidades.
- **`H2-8` (`Lyapunov-TargetProp`):** Em plasticidade contínua rápida, $W_l$ muda antes que o micro-inverso local $g_l$ se ajuste, violando $g_l \approx f_l^{-1}$ (que sequer existe em camadas com `ReLU` ou dimensões retangulares $d_{\text{out}} \neq d_{\text{in}}$). Re-calibrar $g_l$ com passos internos extras viola o orçamento de `~20W`, manter $(W_l, V_l, R_l, \Omega_l)$ multiplica por `3–4×` o tráfego em DRAM, e regularizar apenas com rigidez diagonal em um $W_l$ monolítico não impede interferência quando novas entradas ativam canais antigos.

---

## 3. O Sobrevivente Validado em CPU: `Dendritic-Cone-Kaczmarz` (`H2-9` depurado)

### 3.1 O Que Foi Amputado vs. Brecha Matemática Sobrevivente

A hipótese original `H2-9` (`Dendritic-QR-Modular`) continha falhas que causariam esquecimento ou estagnação em profundidade; todas foram removidas cirurgicamente para isolar o núcleo **`Dendritic-Cone-Kaczmarz`**:

- **Amputação 1 — Morte do DFA Cego Multi-Camada ($e_l = B_l e_{\text{out}}$):** O banco dendrítico opera em estágio único sobre a representação congelada do tronco $W_0$ usando o resíduo somático direto $e_{\text{res}}(x) = y^* - \hat{y}(x)$, com **`requires_grad == False` em todos os tensores e zero chamadas a `.backward()`** (zero fita de ativações em DRAM).
- **Amputação 2 — Morte do Roteamento Cosseno Suave sem Limiar:** Substituído por um **portão de cone angular rígido** com limiar calibrado $\tau_b$ ($\alpha_b(x) \equiv 0$ fora do cone) combinado com **congelamento absoluto** ($\eta \equiv 0$) dos ramos consolidados $b \in \mathcal{B}_{\text{frozen}}$.
- **Amputação 3 — Correção da Cegueira de Variância do Oja Puro:** Aplica `RMSNorm(x)` na entrada do ramo e modulação de 3º fator pelo erro residual $m(e_{\text{res}})$, usando uma expansão não-linear dual par/ímpar $\psi(z) \in \mathbb{R}^{3r}$ sobre $z = U_b^\top \text{RMSNorm}(x)$ para que o regressor de Kaczmarz $V_b \in \mathbb{R}^{d_{\text{out}} \times 3r}$ aprenda funções não-lineares gerais sem precisar retropropagar gradientes através de $V_b^\top$.

**Brecha que sobrevive:** Diferente de `Hadamard-Syndrome` (`H-P5`, memória de consulta discreta que devolve um vetor fixo por chave exata), cada ramo dendrítico recrutado armazena um **micro-circuito não-linear paramétrico** $V_b \psi(U_b^\top \text{RMSNorm}(x))$ que **generaliza regras algorítmicas sobre entradas contínuas inéditas (*held-out*)**, sem explosão de norma (`Titans`), sem perda de retenção (`SGD` sem *replay*) e sem exaustão dimensional rígida $K \le d/r$ (`H2-7`).

### 3.2 Equações Fechadas Exatas (`scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py`)

Para entrada $x \in \mathbb{R}^d$, tronco base congelado $W_0 \in \mathbb{R}^{d_{\text{out}} \times d}$, $\epsilon = 10^{-6}$, $\epsilon_k = 10^{-4}$ e direção normalizada $\hat{x} = \frac{x}{\|x\|_2 + \epsilon}$:

1. **Portão de Cone Angular & Integração Somática Esparsa:**
   Para cada ramo ativo $b \in \{1, \dots, B_{\text{active}}\}$ com protótipo unitário $k_b \in \mathbb{S}^{d-1}$, abertura $\tau_b \in [\tau_{\min}, 1)$, projetor $U_b \in \mathbb{R}^{d \times r}$ e efetor $V_b \in \mathbb{R}^{d_{\text{out}} \times 3r}$:
   $$\alpha_b(x) = \text{clip}\!\left(\frac{\cos(\hat{x}, k_b) - \tau_b}{1 - \tau_b + \epsilon},\; 0,\; 1\right), \qquad \tilde{x} = \text{RMSNorm}_{\text{FP32}}(x)$$
   $$\psi(z) = \big[\text{ReLU}(z);\; \text{ReLU}(-z);\; \tanh(z) \odot \tanh(z)\big] \in \mathbb{R}^{3r}$$
   $$\hat{y}(x) = W_0 x + \sum_{b=1}^{B_{\text{active}}} \alpha_b(x) \, V_b \, \psi\big(U_b^\top \tilde{x}\big)$$
2. **Recrutamento Não-Destrutivo por Resíduo:**
   Todos os ramos consolidados $b \in \mathcal{B}_{\text{frozen}}$ têm taxa de aprendizado estritamente zero ($\eta = 0$). Quando não há ramo plástico ativo no cone ($\alpha_b(x) > 0$) e o resíduo excede $\|e_{\text{res}}(x)\|_2 = \|y^* - \hat{y}(x)\|_2 > \tau_{\text{new}}$, recruta-se um novo ramo livre $b^*$ inicializado com:
   $$k_{b^*} \leftarrow \hat{x}, \qquad U_{b^*}^\top U_{b^*} = I_r \;\text{(QR reduzida)}, \qquad V_{b^*} \leftarrow \mathbf{0}, \qquad \tau_{b^*} = \min\!\left(0{,}95,\; \max\!\Big(\tau_{\min},\; \max_{b' \in \mathcal{B}_{\text{frozen}}}\cos(k_{b'}, \hat{x}) + \delta_{\text{sep}}\Big)\right)$$
   *(Note que $V_{b^*} = \mathbf{0}$ assegura perturbação inicial identicamente nula no momento do recrutamento.)*
3. **Atualização Local 3-Fator Oja + Kaczmarz Normalizado (`requires_grad == False`):**
   Seja $b^*$ o ramo plástico de maior ativação $\alpha_{b^*}(x) > 0$, $z = U_{b^*}^\top \tilde{x} \in \mathbb{R}^r$ e fator modulador limitado $m(e_{\text{res}}) = \frac{\|e_{\text{res}}\|_2}{\|e_{\text{res}}\|_2 + c_0} \in [0, 1)$:
   $$U_{b^*} \leftarrow U_{b^*} + \eta_U \, m(e_{\text{res}}) \, \big(\tilde{x} z^\top - U_{b^*} (z z^\top)\big)$$
   $$V_{b^*} \leftarrow \text{FrobCap}_{\rho_{\max}}\!\left(V_{b^*} + \eta_V \, \frac{\alpha_{b^*}(x)\, e_{\text{res}}(x)\, \psi(z)^\top}{\epsilon_k + \|\alpha_{b^*}(x)\psi(z)\|_2^2}\right)$$
   $$\text{onde}\quad \text{FrobCap}_{\rho_{\max}}(M) = M \cdot \min\!\left(1,\; \frac{\rho_{\max}}{\|M\|_F + \epsilon}\right), \qquad k_{b^*} \leftarrow \frac{(1-\eta_k)k_{b^*} + \eta_k \hat{x}}{\|(1-\eta_k)k_{b^*} + \eta_k \hat{x}\|_2 + \epsilon}$$
4. **Calibração Anti-Colisão & Refinamento Kaczmarz Pós-Calibração na Consolidação ($\mathcal{B}_{\text{frozen}}$):**
   Ao encerrar a sessão da habilidade $s$ sobre $\mathcal{S}_s = \{(x_i, y_i^*)\}$, o limiar do cone é travado acima da similaridade máxima com todos os protótipos congelados anteriores e ajustado à borda do suporte observado da sessão:
   $$\tau_{b^*} = \min\!\left(0{,}92,\; \max\!\Big(\tau_{\min},\; \min_{x \in \mathcal{S}_s} \cos(\hat{x}, k_{b^*}) - \delta_{\text{margin}},\; \max_{b' \in \mathcal{B}_{\text{frozen}}}\cos(k_{b'}, k_{b^*}) + \delta_{\text{sep}}\Big)\right)$$
   Em seguida, executam-se `3` passadas locais de ajuste Kaczmarz sobre $\mathcal{S}_s$ com `allow_recruit=False` e `update_prototype=False` (para alinhar $V_{b^*}$ exatamente à nova abertura calibrada $\alpha_{b^*}$), e $b^*$ entra permanentemente em $\mathcal{B}_{\text{frozen}}$.

**Hiperparâmetros Verificados no Script CPU:** `D_IN=64`, `D_OUT=24`, `R_RANK=32`, `B_MAX=16`, `S_SKILLS=5`, `M_SUBSPACE=7`, `N_TRAIN_PER_SKILL=180`, `N_TEST_PER_SKILL=120`, `TRAIN_EPOCHS=28`, `TAU_MIN=0.34`, `TAU_NEW=0.15`, `DELTA_MARGIN=0.28`, `DELTA_SEP=0.12`, `ETA_U=0.004`, `C0_MOD=0.5`, `ETA_V=0.35`, `RHO_MAX=12.0`, `ETA_K=0.05`, critério de acerto por amostra `rel_err <= 0.40` e `cos_sim >= 0.85` sobre o resíduo $y - W_0 x$.

### 3.3 Análise Assintótica & Orçamento `~20W` (DRAM / SRAM)

- **Complexidade de Inferência e Plasticidade:**
  - Seleção de cone: $O(B_{\text{active}} \cdot d)$ produto escalar de vetores unitários (apenas $B_{\text{active}}$ vetores de protótipo $k_b$).
  - Execução esparsa: $O\big(k_{\text{act}} \cdot r \cdot (d + 3 d_{\text{out}})\big)$, onde apenas os $k_{\text{act}}$ ramos com $\alpha_b(x) > 0$ são lidos e executados — no teste sequencial em CPU, **$k_{\text{act}} = 1$** por habilidade com **`0.0` de vazamento para ramos futuros**.
- **Tráfego DRAM/SRAM a `~20W`:**
  - **Zero fita de ativações para *backprop*:** Treinar um MLP tradicional exige armazenar ativações $O(L \cdot T \cdot d)$ e estados de `AdamW` ($2\times$ parâmetros em FP32 para $m, v$) na DRAM/VRAM. `Dendritic-Cone-Kaczmarz` mantém `requires_grad == False` em todos os pesos: o custo extra de estado para atualização contínua é **zero** além dos próprios tensores $(U_b, V_b, k_b, \tau_b)$ do ramo ativo.
  - Em escala de GPU/borda (`d=256, r=8` ou `d=512, r=16`), cada ramo $(U_b, V_b, k_b)$ ocupa apenas `~8,5 KiB` a `~34 KiB` em `FP16`, cabendo integralmente em L1/Shared Memory durante a atualização local 3-Fator Oja + Kaczmarz, com apenas **1 ramo** trafegado por amostra ativa.

### 3.4 Resultados Empíricos Reais em CPU (`scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py`)

Protocolo: `seed = 202702`, aprendizado sequencial de **$S = 5$ habilidades algorítmicas não-lineares distintas** (Regra 0: mapa quadrático acoplado + `tanh²`; Regra 1: rotação não-linear dependente da norma/ângulo + reflexão; Regra 2: ondas senoidais contínuas estilo XOR/paridade modular; Regra 3: composição polinomial-trigonométrica; Regra 4: circuito de limiares lineares por partes + gating), avaliadas em **600 amostras *held-out* (`120` por habilidade) nunca vistas no treino**, mais teste explícito de estabilidade em **`5×` mais passos contínuos** (`25.200` passos) e medição de vazamento de colisão de roteamento:

- **Execução:** `runtime_sec = 47.246` em CPU (single-thread local), **exit `0`**, **`nan_count = 0`**, **`gates_passed = true`**, **`all_gates_passed = true`**, **`requires_grad_any = false`**, **`backward_calls = 0`**, **`active_branches = 5`**.

| Método (`S = 5` Habilidades Algorítmicas Não-Lineares, *Held-Out*) | Acurácia Imediata Média | Acurácia Final Média (*Held-Out*) | Acurácia Final Habilidades Anteriores (`0..3`) | Retenção Média | Coseno Médio (*Held-Out*) | Vazamento de Roteamento | Norma `5×` Passos (`max \|\|U\|\|_2`, `max \|\|V\|\|_F`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Dendritic-Cone-Kaczmarz`** *(nosso)* | **`94.17%`** (`0.9417`) | **`94.17%`** (`0.9417`) | **`93.33%`** (`0.9333`) | **`100.0%`** (`1.0`) | **`0.9802`** | **`0.0`** (`< 0.02`) | **`1.0065`** (`<= 1.25`), **`4.8033`** (`<= 12.0`) |
| `sgd_global_backprop_no_replay` *(AdamW + `.backward()`)* | `100.0%` (`1.0`) | `26.0%` (`0.26`) | `7.5%` (`0.075`) | `7.5%` (`0.075`) | — | — | — |
| `static_lookup_knn_hp5` *(1-NN / soft-3NN estático)* | — | `56.0%` *(`1-NN`: `24.0%`, `3-NN`: `56.0%`)* | — | — | `0.9069` | — | — |
| `unnormalized_hebbian_delta` *(sem Oja/Kaczmarz/FrobCap)* | — | — | — | — | — | — | **EXPLODIU:** `1071310.375` (`U`), `1138955.875` (`V`) |

**Desempenho por Habilidade do `Dendritic-Cone-Kaczmarz` (Imediato = Final após todas as 5 tarefas, zero regressão):**

| Habilidade Algorítmica (*Held-Out*, `120` amostras cada) | Regra 0 (Quadrática/`tanh²`) | Regra 1 (Rotação Não-Linear) | Regra 2 (XOR Contínuo) | Regra 3 (Poli-Trig) | Regra 4 (Limiar/Gating) | Média (`5` Habilidades) |
|---|---:|---:|---:|---:|---:|---:|
| **Acurácia Imediata (`per_skill_immediate_acc`)** | `82.50%` (`0.825`) | `92.50%` (`0.925`) | `100.0%` (`1.0`) | `98.33%` (`0.9833`) | `97.50%` (`0.975`) | **`94.17%`** |
| **Acurácia Final (`per_skill_final_acc`)** | `82.50%` (`0.825`) | `92.50%` (`0.925`) | `100.0%` (`1.0`) | `98.33%` (`0.9833`) | `97.50%` (`0.975`) | **`94.17%`** |
| **$R^2$ Residual Final (`per_skill_final_r2`)** | `0.9248` | `0.9403` | `0.9661` | `0.9251` | `0.9510` | **`0.9415`** |

**Deltas Verificados contra Baselines Honestos (`seed = 202702`):**
- **Retenção vs. `sgd_global_backprop_no_replay`:** **`+92,50 pp`** (`100.0%` vs `7.5%`, superando com folga o *gate* `>= +40.0 pp`).
- **Generalização Algorítmica *Held-Out* vs. `static_lookup_knn_hp5`:** **`+38,17 pp`** (`94.17%` vs `56.0%` melhor kNN; `+70,17 pp` vs `1-NN` `24.0%`, superando o *gate* `>= +25.0 pp`).
- **Estabilidade de Norma em `5×` Passos Contínuos:** Razão de contenção de **`1.064.391,83×`** em $U$ (`1071310.375 / 1.0065`) e **`237.119,45×`** em $V$ (`1138955.875 / 4.8033`) frente ao baseline sem normalização Oja/Kaczmarz/FrobCap.

**Varredura de Robustez Multi-Semente (`202700..202705`, `6/6` Aprovadas em Todos os *Gates* + Estresse `10×`):**

| Semente | `mean_heldout_acc` | `per_skill_final_acc` (`0..4`) | Retenção | Vazamento | Ganho Retenção vs. SGD | Ganho *Held-Out* vs. kNN | Norma `5×` (`u5`, `v5`) | Norma `10×` (`u10`, `v10`) |
|---:|---:|---|---:|---:|---:|---:|---|---|
| `202700` | `89.67%` (`0.8967`) | `[0.5667, 0.95, 1.0, 0.9833, 0.9833]` | `1.0` | `0.0` | `+72.92 pp` | `+41.34 pp` | `1.0052`, `4.4064` | `1.0050`, `5.5812` |
| `202701` | `93.50%` (`0.9350`) | `[0.7667, 0.975, 1.0, 0.9833, 0.95]` | `1.0` | `0.0` | `+74.17 pp` | `+37.33 pp` | `1.0065`, `4.3847` | `1.0053`, `6.6288` |
| `202702` | `94.17%` (`0.9417`) | `[0.825, 0.925, 1.0, 0.9833, 0.975]` | `1.0` | `0.0` | `+92.50 pp` | `+38.17 pp` | `1.0065`, `4.8033` | `1.0062`, `5.4769` |
| `202703` | `94.17%` (`0.9417`) | `[0.8167, 0.95, 1.0, 0.975, 0.9667]` | `1.0` | `0.0` | `+87.29 pp` | `+38.84 pp` | `1.0061`, `4.6220` | `1.0058`, `5.5563` |
| `202704` | `93.17%` (`0.9317`) | `[0.7083, 0.9917, 1.0, 0.9583, 1.0]` | `1.0` | `0.0` | `+85.42 pp` | `+42.50 pp` | `1.0052`, `5.1012` | `1.0049`, `6.8978` |
| `202705` | `94.67%` (`0.9467`) | `[0.8417, 0.9583, 1.0, 0.9833, 0.95]` | `1.0` | `0.0` | `+64.37 pp` | `+45.50 pp` | `1.0057`, `4.1705` | `1.0059`, `5.0979` |

Em todas as 6 sementes (`202700..202705`), `mean_heldout_acc` variou entre **`0.8967` e `0.9467`** (`>= 0.85`), **`mean_retention = 1.0`**, **`routing_collision_leakage = 0.0`**, e mesmo sob estresse contínuo **`10×`** os limitadores de Oja + Kaczmarz/`FrobCap` mantiveram **`u10 <= 1.0062`** (`<= 1.25`) e **`v10 <= 6.8978`** (`<= 12.0`).

### 3.5 Primeiro Experimento Real em GPU (`L4` / `A100`) & *Kill-Switch* Explícito

- **Configuração e Dimensões:** Anexar um banco dendrítico (`B = 32` ramos, $r = 16$, `~17 KiB`/ramo em `FP16`) no topo da representação congelada de um checkpoint `Lumina-2-9B` / `65M`, treinando sequencialmente $\ge 4$ habilidades algorítmicas/estruturais (transformações de unidades SI, normalização de schema JSON, regras sintáticas Python, operadores modulares) sem `autograd` global dentro do orçamento de `~20W` (atualização online em `L4`/`CPU-pinned`), comparando contra um **oráculo LoRA** treinado com *backprop* por tarefa, `SGD` sem *replay* e `Hadamard-Syndrome` (`H-P5`).
- **Critério Explícito de *Kill-Switch* (`debate_r2_cetico.md` §3.2.4):**
  1. Se após $10$ habilidades consecutivas a colisão de cones causar queda **`> 5,0 pp`** nas habilidades anteriores congeladas, **ou**
  2. Se o despacho esparso de ramos em `batch=1` exceder **`50 μs/tok`** na `L4` (ou ficar **`> 10 pp`** abaixo do oráculo LoRA com *backprop* por tarefa), **matar** o roteamento dinâmico por cone contínuo e restringir os ramos dendríticos a adaptadores endereçados explicitamente por domínio.

---

## 4. Integração no "Santo Graal 2030" (Arquitetura Unificada Pós-Rodada 2) & Fronteiras Honestas Remanescentes

A Rodada 2 não substitui nenhum dos três sobreviventes da Rodada 1; ela preenche exatamente a lacuna da **Fronteira 3 (Plasticidade Paramétrica de Habilidades a `~20W`)** por meio do **`Dendritic-Cone-Kaczmarz` (`H2-9`)**, enquanto fecha honestamente as Fronteiras 1 e 2 como limites físicos/informacionais em aberto.

```
  Entrada (Tokens / AST / Símbolos)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. TRANSPORTE GEOMÉTRICO DE CONTEXTO — SU2-Chunk (H-P2, SRAM/L2)    │
  │    • Híbrido 3:1 (WY-Chunked SO(4) + Atenção Global esparsa)        │
  │    • Estado fixo O(1) em T; distingue ordem não-comutativa (AB≠BA)  │
  └──────────────┬──────────────────────────┬──────────────────┬────────┘
                 │ Consulta h_t (N ≤ d)     │ x_t congelado    │ Estado contextual
                 ▼                          ▼                  ▼
  ┌──────────────────────────┐  ┌────────────────────────┐  ┌──────────────────────────┐
  │ 2. MEMÓRIA DISCRETA —    │  │ 3. HABILIDADES ~20W —  │  │ 4. COMPILADOR DE LEIS —  │
  │    Hadamard-Syndrome     │  │    Dendritic-Cone-     │  │    Typed-EGraph-MDL      │
  │    + SDM-RAM (H-P5)      │  │    Kaczmarz (H2-9)      │  │    (H-P8)                │
  │ • Fatos discretos exatos │  │ • Circuitos paramétri- │  │ • Wake: Levin truncado   │
  │ • WHT (O(N log N)) +     │  │   cos V_b ψ(U_b^T x̃)   │  │   π_θ emite 1 macro →    │
  │   Min-Sum BP (L1/regs)   │  │   p/ generalização em  │  │   N tokens AST/JSON/SI   │
  │ • H·ĉ ≡ 0 → payload v_m  │  │   entradas OOD inéditas│  │ • Sleep: Saturação E-    │
  │   ou ABSTAIN (0% aluc.)  │  │ • Cone rígido α_b +    │  │   Graph + promoção       │
  │ • Escrita O(1) (0 VRAM)  │  │   3-Fator Oja+Kaczmarz │  │   ΔMDL < −τ (sem BP!)    │
  └──────────────┬───────────┘  │   (0 .backward(), η=0  │  └─────────────┬────────────┘
                 │              │    após consolidação)  │                │
                 │              └───────────┬────────────┘                │
                 │ Payload factual v_m      │ Resíduo algorítmico Δy      │ AST expandida
                 └──────────────────────────┼────► (+) ◄──────────────────┘
                                                   │
                                                   ▼
                                Saída Verificada / Estado Atualizado
```

### 4.1 Papel Complementar dos Quatro Pilares na Arquitetura Unificada

1. **`SU2-Chunk` (`H-P2`) — Fluxo Contextual Contínuo em $O(T)$:** Mantém o estado contextual não-abeliano ($SO(4)$) em L2/SRAM sem crescimento quadrático de KV-cache, produzindo o vetor congelado $x_t$ que alimenta simultaneamente os três subsistemas abaixo.
2. **`Hadamard-Syndrome + SDM-RAM` (`H-P5`) vs. `Dendritic-Cone-Kaczmarz` (`H2-9`) — Divisão Ortogonal Fatos vs. Habilidades:**
   - **`H-P5` cuida de *fatos discretos* (memória associativa exata):** Quando uma consulta exige recuperar um valor específico arbitrário (`key -> value`, APIs, constantes, documentos) com certificado algébrico $H\hat{c}\equiv 0 \pmod 2$ e `0%` de alucinação OOD (`ABSTAIN` garantido), o `SDM-RAM` entrega o *payload* em $O(1)$ sem retreino. Como visto no baseline `static_lookup_knn_hp5` da Seção 3.4, *lookup* discreto estático atinge apenas **`56,0%`** (`24,0%` em `1-NN`) quando precisa **computar uma nova regra algorítmica** sobre entradas inéditas.
   - **`H2-9` cuida de *habilidades algorítmicas paramétricas*:** Quando uma sessão a `~20W` exige aprender um novo **operador funcional contínuo** (como rotação dependente de norma, composição polinomial ou mapeamento estrutural não-linear) que generalize em entradas nunca vistas, `Dendritic-Cone-Kaczmarz` recruta um ramo leve sob demanda, ajusta $(U_{b^*}, V_{b^*})$ localmente sem `.backward()` nem fita de ativações, e congela o cone calibrado ($\tau_{b^*}$) mantendo **`100,0%` de retenção** e **`94,17%` de generalização *held-out*** em `seed=202702` (`+38,17 pp` acima do lookup `H-P5`; `89,67%–94,67%` nas 6 sementes `202700..202705`).
3. **`Typed-EGraph-MDL` (`H-P8`) — Consolidação Simbólica *Wake-Sleep*:** Onde há semântica formal verificável (código tipado, SymPy, JSON/SI), o *e-graph* promove abstrações recorrentes ($\Delta\text{MDL} < -\tau$) para a biblioteca $\mathcal{L}_{t+1}$ e substitui dezenas de passos neurais por 1 macro-token exato.

### 4.2 Fronteiras Honestas Remanescentes (Por Que F1 e F2 Continuam Abertas)

O resultado **`1/9`** da Rodada 2 (`0/3` em F1, `0/3` em F2, `1/3` em F3) estabelece com rigor onde os limites físicos e informacionais permanecem invencíveis por truques puramente algorítmicos no silício de 2026:

1. **Fronteira 1 (Por que nenhum algoritmo venceu Shannon + CMOS Tensor Core em `batch=1`):**
   Em GPUs CMOS atuais (`T4`/`L4`/`A100`), a memória HBM/DRAM está fisicamente separada dos registradores (`5–20 pJ/bit`), enquanto a linguagem natural em `100M+` tokens únicos possui entropia lexical incompressível que não cabe em `16–80 KiB` de "DNA procedural" por camada (`T34b`). Tentar sintetizar pesos $O(d^2)$ em tempo de execução satura a ALU/SFU pior que ler pesos `Q4`/`Q8` em streaming (`H2-3`); tentar fatorar em micro-blocos $16\times 32$ ou $32\times 32$ na Shared Memory deixa $>95\%$ dos SMs ociosos em `batch=1` ou quebra na parede de `~12 μs/kernel` (`H2-1`, `H2-2`). Essa barreira só cede por **co-design físico de hardware** (SRAM distribuída acoplada às unidades de computação / *processing-in-SRAM* ou computação reversível/adiabática que elimine o custo $C V^2$ de leitura e chaveamento) ou mantendo a entropia factual fora dos pesos (`H-P5`).
2. **Fronteira 2 (Por que pensamento silencioso em linguagem aberta sem oráculo continua sem solução):**
   A falsificação empírica de `H2-6` (`IB-Latent-Jacobi`) junto das mortes de `H2-4` (`SB-Latent`) e `H2-5` (`Galerkin-Think`) demonstra um obstáculo fundamental: **em linguagem aberta sem oráculo nem busca discreta, métodos determinísticos contínuos colapsam bifurcações multimodais na média modal ($0{,}5 A + 0{,}5 B$)**, e proxies variacionais puramente não-supervisionados ($\tilde{\sigma}_j + \lambda\delta_j^{\text{jac}}$) não conseguem distinguir de forma confiável a incerteza epistêmica de uma bifurcação real da variância residual de um *span* acoplado determinístico (`coupled_s0_delta_p90 > fork_slot0_delta_med` em toda a varredura de `beta_ib`). Até que existam cabeças multimodais explicitamente amostradas/verificadas (ex. *speculative/energy-based multi-path* com verificação de baixo custo) ou verificadores parciais aprendidos que não degradem como `T24`/`T51`, o raciocínio em linguagem aberta sem oráculo permanece dependente do *backbone* autorregressivo (acelerado apenas onde há estrutura verificável via `H-P8` ou especulação exata `MTP K=2`).
3. **Fronteira 3 (Condição de contorno do `Dendritic-Cone-Kaczmarz`):**
   Embora validado em CPU em `6/6` sementes (`202700..202705`) com `100.0%` de retenção e `89,67%–94,67%` de generalização *held-out* (`94,17%` em `seed=202702`) em `5` habilidades sequenciais sem `.backward()`, o `H2-9` atua sobre uma **representação de tronco congelada ($W_0$)** com cones angulares disjuntos em espaço de entrada $d=64$. Sua validade em redes profundas reais (`Lumina-2-9B` / `65M`) sob dezenas de tarefas sobrepostas no mesmo subespaço semântico permanece estritamente condicionada aos *kill-switches* de GPU da Seção 3.5 (`> 5,0 pp` de queda após 10 tarefas ou latência de despacho esparso `> 50 μs/tok`).
