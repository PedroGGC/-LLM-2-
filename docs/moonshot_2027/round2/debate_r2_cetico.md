# Dossiê Moonshot 2027 — Rodada 2: Agente Físico Cético (Feynman / Shannon)

> *"For a successful technology, reality must take precedence over public relations, for Nature cannot be fooled."* — Richard P. Feynman  
> **Papel:** Auditoria implacável e não-ancorada de primeiros princípios sobre todas as 9 hipóteses (`H2-1` a `H2-9`) de `docs/moonshot_2027/round2/debate_r2_polimata.md` e revisão dos critérios de `SPEC.md` contra `ORIGINAL_REQUEST.md`.  
> **Base Empírica Obrigatória:** `VALIDATION.md` (até Onda 8 / Runtime v1.1 em `31/12/2026`), `docs/PRINCIPIA_LUMINA_THEORIES.md`, `docs/moonshot_2027/PRINCIPIA_IMPOSSIBLE.md` e `docs/moonshot_2027/debate_round2_cetico.md`.  
> **Resultado da Rodada 2:** **7 `MORTO`** (`H2-1`, `H2-2`, `H2-3`, `H2-4`, `H2-5`, `H2-7`, `H2-8`) com Registro Formal de Falsificação · **2 `SOBREVIVENTE`** (`H2-6` $\to$ **`IB-Latent-Jacobi`**, `H2-9` $\to$ **`Dendritic-Cone-Kaczmarz`**) após amputação cirúrgica explícita do que era antifísico. *(Nota: a Fronteira 1 encerra com `0/3` sobreviventes — toda proposta de "DNA em SRAM" de dezenas de KB para substituir matrizes densas em `100M+` tokens no regime `batch=1` colidiu simultaneamente com a parede de Shannon e a física de ocupação de SMs/Tensor Cores.)*

---

## 0. Régua Físico-Informacional e de Silício da Rodada 2

Nenhuma hipótese recebe voto de confiança por elegância algébrica. Todas são julgadas pelas mesmas leis já pagas em silício real no repositório:

1. **Física Real do Silício (`sm_75` T4 / `sm_80` A100 / `sm_89` L4):**
   - **Parede de Micro-Kernel (`~12 μs/kernel`, Onda 8 H1):** Na `T4` (`d=512`), `~220` micro-kernels/token consumiram `~2,65 ms` de `2,76 ms` (`~96%`), mascarando qualquer economia de L2. Qualquer mecanismo multi-etapa que não funda tudo em `1` kernel ou lance sincronizações entre SMs morre nessa parede.
   - **Assimetria Tensor Core vs. SIMT ALU/SFU:** Tensor Cores entregam `65–312 TFLOP/s` (`mma.m16n8k16` requer $M \ge 16$ para ocupação plena), contra `8–19 TOP/s` em SIMT ALU/SFU (`10–30×` menos) e `<5%` de eficiência em `gather/scatter` ou síntese elementwise $O(d^2)$ em `batch=1`.
   - **Sub-Ocupação Extrema de SMs em `batch=1`:** Em `T4` (`40` SMs), `L4` (`58` SMs) e `A100` (`108` SMs), dobrar um vetor $x \in \mathbb{R}^{1024}$ em uma única matriz `32×32` (`4` tiles `16×16`) dentro de Shared Memory ocupa **1 SM** e deixa **>95% dos SMs ociosos**!
   - **Tráfego Real de DRAM vs. Computação:** Ler 32 bits da DRAM/HBM custa `5–20 pJ/bit` (`160–640 pJ`) vs. `0,2 pJ` por FMA `FP16`. Além disso, em inferência autorregressiva real, o cabeçote vocabular `lm_head` ($V = 50.257$) e leituras $M\times$ do `KV-cache` dominam rapidamente qualquer ganho marginal de backbone.
2. **Teoria da Informação, Estabilidade Numérica & Semântica:**
   - **Parede de Capacidade de Shannon (`T34b Haar-FFN`, Onda 7B):** Um modelo de `100M+` tokens únicos em `FineWeb-Edu` (`V=50.257`) carrega centenas de megabytes de entropia lexical/factual incompressível. Substituir matrizes densas `W_FFN` por `16–80 KiB` de "DNA procedural" por camada (`30×–60×` compressão) pode parecer competitivo em `<10M` tokens e desaba em `100M+` tokens (`T34b`: `+9,9% FW_PPL`; `T7 Morpho-Cheby`: `+24,3%`; `T20 DEQ`: `+35,2%`).
   - **Fenômeno de Gibbs & Média Modal sem Oráculo:** Expandir raciocínio lógico/aberto com bifurcações discretas em poucos polinômios globais (Gibbs) ou fluxos determinísticos médios ($0{,}5 A + 0{,}5 B$) destrói modos válidos discretos.
   - **Invariantes de Plasticidade Local (`~20W`):** Sem *backprop* global (`loss.backward()` multi-camada proibido), regras que dependem de inversos locais dessincronizados ($g_l \neq f_l^{-1}$), DFA cego em profundidade ($L \ge 3$), colisão de roteamento ou ausência de normalização (`Titans` / `T42 CTAL` não-SPD) colapsam ou esquecem.
3. **Cemitério Científico Inviolável (`VALIDATION.md` + Rodada 1):**
   - Proibido disfarçar `H-P1`..`H-P10` ou `MPOLinear` (`T8`, `6,38×` lento), `ABSC` (`5,15×` lento), `Haar-FFN` (`T34b`), `K-FFT` (`T37`, `109×` lento), `Morpho-Cheby` (`T7`), `BPMQ` (`H3`, `0,275×`), `Denoise-CoT` (`T24`), `<think>` Quenching / `Watt-Maxwell` (`T51`, `-35 pp`), `VOI-Tree` (`T22`), `T42 CTAL` (`0,17×`), `T6 SlowAstrocyticMLP` (`+0,36 BPB`), ou explosão `Titans`.

---

## 1. Tabela Sumária de Vereditos (`H2-1` a `H2-9`)

| ID | Hipótese | Fronteira | Veredito | Lei / Gargalo Fatal (ou Brecha Depurada) |
|---|---|---|---|---|
| **H2-1** | `Clifford-Cayley DNA` | F1: DNA SRAM | **MORTO** | Bug algébrico ($L(g)^2 = L(g^2) \in L(Cl_{4,0})$); `M=1` por grupo desperdiça `93,75%` do `mma.m16n8k16`; mistura global prende `1` SM ou bate em `12 μs/kernel`; versão compartilhada vira `T7 Monarch`/`T8 MPO` com parede de Shannon (`16 KiB`) |
| **H2-2** | `IFS-TensorCore` | F1: DNA SRAM | **MORTO** | Disfarce de Kronecker/MPO 2-fatores (`vec(LXR^T) = (R⊗L)vec(X)`, família `T8`/`ABSC`); em `batch=1`, 1 matriz `32×32` ocupa `1` SM (`>95%` SMs mortos) ou exige sync cross-SM (`12 μs`); `34 KiB` (`60×` comp.) viola Shannon em `100M+` tok |
| **H2-3** | `SIREN-Tile` | F1: DNA SRAM | **MORTO** | **Kill-Switch F1-A:** $H + \alpha H^{\odot 2}$ obriga materializar $O(d^2)$ elementos em ALU/SFU por token apenas para multiplicar por 1 vetor $x$ em `batch=1`; base espectral suave viola capacidade de Shannon para `V=50K` |
| **H2-4** | `SB-Latent` | F2: Pensamento | **MORTO** | **Média modal sem oráculo:** ODE $\sigma_k=0$ em $K\le 3$ colapsa bifurcações ($0{,}5A + 0{,}5B$ inválido); SDE $K\gg 3$ viola latência/DRAM; atenção cruzada de $M=16$ slots amplifica tráfego de `KV-cache` em $M\cdot K\times$ (`48×`!) |
| **H2-5** | `Galerkin-Think` | F2: Pensamento | **MORTO** | **Fenômeno de Gibbs:** $M \le 8$ polinômios globais de Legendre oscilam $O(1)$ em quebras/desvios lógicos abruptos; Picard $K=1\text{–}2$ não converge em Transformer não-contractive; $Q=16$ amplifica `KV-cache` em `16K×` |
| **H2-6** | `IB-Jacobi-CoT` | F2: Pensamento | **SOBREVIVENTE** *(depurado $\to$ **`IB-Latent-Jacobi`**)* | **Amputa** `lm_head` $B\cdot L_c\cdot V$ por iteração, `JSD` em 50K classes e Jacobi no backbone inteiro ($B\times$ KV); **mantém** Jacobi em cabeça latente $d_{\text{ib}} \ll d$ (`<15%` params), portão de convergência no latente ($\delta_j \le \tau_{\text{lat}}$) e verificação/emissão `lm_head` única em paralelo |
| **H2-7** | `Stiefel-Oja-Skill` | F3: Plasticidade | **MORTO** | **Desalinhamento DFA** em profundidade ($B_l e_{\text{out}}$ com $\cos \le 0$); **exaustão permanente de capacidade** em $K = d/r$ tarefas ($I_d - P_{\text{old}} \to 0$); $P_{\text{old}}$ custa $O(d^2)$ + inversão Woodbury $2r\times 2r$ por passo; $M_l$ único sem isolamento |
| **H2-8** | `Lyapunov-TargetProp` | F3: Plasticidade | **MORTO** | **Dessincronização do inverso $g_l \neq f_l^{-1}$** sob plasticidade contínua (e $f_l^{-1}$ nem existe em `ReLU`/retangular); recalibração interna viola `~20W`; dobra/triplica tráfego DRAM ($W_l, V_l, P_l, \Omega_l$); rigidez diagonal em $W_l$ compartilhado não impede esquecimento |
| **H2-9** | `Dendritic-QR-Modular` | F3: Plasticidade | **SOBREVIVENTE** *(depurado $\to$ **`Dendritic-Cone-Kaczmarz`**)* | **Amputa** DFA cego multi-camada e roteamento cosseno suave sem limiar; **mantém** banco residual local de 1 estágio com **portão de cone angular rígido** ($\alpha_b=0$ fora do cone), ramos consolidados estritamente congelados ($\eta=0$), **3-Fator Oja normalizado** ($U_b$) + **Kaczmarz normalizado** ($V_b$) |

---

## 2. Registros Formais de Falsificação (`MORTO` — 7 Hipóteses)

### Falsificação 1: `H2-1` (`Clifford-Cayley DNA`) — **VEREDITO: `MORTO`**
1. **Colapso Matemático da Transformação "Quadrática" ($L(g)^2 = L(g^2)$):**
   - A proposta afirma escapar da subálgebra linear $16$-D via $K = \lambda I_{16} + L(g) + \frac{1}{2} L(g)^2$, alegando acoplar produtos de grau 2 e 4. Contudo, $L: Cl_{4,0} \to \mathbb{R}^{16\times 16}$ é um **homomorfismo de álgebra associativa** ($L(a)L(b) = L(ab)$ e $I_{16} = L(1)$). Portanto:
     $$\lambda I_{16} + L(g) + \frac{1}{2} L(g)^2 \equiv L\!\left(\lambda + g + \frac{1}{2} g^2\right) = L(\tilde{g})$$
     A matriz resultante permanece **identicamente presa** no mesmo subespaço linear $16$-dimensional dentro de $\mathbb{R}^{16\times 16}$ (`93,75%` dos $256$ graus de liberdade são zero no complemento ortogonal!), desperdiçando multiplicações $16\times 16$ em SRAM para recomputar um elemento do próprio $Cl_{4,0}$.
2. **Desperdício de Tensor Core `M=1` e Ocupação de SMs em `batch=1`:**
   - Dobrando $x \in \mathbb{R}^{512}$ em $X \in \mathbb{R}^{16 \times 32}$, cada coluna $j \in \{1,\dots,32\}$ é multiplicada por uma matriz *diferente* $K^{(2)}(j)$. Logo, não há GEMM `16×16 × 16×32`: há $32$ GEMVs independentes `16×16 × 16×1` (`M=1`), deixando **`15/16 = 93,75%` das linhas de `mma.m16n8k16` ociosas** (ou exigindo aritmética SIMT). Se o termo de acoplamento $\sum_j A_{i,j} (\dots)$ rodar no mesmo kernel para evitar `12 μs/kernel`, todo o bloco $512$-D fica preso em **1 único SM** (`>97%` dos SMs da `A100`/`L4`/`T4` ociosos!). Se $K$ fosse compartilhado entre os $j$, a camada colapsaria exatamente para uma fatoração Kronecker/Monarch (`T8 MPOLinear` / `T7 MonarchLinear`), onde restringir um bloco `16×16` (`512` bytes) a `16` escalares economiza bytes irrelevantes sacrificando `16×` de posto útil.
3. **Parede de Shannon em `100M+` Tokens:**
   - `16 KiB` de DNA por camada (`32×` de compressão) é insuficiente para a entropia lexical/factual de `FineWeb-Edu` (`V=50.257`), reencenando o falso positivo `<10M` tokens de **`T34b Haar-FFN`** e **`T7 Morpho-Cheby`** (`+24,3% FW_PPL`). Em `d=512`, `Lumina-Q4` lê `512×512` da DRAM em `<1 μs` (`179 GB/s`), já abaixo da parede de `12 μs/kernel`.

---

### Falsificação 2: `H2-2` (`IFS-TensorCore`) — **VEREDITO: `MORTO`**
1. **Disfarce Algébrico de Kronecker / MPO (`T8` & `ABSC`):**
   - Cada ramo bilinear $H_b^{(1)} = L_{1,b} X R_{1,b}^\top$ satisfaz identicamente $\text{vec}(L X R^\top) = (R \otimes L)\,\text{vec}(X)$. Ou seja, cada estágio é literalmente uma soma de produtos de Kronecker de 2 fatores — a exata família estrutural de **`T8 MPOLinear`** (`6,38×` lento) e **`ABSC`** (`5,15×` lento) — apenas separada por uma não-linearidade ponto-a-ponto $\phi_{\text{act}}$.
2. **Sub-Ocupação Catastrófica de SMs em `batch=1` (`1/108` SMs!):**
   - Para $d=1024$, $X \in \mathbb{R}^{32\times 32}$ é **uma única matriz `32×32`** (`4` tiles `16×16`). Se todo o ciclo $L_1 X R_1^\top \to \phi_{\text{act}} \to L_2 Z R_2^\top$ ficar em Shared Memory de 1 bloco para evitar a parede de `12 μs/kernel`, **apenas 1 SM executa enquanto `39/40` (`T4`), `57/58` (`L4`) ou `107/108` (`A100`) ficam 100% ociosos**! Se distribuir $b=1\dots B$ ($B=4$) por múltiplos SMs, precisa de sincronização/redução em memória global antes do estágio 2 — batendo na parede de `12 μs/kernel` e deixando ainda `>92%` dos SMs ociosos.
3. **Parede de Shannon (`60×` Compressão):**
   - `34 KiB` para substituir `2.048 KiB` (`1024×1024`) em `100M+` tokens repete o colapso de capacidade de **`T34b`** / **`T7`**.

---

### Falsificação 3: `H2-3` (`SIREN-Tile`) — **VEREDITO: `MORTO`**
1. **Armadilha Fatal de Silício (`Kill-Switch F1-A` — Síntese Elementwise $O(d^2)$ em `batch=1`):**
   - A própria hipótese admite que sem o termo quadrático $\alpha (H_{u,v} \odot H_{u,v})$, o operador $U_u \text{diag}(\gamma) V_v^\top x$ seria apenas um SVD/LoRA de posto $r$ (`O(dr)`). Para obter posto $O(r^2)$, ela **obriga** materializar todos os $d_{\text{out}} \times d_{\text{in}}$ elementos de $H_{u,v}$ e computar $H_{u,v} + \alpha H_{u,v}^{\odot 2}$ em ALU/SFU apenas para contrair contra **1 único vetor $x \in \mathbb{R}^d$** em `batch=1`!
   - Para uma FFN `4096×11008`, isso exige sintetizar **45 milhões de elementos** por camada em ALU/registradores (`~135M` FMAs escalares em SRAM) por token, contra `55–130 μs` de streaming direto de **`Lumina-Q4`** na `T4` (`151–179 GB/s`, Onda 8 H3) — onde os pesos já chegam prontos para GEMV em paralelo em todos os SMs!
2. **Parede de Shannon de INRs Suaves:**
   - Coordenadas espectrais de baixa dimensão ($r=16$) geram campos suaves no espaço de índices $(i,j)$, incapazes de codificar mapeamentos arbitrários de alta entropia entre `50.257` tokens em `100M+` tokens sem colidir em `FW_PPL`.

> **Conclusão Estrutural da Fronteira 1 (`0/3` Sobreviventes):** A premissa de substituir matrizes densas `W_FFN` por geradores procedurais de dezenas de KB em SRAM para `batch=1` em GPUs CMOS (`sm_75`/`sm_80`/`sm_89`) encontra uma **barreira física dupla**: (i) se materializa $O(d^2)$ entradas (`H2-3`), satura ALU/SRAM pior que `Lumina-Q4`; se opera em matrizes dobradas `16×32`/`32×32` (`H2-1`/`H2-2`), deixa `>95%` dos SMs ociosos em `batch=1` ou quebra em `12 μs/kernel`; e (ii) comprimindo `30×–60×` cai abaixo do teto de Shannon em `100M+` tokens (`T34b`). A saída física genuína para a ociosidade de Tensor Cores em `batch=1` **não** é encolher pesos abaixo da entropia da língua, e sim: **(a) elevar o batch efetivo por passada de DRAM via múltiplos conceitos em paralelo (`H2-6` depurado na F2)**, **(b) descarregar entropia factual em `Hadamard-Syndrome + SDM-RAM` (`H-P5`)**, e **(c) usar codificação entrópica sem perda (`T27 ANS`) / L2-resident sandwich (`Onda 8 H1`)**.

---

### Falsificação 4: `H2-4` (`SB-Latent`) — **VEREDITO: `MORTO`**
1. **Colapso de Média Modal em Bifurcações sem Oráculo (`Kill-Switch F2-B`):**
   - A perda de Flow Matching $\mathbb{E}[\|v_\theta(Z_t, t \mid H_x) - (Z^* - Z_0)\|^2]$ aprende exatamente a esperança condicional $\mathbb{E}[Z^* - Z_0 \mid Z_t, H_x]$. Quando uma pergunta aberta ou raciocínio possui duas continuações válidas e estruturalmente incompatíveis $A$ e $B$ (probabilidade $50\% / 50\%$), a trajetória ODE determinística ($\sigma_k=0$, $K\le 3$) converge para a **média modal borrada** $z_M^{(K)} \approx 0{,}5 A + 0{,}5 B$ — um ponto fora da variedade semântica que corrompe toda a emissão subsequente! Usar modo estocástico ($\sigma_k > 0$) com apenas $K \le 3$ passos de Euler-Maruyama introduz erro de discretização massivo; elevar $K$ para `20–50` destrói a economia de DRAM e colide com `12 μs/kernel`.
2. **Amplificação Destrutiva de KV-Cache (`Kill-Switch F2-A`):**
   - Passar $M=16$ vetores latentes simultaneamente através do backbone inteiro com atenção cruzada sobre $\text{KV}_x$ durante $K=3$ passos lê o `KV-cache` completo **$M \cdot K = 48\times$** por bloco! Em contextos médios/longos ($T_x = 16\text{K–}32\text{K}$), a banda de `KV-cache` já rivaliza com a banda de pesos, anulando a amortização de DRAM em `batch=1`.
3. **Alucinação Silenciosa sem Portão de Incerteza:**
   - Sem verificador discreto nem teste de convergência por posição, `SB-Latent` emite blocos inteiros com base em $z_m^{(K)}$ já misturado (agravando a falha de **`T24 Denoise-CoT`**, `AUC 0,663`).

---

### Falsificação 5: `H2-5` (`Galerkin-Think`) — **VEREDITO: `MORTO`**
1. **Fenômeno de Gibbs em Raciocínio Discreto/Lógico:**
   - Expandir a trajetória contínua $z(\tau) = \sum_{m=0}^{M-1} c_m P_m(\tau)$ em apenas $M \le 8$ polinômios globais de Legendre exige que $z(\tau)$ seja $C^\infty$ analítica em $\tau \in [-1, 1]$. Raciocínio aberto (desvios condicionais *"mas espera..."*, mudança de hipótese após detectar contradição, enumeração de casos distintos) contém **descontinuidades de salto e quinas $C^0$**. Pelo **Fenômeno de Gibbs**, projetar um salto lógico em $M=8$ polinômios globais gera oscilações espúrias de amplitude $O(1)$ ($\sim 9\%$ de *overshoot* que não zera!) contaminando toda a trajetória $[ -1, 1 ]$ simultaneamente.
2. **Não-Convergência de Picard em $K=1\text{–}2$ & Amplificação de `KV-Cache` ($16 K\times$):**
   - A atualização $C^{\text{new}} = C_0 + J(G F(C^{(0)}))$ é um único passo de iteração de Picard sobre a ODE acoplada $\partial_\tau z = f_\theta(z; \text{KV}_x)$. Para um Transformer multi-camada não-contractive ($\|J_{\text{spec}} \nabla_z f_\theta\| > 1$), 1–2 passos de Picard **não convergem** ao ponto fixo, e rodar $Q=16$ pontos de quadratura por todas as camadas amplifica as leituras de `KV-cache` em $16 K\times$ (`Kill-Switch F2-A`).

---

### Falsificação 6: `H2-7` (`Stiefel-Oja-Skill`) — **VEREDITO: `MORTO`**
1. **Desalinhamento DFA em Redes Profundas Não-Lineares:**
   - Projetar o erro da saída diretamente por uma matriz fixa aleatória $e_l = B_l e_{\text{out}}$ falha sempre que múltiplas camadas não-lineares compõem operadores ($f_L \circ \dots \circ f_1$): em tarefas algorítmicas multi-etapa, o ângulo entre $B_l e_{\text{out}}$ e o sinal útil da camada intermediária cai para $\ge 90^\circ$ ($\cos \le 0$), paralisando o aprendizado nas camadas fundas.
2. **Exaustão Dimensional Permanente do Núcleo Nulo ($K \le d/r$):**
   - Como todas as habilidades compartilham um único bloco $(U_l, M_l)$ e cada habilidade bloqueia $r$ dimensões via $P_{\text{old}, l}$, após apenas $K = d/r$ habilidades ($128/16 = 8$), $I_d - P_{\text{old}, l} \equiv \mathbf{0}$ e a rede **congela permanentemente** (incapaz de aprender a 9ª habilidade!).
3. **Custo Anti-Silício $O(d^2)$ + Inversão Matricial por Passo + Sobrescrita de $M_l$:**
   - Armazenar $P_{\text{old}, l} \in \mathbb{R}^{d\times d}$ consome $O(d^2)$ bytes por camada; a retração de Cayley por Woodbury exige resolver um sistema denso $2r \times 2r$ (`32×32`, SIMT serial/LU) em **cada atualização**; e $M_l \in \mathbb{R}^{r\times r}$ continua único e desprotegido entre habilidades, sofrendo interferência quando os subespaços de entrada não são estritamente ortogonais.

---

### Falsificação 7: `H2-8` (`Lyapunov-TargetProp`) — **VEREDITO: `MORTO`**
1. **Dessincronização do Inverso Local ($g_l \neq f_l^{-1}$) sob Plasticidade Contínua:**
   - A identidade do DTP $\hat{h}_{l-1} = h_{l-1} - g_l(h_l) + g_l(\hat{h}_l)$ só aponta na direção de descida quando $g_l \approx f_l^{-1}$ localmente na trajetória atual. Em plasticidade contínua rápida (adquirindo Skill B após Skill A), $W_l$ muda a cada passo enquanto $g_l$ aponta para o inverso obsoleto de $W_l$ anterior — e em camadas com `ReLU`/compressão retangular ($d_{\text{out}} \neq d_{\text{in}}$), $f_l^{-1}$ **sequer existe**! Recalibrar $g_l$ com dezenas de passos extras $\mathcal{L}_{\text{inv}, l}$ por amostra viola o orçamento contínuo de $\sim 20\text{ W}$ e esbarra em `12 μs/kernel`.
2. **Multiplicação de Tráfego DRAM ($3\text{–}4\times$ Matrizes por Camada) & Esquecimento em $W_l$ Compartilhado:**
   - Manter $W_l$, o inverso $V_l$, o fator SPD $R_l$ ($P_l = R_l^\top R_l + \epsilon I$) e a rigidez $\Omega_l$ multiplica por $3\text{–}4\times$ o tráfego de pesos/estado por camada em DRAM. Além disso, modificar diretamente um $W_l$ monolítico compartilhado apenas com penalidade diagonal $\Omega_l$ falha em proteger circuitos antigos quando as novas entradas ativam os mesmos canais (`<90%` de retenção sem replay).

---

## 3. Depuração Cirúrgica dos 2 Sobreviventes (`SOBREVIVENTE`)

As duas hipóteses sobreviventes **não** passam intactas como escritas por `debate_r2_polimata.md`: cada uma tinha falhas físicas reais (`lm_head` $50\text{K}$ + $B\times$ KV em `H2-6`; DFA profundo + colisão de roteamento em `H2-9`) que foram **amputadas cirurgicamente** abaixo para revelar o núcleo matematicamente fechado e testável em CPU/GPU.

---

### Sobrevivente 1: `H2-6` $\to$ **Núcleo Depurado: `IB-Latent-Jacobi`** (Fronteira 2 — Pensamento Silencioso em Linguagem Aberta)

#### 3.1.1 O Que Foi Amputado vs. Brecha Físico-Informacional
- **Amputação 1 (Morte do `lm_head` $B\cdot L_c\cdot V$ e `JSD` sobre 50K classes por passo):** Calcular $32 \times 50.257$ logits e `exp/log` em $k=1,2$ destruiria banda DRAM e SFU. A convergência de Jacobi agora é medida **exclusivamente no espaço latente comprimido** $\tilde{z}_b \in \mathbb{R}^{d_{\text{ib}}}$ ($O(B d_{\text{ib}})$ flops em registradores); `lm_head` roda **1 única vez** sobre os $b^*$ conceitos aceitos.
- **Amputação 2 (Morte do Jacobi $K=2$ no Backbone Completo $B\times$ KV):** Para não multiplicar leituras de `KV-cache` longo por $2B\times$, a relaxação bidirecional de Jacobi ($K=2$) ocorre em uma **cabeça latente leve residente em L2** ($L_{\text{lat}} \le 2$ blocos, $d_{\text{ib}} \le d/4$, $\le 15\%$ dos parâmetros do backbone, atendendo apenas a $u_t = W_{\text{ctx}} h_t$ e entre os $B$ slots), e o backbone só processa em lote (`batch = b*`) na etapa de emissão/avanço!
- **Brecha Que Sobrevive:** Transforma `batch=1` em `batch=b*` no passo de emissão/verificação (**amortizando DRAM do backbone por `b* ×`**), não precisa de oráculo formal (`Typed-EGraph-MDL`), e **evita média modal em bifurcações**: quando há dois caminhos válidos $A$ e $B$ equiprováveis no slot $j$, o resíduo de Jacobi $\delta_j$ permanece acima de $\tau_{\text{lat}}$, fazendo o portão contíguo recuar automaticamente para $b^* \to 1$ antes do ponto de bifurcação (zero `T51` Quenching, zero borrão $0{,}5A+0{,}5B$ de `H2-4`)!

#### 3.1.2 Equações Fechadas Exatas (`scratch/moonshot_toys_r2/toy_r2_h26_ib_jacobi.py`)
Seja $h_t \in \mathbb{R}^d$ o estado de saída do backbone causal no passo $t$, $B \in \{4, 8\}$ o tamanho do bloco conceitual, $d_{\text{ib}} \le d/4$ a dimensão do gargalo informacional e $\epsilon = 10^{-6}$:

1. **Codificação Variacional no Gargalo Informacional (por slot $b \in \{1,\dots,B\}$):**
   $$[\mu_b^{(0)};\; \log \sigma_b] = W_{\text{enc}} \text{RMSNorm}(h_t) + e_b \in \mathbb{R}^{2 d_{\text{ib}}}, \qquad \tilde{z}_b^{(0)} = \begin{cases} \mu_b^{(0)} + \sigma_b \odot \varepsilon_b,\; \varepsilon_b \sim \mathcal{N}(0, I) & \text{(treino)} \\ \mu_b^{(0)} & \text{(eval)} \end{cases}$$
2. **Relaxação Paralela de Jacobi ($K = 2$ passos, Atenção Bidirecional Intra-Bloco em $d_{\text{ib}}$):**
   Com contexto comprimido $u_t = W_{\text{ctx}} h_t \in \mathbb{R}^{d_{\text{ib}}}$ e $\tilde{Z}^{(k)} = [\tilde{z}_1^{(k)}, \dots, \tilde{z}_B^{(k)}] \in \mathbb{R}^{B \times d_{\text{ib}}}$:
   $$\tilde{Z}^{(k+1)} = \text{LN}\!\Big(\tilde{Z}^{(k)} + \text{Attn}_{\text{bi}}\big(\tilde{Z}^{(k)}, u_t\big) + \text{FFN}_{\text{ib}}\big(\tilde{Z}^{(k)}\big)\Big), \qquad k \in \{0, 1\}$$
   *(Nota: $\tilde{Z}^{(k)}$ tem tamanho $B \times d_{\text{ib}}$ minúsculo; ambos os passos $k=0,1$ cabem inteiramente em registradores/L2.)*
3. **Objetivo Aberto de Treino (Zero Oráculo Formal):**
   $$\mathcal{L}_{\text{IB}} = \sum_{b=1}^{B} \mathcal{L}_{\text{NLL}}\big(W_{\text{emit}} \tilde{z}_b^{(2)},\; Y_{t+b}\big) + \beta_{\text{ib}} \sum_{b=1}^{B} D_{\text{KL}}\!\big(\mathcal{N}(\mu_b^{(0)}, \text{diag}(\sigma_b^2)) \,\|\, \mathcal{N}(0, I)\big) + \lambda_{\text{fp}} \sum_{b=1}^{B} \big\|\tilde{z}_b^{(2)} - \text{sg}(\tilde{z}_b^{(1)})\big\|_2^2$$
4. **Portão Contíguo de Aceitação no Latente & Chamada Única ao `lm_head`:**
   $$\delta_j = \frac{\|\tilde{z}_j^{(2)} - \tilde{z}_j^{(1)}\|_2}{\|\tilde{z}_j^{(1)}\|_2 + \epsilon}, \qquad b^* = \max\!\Big(\{1\} \cup \big\{b \in \{1,\dots,B\} : \forall j \le b,\; \delta_j \le \tau_{\text{lat}}\big\}\Big)$$
   Emite-se em paralelo apenas o prefixo aceito $\hat{Y}_{t+1:t+b^*} = \text{arg\,max}\big(W_{\text{emit}} \tilde{Z}_{1:b^*}^{(2)}\big)$ (**1 única invocação de `lm_head`** apenas nos $b^*$ aceitos, `0` chamadas em $k < K$), e o backbone avança `b*` posições em lote (`batch = b*`, amortizando leituras DRAM de pesos do backbone).

#### 3.1.3 Baselines Honestos & Critérios Quantitativos de Falsificação em CPU (para `SPEC.md`)
- **Script:** `scratch/moonshot_toys_r2/toy_r2_h26_ib_jacobi.py`
- **Tarefa Aberta (Zero Oráculo Formal):** Geração/continuação sequencial mista contendo: (i) **blocos estruturados acoplados bidirecionalmente** (padrões gramaticais/latentes onde tokens futuros $t+2 \dots t+B$ dependem entre si, simulando continuações naturais coesas) e (ii) **bifurcações multimodais genuínas** (forks onde duas continuações válidas $A$ e $B$ têm probabilidade $\sim 50\%/50\%$ dado $h_t$, onde qualquer média modal ou rascunho não-convergido produz transição inválida).
- **Baselines Honestos:**
  1. `autoregressive_1step` (`concepts_per_pass = 1.0`, mesmo backbone causal).
  2. `parallel_k0_no_relax` (emissão direta sem relaxação bidirecional $K=0$, análogo a `MTP` raso).
  3. `ungated_all_b` (emite sempre todos os $B$ conceitos sem portão $\delta_j \le \tau_{\text{lat}}$, testando colapso em bifurcações).
- **Critérios Exatos de Falsificação (`assert` em CPU):**
  - `nan_count == 0`, determinístico, runtime $< 120\text{s}$.
  - **Anti-contrabando de DRAM:** `latent_head_params / backbone_params <= 0.15` e `lm_head_calls_per_step == 1` (proibido rodar `lm_head` em $k < K$).
  - **Amortização real:** `concepts_per_backbone_pass >= 2.0` e razão de custo efetivo DRAM $\ge 1{,}6\times$ melhor que `autoregressive_1step`.
  - **Qualidade em linguagem aberta + bifurcações:** Acurácia/validade geral dentro de $\le 2{,}0\text{ pp}$ de `autoregressive_1step`, superando `parallel_k0_no_relax` por $\ge +10\text{ pp}$ nos blocos acoplados e superando `ungated_all_b` por $\ge +10\text{ pp}$ nas bifurcações multimodais.

#### 3.1.4 Primeiro Experimento Real em GPU (`L4` / `A100`) & Kill-Switch
- **Setup:** Acoplar `IB-Latent-Jacobi` ($B=4$, $d_{\text{ib}}=256$, `2` blocos bidirecionais leves) sobre o `Lumina-2-9B v2.0` (`Q8_0`/`BF16`) ou modelo `65M` `FineWeb-Edu`, medindo em prosa aberta (`FineWeb-Edu` + `WikiText-103` + `IFEval`) via NVML: `tok/s`, `mJ/tok`, `EDP`, `concepts_per_backbone_pass` e `FW_PPL`, comparado contra `MTP OFF` e **`MTP K=2`** (`40,75 tok/s`, `2,50× EDP` no `Lumina-2-9B`).
- **Kill-Switch em GPU:** Se em texto natural aberto (`FineWeb-Edu`) a aceitação média $b^*$ cair para `< 1,35` (anulando o custo do passo extra de Jacobi + verificação frente ao `MTP K=2`) **OU** se `FW_PPL` degradar `> +2,0%` vs `MTP OFF`, **matar** a emissão multi-conceito em prosa aberta e restringir o módulo apenas a gerador de rascunho especulativo com verificação exata.

---

### Sobrevivente 2: `H2-9` $\to$ **Núcleo Depurado: `Dendritic-Cone-Kaczmarz`** (Fronteira 3 — Plasticidade de Habilidades a ~20W)

#### 3.2.1 O Que Foi Amputado vs. Brecha Físico-Informacional
- **Amputação 1 (Morte do DFA Cego Multi-Camada $e_l = B_l (y^* - \hat{y})$):** Descartar matrizes aleatórias de feedback através de pilhas não-lineares profundas ($L \ge 3$), que sofrem desalinhamento direcional ($\cos \le 0$). O banco dendrítico opera sobre a representação congelada do tronco (estágio local único ou acoplado por alvo residual local direto $e_{\text{res}} = y^* - \hat{y}$), com **zero grafo de autograd e zero `loss.backward()`**.
- **Amputação 2 (Morte do Roteamento Cosseno Suave sem Limiar):** Substituir $\alpha_b(x)$ suave (que vaza ativação do ramo novo $b_2$ sobre entradas da habilidade antiga $b_1$) por um **portão de cone angular com limiar estrito $\tau_b$** ($\alpha_b(x) \equiv 0$ fora do cone!) + congelamento absoluto ($\eta = 0$) dos ramos consolidados.
- **Amputação 3 (Correção da Cegueira de Variância do Oja Puro):** Normalizar a entrada (`RMSNorm`) e modular o passo de Oja pelo resíduo local (3º fator), usando expansão não-linear dual sobre $U_b^\top \tilde{x}$ para que Kaczmarz em $V_b$ aprenda mapas não-lineares gerais sem precisar de gradientes passando por $V_b^\top$.
- **Brecha Que Sobrevive:** Ao contrário de `Hadamard-Syndrome` (`H-P5`, que só devolve vetores estáticos `key -> value` e falha em entradas OOD contínuas), cada ramo dendrítico $b$ aprende um **micro-circuito não-linear paramétrico** $V_b \psi(U_b^\top \tilde{x})$ (`~8,5 KiB`) capaz de generalizar em **entradas inéditas** da nova habilidade algorítmica, sem explosão de norma (`Titans`), sem estagnação (`T42 CTAL`) e sem limite dimensional rígido $K \le d/r$ (`H2-7`).

#### 3.2.2 Equações Fechadas Exatas (`scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py`)
Dada entrada $x \in \mathbb{R}^d$ (representação congelada do tronco) e tronco base congelado $W_0 \in \mathbb{R}^{d_{\text{out}} \times d}$:

1. **Portão de Cone Angular & Saída Somática Esparsa:**
   Para cada ramo $b \in \{1, \dots, B_{\text{active}}\}$ com protótipo unitário $k_b \in \mathbb{S}^{d-1}$ e abertura $\tau_b \in (0, 1)$, $\hat{x} = \frac{x}{\|x\|_2 + \epsilon}$:
   $$\alpha_b(x) = \text{clip}\!\left(\frac{\cos(\hat{x}, k_b) - \tau_b}{1 - \tau_b},\; 0,\; 1\right), \qquad \hat{y}(x) = W_0 x + \sum_{b=1}^{B_{\text{active}}} \alpha_b(x) \, V_b \, \psi\big(U_b^\top \text{RMSNorm}(x)\big)$$
   onde o mapa não-linear local do ramo (dimensão $3r$, com $U_b \in \mathbb{R}^{d\times r}, V_b \in \mathbb{R}^{d_{\text{out}}\times 3r}$) é:
   $$\psi(z) = \big[\text{ReLU}(z);\; \text{ReLU}(-z);\; \tanh(z) \odot \tanh(z)\big] \in \mathbb{R}^{3r}$$
   *(Garante não-linearidade par e ímpar no subespaço de Oja sem exigir `autograd` para dentro de $U_b$!)*
2. **Recrutamento Não-Destrutivo por Resíduo:**
   Todos os ramos consolidados $b \in \mathcal{B}_{\text{frozen}}$ têm taxa de aprendizado **identicamente zero**. Quando o erro residual $e_{\text{res}}(x) = y^* - \hat{y}(x)$ excede $\tau_{\text{new}}$ sem ramo plástico ativo no cone, recruta-se um novo ramo livre $b^*$ inicializado com $k_{b^*} \leftarrow \hat{x}$, $U_{b^*}$ ortonormal ($U_{b^*}^\top U_{b^*} = I_r$) e $V_{b^*} \leftarrow \mathbf{0}$ (perturbação inicial zero nas tarefas antigas!).
3. **Atualização Estritamente Local 3-Fator Oja + Kaczmarz Normalizado (`requires_grad=False`):**
   Com $\tilde{x} = \text{RMSNorm}(x)$, $z = U_{b^*}^\top \tilde{x} \in \mathbb{R}^r$, fator modulador $m(e_{\text{res}}) = \frac{\|e_{\text{res}}\|_2}{\|e_{\text{res}}\|_2 + c_0} \in [0, 1)$:
   $$U_{b^*} \leftarrow U_{b^*} + \eta_U \, m(e_{\text{res}}) \, \big(\tilde{x} z^\top - U_{b^*} (z z^\top)\big)$$
   $$V_{b^*} \leftarrow \text{FrobCap}_{\rho_{\max}}\!\left(V_{b^*} + \eta_V \, \frac{\alpha_{b^*}(x)\, e_{\text{res}}(x)\, \psi(z)^\top}{\epsilon_k + \|\alpha_{b^*}(x)\psi(z)\|_2^2}\right)$$
   onde $\text{FrobCap}_{\rho_{\max}}(M) = M \cdot \min\big(1, \frac{\rho_{\max}}{\|M\|_F + \epsilon}\big)$ e $k_{b^*} \leftarrow \text{normalize}\big((1 - \eta_k) k_{b^*} + \eta_k \hat{x}\big)$.
4. **Calibração Anti-Colisão na Consolidação ($\mathcal{B}_{\text{frozen}}$):**
   Ao fechar a sessão da habilidade $s$, o limiar do cone é travado estritamente acima da similaridade máxima com protótipos congelados anteriores e ajustado à borda do suporte observado da habilidade $s$:
   $$\tau_{b^*} = \max\!\Big(\tau_{\min},\; \min_{x \in \mathcal{S}_s}\cos(\hat{x}, k_{b^*}) - \delta_{\text{margin}},\; \max_{b' \in \mathcal{B}_{\text{frozen}}} \cos(k_{b'}, k_{b^*}) + \delta_{\text{sep}}\Big)$$
   e $b^*$ entra permanentemente em $\mathcal{B}_{\text{frozen}}$.

#### 3.2.3 Baselines Honestos & Critérios Quantitativos de Falsificação em CPU (para `SPEC.md`)
- **Script:** `scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py`
- **Tarefa Algorítmica Sequencial (Generalização em Entradas Inéditas, Não-Lookup):** Aprender sequencialmente **$S \ge 4$ habilidades algorítmicas não-lineares distintas** (ex.: rotação não-linear, mapa quadrático modular, função lógica XOR/limiar contínuo, permutação + distorção trigonométrica), avaliando sempre em **conjunto de teste estritamente *held-out* nunca visto no treino**.
- **Baselines Honestos:**
  1. `sgd_global_backprop_no_replay` (MLP com `AdamW` + `loss.backward()` sequencial sem replay — mede esquecimento catastrófico).
  2. `unnormalized_hebbian_delta` (sem normalização Kaczmarz nem `FrobCap`/Oja — mede explosão de norma tipo `Titans` em $5\times$ passos).
  3. `static_lookup_knn_hp5` (memória associativa estática de chaves-valor sem circuito paramétrico $V_b \psi(U_b^\top \tilde{x})$ — prova incapacidade de generalizar regras algorítmicas em entradas OOD inéditas).
- **Critérios Exatos de Falsificação (`assert` em CPU):**
  - `nan_count == 0`, determinístico, runtime $< 120\text{s}$.
  - **Zero *backprop* global:** `assert` explícito de que todos os parâmetros plásticos têm `requires_grad == False` e nenhuma chamada a `.backward()` ocorre no candidato.
  - **Estabilidade de norma ($5\times$ passos contínuos):** $\max \|U_b\|_2 \le 1{,}25$ e $\max \|V_b\|_F \le \rho_{\max} + 10^{-5}$ sob $5\times$ mais passos de atualização contínua.
  - **Aquisição + Retenção + Generalização Algorítmica:** Após treinar sequencialmente todas as $\ge 4$ habilidades: retenção média nas habilidades anteriores **$\ge 90\%$** (superando `sgd_global_backprop_no_replay` por $\ge +40\text{ pp}$), acurácia/desempenho médio em entradas **inéditas** de teste **$\ge 85\%$** (superando `static_lookup_knn_hp5` por $\ge +25\text{ pp}$), e vazamento de colisão de roteamento em tarefas antigas $< 2\%$.

#### 3.2.4 Primeiro Experimento Real em GPU (`L4` / `A100`) & Kill-Switch
- **Setup:** Anexar um banco dendrítico (`B=32` ramos, $r=16$, `~17 KiB`/ramo) no topo da representação congelada de um checkpoint `Lumina-2-9B` / `65M`, treinando sequencialmente `>= 4` habilidades algorítmicas/estruturais (transformações de unidades SI, normalização de schema JSON, regras sintáticas Python, operadores modulares) sem `autograd` global dentro do orçamento de `~20W` (atualização online em `L4`/`CPU-pinned`).
- **Kill-Switch em GPU:** Se após $10$ habilidades consecutivas a colisão de cones causar queda **`> 5,0 pp`** nas habilidades anteriores congeladas **OU** se o despacho esparso de ramos em `batch=1` exceder **`50 μs/tok`** na `L4` (ou ficar `> 10 pp` abaixo de um oráculo LoRA treinado com backprop por tarefa), **matar** o roteamento dinâmico por cone contínuo e restringir os ramos dendríticos a adaptadores endereçados explicitamente por domínio.

---

## 4. Atualizações Obrigatórias em `SPEC.md` (Para o Orquestrador)

Para alinhar `orchestrator_r1/SPEC.md` com esta auditoria antes da implementação de Euler (`scratch/moonshot_toys_r2/`):
1. **Registrar `0/3` sobreviventes na Fronteira 1** (`H2-1`, `H2-2`, `H2-3` arquivados como `MORTO`) e bloquear qualquer script R2 para F1; consolidar apenas **2 scripts finais**:
   - `scratch/moonshot_toys_r2/toy_r2_h26_ib_jacobi.py` (`H2-6` depurado: `IB-Latent-Jacobi`)
   - `scratch/moonshot_toys_r2/toy_r2_h29_dendritic_kaczmarz.py` (`H2-9` depurado: `Dendritic-Cone-Kaczmarz`)
2. **Incluir os novos *asserts* anti-trapaça em `SPEC.md` §4.2:**
   - Para `IB-Latent-Jacobi`: `latent_head_params / backbone_params <= 0.15`, `lm_head_calls_per_step == 1` (zero `lm_head` em $k<K$), `concepts_per_backbone_pass >= 2.0`, gap vs autorregressivo $\le 2{,}0\text{ pp}$, ganho $\ge +10\text{ pp}$ vs `parallel_k0_no_relax` e vs `ungated_all_b`.
   - Para `Dendritic-Cone-Kaczmarz`: `requires_grad == False` (zero `.backward()`), teste explícito de estabilidade de norma em $5\times$ passos ($\|U_b\|_2 \le 1{,}25$, $\|V_b\|_F \le \rho_{\max}$), retenção $\ge 90\%$ ($\ge +40\text{ pp}$ vs SGD sem replay), generalização OOD $\ge 85\%$ ($\ge +25\text{ pp}$ vs lookup estático `H-P5`/`kNN`), e vazamento de roteamento $< 2\%$.
