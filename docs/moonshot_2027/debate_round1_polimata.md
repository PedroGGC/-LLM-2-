# Dossiê Moonshot 2027 — Rodada 1: Agente Polímata (Newton / Tesla / Gödel)

> **Papel:** Gerador de hipóteses radicais de primeiros princípios (Física Estatística, Biologia Molecular, Teoria Algorítmica da Informação, Álgebra/Topologia, Teoria de Códigos e Dinâmica Não-Linear).  
> **Restrição de Cemitério Científico:** Auditoria integral de `VALIDATION.md` (até Onda 8 / Runtime v1.1 em `31/12/2026`) e `docs/PRINCIPIA_LUMINA_THEORIES.md` (Ondas 1–7B). Nenhuma hipótese ressuscitada sem diagnóstico exato da causa raiz física/matemática da falha anterior e ruptura matemática genuína.  
> **Alvo de Ruptura — Os 5 Axiomas Atuais da IA:**  
> - **(a)** Pesos estáticos trafegados a cada token da DRAM (HBM) para SRAM  
> - **(b)** Atenção por produto escalar $QK^\top$ ($O(T^2)$ ou gargalos ingênuos $O(Td^2)$ de estado linear)  
> - **(c)** Armazenamento estatístico de petabytes de correlações em vez de compressão em leis/programas executáveis compactos  
> - **(d)** Geração linear sequencial de 1 token por passo  
> - **(e)** Separação rígida entre treino e inferência (vs. adaptação local contínua em regime $\sim 20\text{ W}$)

---

## Matriz de Cobertura (10 Hipóteses × 5 Axiomas × 6 Domínios)

| ID | Nome | Domínio Científico Primário | Axiomas Atacados | Relação Crítica com o Cemitério Científico |
|---|---|---|---|---|
| **H-P1** | **`SRF-Fold` (Motor Simplético-Reversível de Dobramento Hamiltoniano)** | Termodinâmica da Computação + Dobramento Proteico | **(a), (d), (e)** | Supera `T31 RevNet-L8`, `T1 Morpho-ODE` e `T51 Watt-Maxwell` via aritmética modular simplética exata + EqProp |
| **H-P2** | **`Lohe-SU(2)` (Sincronização Não-Abeliana de Gauge em $\mathbb{S}^3$)** | Dinâmica Não-Linear (Modelo de Lohe) + Hopfield Denso | **(b), (d)** | Resolve `T15 Koopman`, `T48 Diff-CKDA`, `T12 Welch-DAM`, `T13 ECC-State` e $\mathbb{C}^{d\times d}$ |
| **H-P3** | **`Sheaf-Hodge` (Consenso por Coomologia de Feixes Celulares)** | Topologia Algébrica (Feixes Celulares & Decomposição de Hodge) | **(b), (d)** | Resolve `T16 Poincaré` e `T24 Denoise-CoT` sem distorção hiperbólica |
| **H-P4** | **`Trop-Compile` (Circuitos Poliédricos Tropicais Max-Plus)** | Álgebra Tropical ($\mathbb{R}_{\max}$) & Geometria de Newton | **(a), (c)** | Evita `T8 MPOLinear`, `T37 K-FFT`, `T34b Haar-FFN` e `H3 BPMQ` |
| **H-P5** | **`AG-Syndrome` (Memória Associativa por Síndromes Algébrico-Geométricas / Polares)** | Teoria de Códigos (Goppa AG, Códigos Polares, LDPC Min-Sum) | **(a), (b), (c), (e)** | Rompe a parede `rank(S)≤D` que matou `T13 ECC-State` e `T12 Welch-DAM` |
| **H-P6** | **`CRN-Toehold` (Roteamento Catalítico por Reação Química & Deslocamento de Fita)** | Biologia Molecular (CRNs & DNA Strand Displacement) | **(a), (b), (e)** | Evita `T6 SlowAstrocyticMLP` (esparsidade pós-FFN falsa) via bilinearidade nativa $|\text{supp}|\le 4$ |
| **H-P7** | **`MERA-RG` (Fluxo de Renormalização Multi-Escala em Ponto Fixo)** | Física de Matéria Condensada (RG de Wilson & MERA de Vidal) | **(a), (b)** | Corrige a destruição da agulha de `T9 FMM-Mixer` e o gargalo sequencial de `T8 MPOLinear` |
| **H-P8** | **`Levin-EGraph` (Compilador de Leis MDL via Busca Universal de Levin & E-Graphs)** | Teoria Algorítmica da Informação (Kolmogorov/Solomonoff/Levin) | **(c), (d), (e)** | Vai além de `T19 MDL-Macro LZ78` e `T22 VOI-Tree` com saturação semântica verificada |
| **H-P9** | **`Lax-Soliton` (Memória Isospectral de Toda-Lax & Dispersão Paralela)** | PDEs Integráveis (Rede de Toda, Pares de Lax, Sólitons) | **(b), (d)** | Substitui decaimento dissipativo de `T48 Diff-CKDA` e linearidade de `T15 Koopman` |
| **H-P10** | **`ZX-Rewrite-Net` (Diagramas Frobenius-ZX Reescrevíveis com Plasticidade Preditiva)** | Álgebra Categórica (ZX-Calculus / Frobenius) + Predictive Coding | **(a), (c), (e)** | Evita `ABSC` Butterfly e `T8 MPOLinear` reduzindo treewidth *antes* de lançar kernels |

---

## H-P1 — `SRF-Fold`: Motor Simplético-Reversível de Dobramento Hamiltoniano-Jarzynski

### 1. Nome e Origem Interdisciplinar
- **Nome:** `SRF-Fold` (*Symplectic-Reversible Folding Inference & Continual Equilibrium Propagation*).
- **Origem:** Mecânica estatística de não-equilíbrio e termodinâmica da computação (Princípio de Landauer $k_B T \ln 2$, computação reversível de Bennett/Fredkin, integradores simpléticos de Störmer-Verlet, **Igualdade de Jarzynski** $\langle e^{-\beta W}\rangle = e^{-\beta \Delta F}$ e modelos termodinâmicos como Extropic/TSU) cruzados com a **Teoria do Funil de Dobramento Proteico** (*Folding Funnel* & princípio de frustração mínima de Bryngelson-Onuchic-Wolynes, resolução do paradoxo de Levinthal) e **Continual Equilibrium Propagation** (Scellier & Bengio; Ernoult et al.).

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos/ativações:** Elimina o armazenamento da fita de ativações (*activation tape*) para adaptação e mantém um único operador hamiltoniano compacto em SRAM iterado simpléticamente.
- **(d) Geração 1-token-por-passo:** Em vez de gerar sequencialmente 1 token por passagem, uma janela inteira de $B$ tokens é inicializada em alta entropia (estado desenovelado) e relaxa simultaneamente pelo funil hamiltoniano até a conformação nativa (solução conjunta).
- **(e) Separação rígida treino/inferência ($\sim 20\text{ W}$):** A mesma trajetória física (sem *backprop* separado nem transporte não-local de pesos) produz atualizações locais exatas por diferença entre fase livre e fase guiada (*nudged*).

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Espaço de Estados e Layout de Memória (Bit-Exact Modular):**  
  Dividimos o estado da janela de $B$ posições em coordenadas canônicas discretizadas em aritmética inteira modular (ponto fixo sem *drift* de ponto flutuante) residentes em SRAM:
  $$(q, p) \in \mathbb{Z}_{2^b}^{B \times d} \times \mathbb{Z}_{2^b}^{B \times d}, \quad b \in \{12, 16\}$$
  Um funil de energia condicionado ao contexto $x$ é parametrizado por um potencial de interação local de baixa frustração $U_\theta(q; x)$ (inspirado em modelos Go de contato esparso):
  $$H_\theta(q, p; x) = \frac{1}{2}\sum_{i=1}^B \|p_i\|_2^2 + U_\theta(q; x), \qquad U_\theta(q; x) = \sum_{(i,j)\in \mathcal{E}} \phi_\theta(q_i, q_j) + \sum_{i=1}^B \psi_\theta(q_i; x)$$
- **Dinâmica Simplética Reversível (Störmer-Verlet Discreto / Coupling Bijectivo):**  
  Em $K$ passos de dobramento ($k = 0,\dots,K-1$), cada transição é exatamente inversível bit-a-bit por construção modular (determinante Jacobiano $|\det J| = 1$, preservando volume no espaço de fases pelo Teorema de Liouville):
  $$p_{k+1/2} = \left(p_k - \text{round}\big(\tfrac{\Delta t}{2} \nabla_q U_\theta(q_k; x)\big)\right) \bmod 2^b$$
  $$q_{k+1} = \left(q_k + \text{round}\big(\Delta t \, p_{k+1/2}\big)\right) \bmod 2^b$$
  $$p_{k+1} = \left(p_{k+1/2} - \text{round}\big(\tfrac{\Delta t}{2} \nabla_q U_\theta(q_{k+1}; x)\big)\right) \bmod 2^b$$
  Para convergir ao fundo do funil durante inferência sem apagar informação irreversivelmente durante o cálculo intermediário, o momento $p$ é trocado ao final com um *banho térmico auxiliar* (registrador de ancilla estilo Bennett) apenas nos passos de resfriamento controlado.
- **Critério de Parada por Trabalho de Não-Equilíbrio (Jarzynski) e Aprendizado Local:**  
  Mede-se o trabalho acumulado ao longo dos últimos $m$ passos, $W_k = \sum_{j=k-m}^k (U_\theta(q_{j+1}) - U_\theta(q_j))$. Quando a razão de flutuação de Crooks/Jarzynski estabiliza ($\hat{\Delta F} \approx -\beta^{-1}\ln \langle e^{-\beta W}\rangle$ com variância $< \epsilon$), o "dobramento" terminou. Na adaptação local contínua ($\sim 20\text{ W}$), aplica-se uma pequena perturbação de alvo $\beta \mathcal{L}(q_K, y^*)$ na extremidade e reverte-se o integrador modular no tempo para calcular o gradiente local estritamente pela diferença das derivadas locais do potencial:
  $$\Delta \theta_{ij} \propto -\frac{1}{\beta}\left[\frac{\partial U_\theta}{\partial \theta_{ij}}\Big|_{(q^{\text{nudged}})} - \frac{\partial U_\theta}{\partial \theta_{ij}}\Big|_{(q^{\text{free}})}\right]$$
  **Zero fita de ativações salva em DRAM** durante a adaptação.

### 4. Por que NÃO Repete o Cemitério Científico
- **`T31 RevNet-L8` (Grupo B):** Usava aritmética `FP16/BF16` que sofre *irreversibilidade numérica* por arredondamento quando o número de camadas cresce e dependia de backpropagation padrão global; `SRF-Fold` usa **aritmética modular inteira $\bmod 2^b$** (inversibilidade bit-exata garantida para qualquer $K$) e aprende localmente via EqProp sem *backprop* separado.
- **`T1 Morpho-ODE L=16` (Grupo C — descartado):** Perdeu qualidade (`2,4739` vs `2,4051` BPB) e explodiu VRAM porque integradores ODE não-simpléticos em ponto flutuante não preservam estrutura Hamiltoniana nem reversibilidade, dissipando ou explodindo norma.
- **`T51 Watt-Maxwell` & `<think>` Quenching (Grupo C — descartado, `-35 pp` em MATH-500):** Aplicava corte ad-hoc de tokens baseado em entropia superficial de logits (`B=96`), abortando cadeias simbólicas antes da resolução. Aqui o critério de Jarzynski mede estabilização da energia livre do estado conformacional conjunto, não truncamento cego de tokens sequenciais.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) A operação `mod 2^b` introduz descontinuidades em serra (*wrap-around cliffs*) caso o estado sature a faixa dinâmica, quebrando a suavidade da estimativa de gradiente de EqProp; (2) Em GPUs CMOS digitais atuais (sem hardware adiabático/reversível de recuperação de carga como TSUs da Extropic ou CMOS ressonante), executar $K$ passos sequenciais de Verlet economiza memória de ativações na adaptação, mas **não economiza energia de chaveamento de transistores na inferência** frente a um passe direto $K=1$, podendo piorar o EDP em `batch=1` se $K > 4$.

---

## H-P2 — `Lohe-SU(2)`: Sincronização Não-Abeliana de Gauge em $\mathbb{S}^3$ com Harmônicos Densos

### 1. Nome e Origem Interdisciplinar
- **Nome:** `Lohe-SU(2)` (*Non-Abelian Lohe-Kuramoto Gauge Synchronization with Higher-Order Harmonic Associative Memory*).
- **Origem:** Dinâmica não-linear coletiva — **Modelo Matricial de Lohe / Kuramoto Não-Abeliano em $SU(2) \cong \mathbb{S}^3$** (M. A. Lohe, *Non-Abelian Kuramoto Models*, 2009; Ha, Ko & Ryoo, sincronização em grupos de Lie compactos) unido à ponte recente entre **Osciladores de Kuramoto e Memórias Associativas Densas / Hopfield Contínuo** via acoplamentos harmônicos de ordem superior (2º e 4º harmônicos que quebram o limite linear de capacidade).

### 2. Axiomas Atacados
- **(b) Atenção por produto escalar $QK^\top$:** Substitui a matriz $O(T^2)$ por sincronização diferencial em grupo de Lie compacto não-abeliano de custo $O(T \cdot d)$ com estado de tamanho fixo, mas com estrutura multiplicativa não-comutativa.
- **(d) Geração 1-token-por-passo:** Em modo de acoplamento bidirecional local sobre um bloco de $B$ tokens rascunho, os osciladores sincronizam coletivamente para o atrator mais próximo em um único ciclo de relaxação de fase.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Representação em Quatérnions Unitários ($SU(2) \cong \mathbb{S}^3$):**  
  Cada posição $t$ e cada cabeça $h \in \{1,\dots,H\}$ carrega um estado $U_{t,h} \in SU(2)^{d_s}$ representado explicitamente por $d_s$ quatérnions unitários $q = (w, x, y, z) \in \mathbb{R}^4$ com $\|q\|_2 = 1$ (zero exponencial matricial ou `sin/cos` caros: composição em $SU(2)$ custa apenas **16 FMAs** por quatérnion!).
- **Operador de Ordem Não-Abeliano e Fluxo de Lohe com Harmônico Denso:**  
  Em vez da soma aditiva comutativa de atenção linear ($S_t = S_{t-1} + k_t v_t^\top$), definimos um **parâmetro de ordem de gauge** $Z_{t,h} \in \mathbb{H}^{d_s \times d_v}$ evoluído por transporte paralelo multiplicativo-aditivo e leitura por comutador:
  $$Z_{t,h} = \left(\Lambda_{t,h} \otimes Z_{t-1,h}\right) + \left(Q_{\text{bind}}(U_{t,h}) \otimes V_{t,h}\right)$$
  onde $\Lambda_{t,h} \in SU(2)^{d_s}$ aplica *transporte não-comutativo dependente do token* ($AB \neq BA$), codificando ordem sintática e composição de grupo finito (e.g., $S_3, A_4 \subset SO(3)$). A dinâmica de recuperação sobre os candidatos de saída $U_i$ segue a equação discreta de **Lohe de 2ª ordem** (preservando a norma na esfera $\mathbb{S}^3$ por transformada de Cayley):
  $$\dot{U}_i = \Omega_i U_i + \frac{\kappa_1}{2}\big(Z U_i^\dagger - U_i Z^\dagger\big)U_i + \frac{\kappa_2}{2}\big((Z U_i^\dagger)^2 - (U_i Z^\dagger)^2\big)U_i$$
  O termo quadrático $\kappa_2$ introduz acoplamento de **4 corpos / 2º harmônico** (análogo à função de energia exponencial/polinomial de Hopfield Denso), criando barreiras de energia nítidas entre memórias armazenadas sem `softmax` global.

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `T15 Koopman` falhou (Grupo C — `~50%` paridade, `~1%` $S_5$):** Um operador linear elevado em $\mathbb{R}^D$ evolui por transformações lineares comutativas ou espectro fixo incapaz de compor permutações não-abelianas arbitrariamente aninhadas sem explosão de dimensão. $SU(2)$ é o menor grupo de Lie compacto não-abeliano, capaz de representar rotações 3D e subgrupos finitos não-comutativos ($S_3$, grupo icosaédrico) com 4 escalares.
- **Por que `T48 Diff-CKDA`, `T12 Welch-DAM`, `T13 ECC-State` e $\mathbb{C}^{d\times d}$ falharam (Grupo C — parede `rank(S)≤D`):** Todos operavam em álgebras **abelianas** ($\mathbb{R}$ ou $\mathbb{C}$ onde $e^{i\theta_1}e^{i\theta_2} = e^{i\theta_2}e^{i\theta_1}$) com acoplamento puramente **bilinear de 1º harmônico**; em $M > D$, o cross-talk linear destrói a recuperação (`5%–17%`). O termo harmônico denso $\kappa_2$ em $\mathbb{S}^3$ cria bacias de atração superlineares, enquanto o transporte $\Lambda_t \in SU(2)$ distingue $(A\text{ depois de }B)$ de $(B\text{ depois de }A)$ mesmo sem posição absoluta.
- **Diferença para `Onda 8 H4` (`action_content_so2` + `Antikythera-Warp`):** H4 usa rotações planas $SO(2)$ (abelianas!), portanto cada plano 2D comuta. `Lohe-SU(2)` eleva a geometria para acoplamento não-comutativo 3D/quaterniônico com dinâmica de atrator de 2ª ordem.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) Embora o 2º harmônico $\kappa_2$ amplie a separação de bacias, a dimensão efetiva do parâmetro de ordem $Z_{t,h}$ em $O(1)$ por passo continua sujeita ao **limite de Shannon por byte**: se $Z_{t,h}$ tiver apenas $D_{\text{bytes}}$ bytes, não pode recuperar sem erro $M \gg D_{\text{bytes}}$ pares chave-valor totalmente aleatórios e não-estruturados (*Overload Recall* puro sem hierarquia); (2) A dinâmica iterativa $\dot{U}_i$ pode cair em estados *quase-vidrados* (*spin-glass* frustrados) quando múltiplos atratores competem em $\mathbb{S}^3$, e o produto não-comutativo $\Lambda_t \cdots \Lambda_1$ não permite *scan* paralelo associativo trivial sem manter matrizes $4\times 4$ (ou quatérnions) na árvore de prefixos (custo $4\times$ maior que $SO(2)$ escalar).

---

## H-P3 — `Sheaf-Hodge`: Consenso por Coomologia de Feixes Celulares e Decomposição de Hodge

### 1. Nome e Origem Interdisciplinar
- **Nome:** `Sheaf-Hodge` (*Cellular Sheaf Cohomology & Hodge-Laplacian Constraint Resolution*).
- **Origem:** Topologia algébrica e geometria diferencial discreta — **Feixes Celulares (*Cellular Sheaves*)**, operador de cobordo $\delta$, **Laplaciano de Feixe** $L_{\mathcal{F}} = \delta^\top \delta$, **Teoria de Hodge Discreta** ($\mathbb{R}^{C^0} \oplus \mathbb{R}^{C^1}$ decompondo sinais em gradientes, rotacionais e formas harmônicas) e **Redes Neurais de Feixe (*Sheaf-MPNN*)** (Hansen & Ghrist; Bodnar et al.).

### 2. Axiomas Atacados
- **(b) Atenção por produto escalar $QK^\top$:** Substitui a mistura densa homogênea $O(T^2)$ por difusão estruturada em complexo celular esparso com mapas de restrição heterofílicos aprendidos.
- **(d) Geração 1-token-por-passo:** Resolve simultaneamente todo o grafo de hipóteses/variáveis/cláusulas (e.g., código, AST, equações, cena visual) projetando o estado no núcleo harmônico $H^0(G; \mathcal{F}) = \ker(L_{\mathcal{F}})$, emitindo o bloco consistente completo.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Estrutura de Feixe Celular em Complexo Esparso:**  
  Dada uma entrada estruturada ou janela de contexto particionada em nós $v \in V$ (tokens-âncora, símbolos, regiões visuais) ligados por arestas semânticas/sintáticas $e=(u,v) \in E$ (grau médio $k \ll |V|$):
  - Cada nó carrega um **talo (*stalk*)** $x_v \in \mathbb{R}^{d_s}$.
  - Cada incidência $(v \unlhd e)$ carrega um **mapa de restrição ortogonal compacto** $\mathcal{F}_{v \unlhd e} \in O(d_s, d_e)$, parametrizado por $r \le 4$ reflexões de Householder ($\mathcal{F} = \prod_{m=1}^r (I - 2 u_m u_m^\top)$) — ocupando apenas $r \cdot d_s$ parâmetros por aresta ativa em vez de matrizes densas $d_s \times d_e$!
- **Difusão de Feixe e Certificado Algébrico de Contradição:**  
  O operador de cobordo $(\delta x)_e = \mathcal{F}_{v \unlhd e} x_v - \mathcal{F}_{u \unlhd e} x_u$ mede o desacordo entre dois nós sob suas respectivas "lentes" relacionais. O sistema evolui por fluxo de calor do Laplaciano de Feixe:
  $$x^{(t+1)} = x^{(t)} - \eta \, L_{\mathcal{F}} x^{(t)} - \eta \, \nabla \Phi(x^{(t)}), \qquad (L_{\mathcal{F}} x)_v = \sum_{e=(u,v)} \mathcal{F}_{v \unlhd e}^\top \big(\mathcal{F}_{v \unlhd e} x_v - \mathcal{F}_{u \unlhd e} x_u\big)$$
  Pelo **Teorema de Hodge Discreto**, existe consenso global coerente se e somente se a projeção na 0-coomologia satisfaz $E_{\text{coh}}(x) = \|L_{\mathcal{F}} x\|_2^2 \to 0$.
  - **Localização Cirúrgica de Alucinação/Erro:** Se um problema possui premissas contraditórias ou um rascunho de código viola uma invariante de tipo, a obstrução topológica impede $E_{\text{coh}} \to 0$ e concentra energia nos ciclos de 1-coomologia $H^1(G; \mathcal{F})$. O decodificador lê exatamente quais arestas $e^*$ têm $\|(\delta x)_{e^*}\|_2 > \tau$ e só revisa esses nós/tokens!

### 4. Por que NÃO Repete o Cemitério Científico
- **`T16 Poincaré` (Grupo C — `76,2%` vs `87,4%` Euclidiano em `d=32`):** Embeddings hiperbólicos tentam forçar *todas* as relações do mundo em uma única variedade de curvatura negativa constante, sofrendo colapso de precisão numérica na borda do disco de Poincaré e falhando em grafos cíclicos ou heterofílicos. `Sheaf-Hodge` mantém **talos localmente euclidianos planos** (sem `acosh`/`tanh` instáveis) e captura hierarquia, ciclos e tradução multimodal diretamente nos mapas de restrição $\mathcal{F}_{v \unlhd e}$.
- **`T24 Denoise-CoT` (Grupo C — `AUC 0,663`, `0%` reparo):** Tentou detectar erros de raciocínio via escalar de incerteza pós-hoc em um Transformer padrão que mistura tudo por atenção uniforme (*oversmoothing*). O Laplaciano de Feixe fornece uma **métrica estrutural exata por aresta** $\|(\delta x)_e\|_2$, isolando *qual* restrição local falhou.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) Construir o complexo celular $(V, E)$ e gerar os mapas de Householder $\mathcal{F}_{v \unlhd e}$ a partir de texto livre não-estruturado exige um preditor de arestas que pode se tornar tão custoso quanto calcular $QK^\top$ se o grafo for denso; (2) Operações de *gather-scatter* sobre grafos irregulares têm péssima localidade de cache e sub-utilizam Tensor Cores em GPU frente a GEMMs densos ou FlashAttention em blocos contíguos.

---

## H-P4 — `Trop-Compile`: Circuitos Poliédricos Tropicais Max-Plus Sem Multiplicadores

### 1. Nome e Origem Interdisciplinar
- **Nome:** `Trop-Compile` (*Max-Plus Tropical Polyhedral Circuits & Newton-Polytope Law Compilation*).
- **Origem:** **Álgebra Tropical / Semianel Max-Plus** $\mathbb{R}_{\max} = (\mathbb{R}\cup\{-\infty\}, \oplus = \max, \odot = +)$, Geometria Tropical (Zhang, Naitzat & Lim, *Tropical Geometry of Deep Neural Networks*, ICML 2018; politopos de Newton de redes `ReLU`) e Teoria de Sistemas Lineares Max-Plus para sistemas a eventos discretos.

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos densos:** Substitui matrizes densas $W \in \mathbb{R}^{d\times h}$ por um banco compacto de faces poliédricas ativas residentes em SRAM e elimina multiplicadores de ponto flutuante em camadas tropicais puras.
- **(c) Armazenamento estatístico petabyte → Leis compactas:** Colapsa sequências de camadas não-lineares em um mapa afim exato *por célula poliédrica*, armazenando apenas os vértices dominantes do politopo de Newton efetivamente visitados pelos dados.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Equivalência Exata com Redes `ReLU` / `ReLU²`:**  
  Toda rede `ReLU` é uma função racional tropical $f(x) = P(x) - Q(x)$, onde $P(x) = \bigoplus_{m} (c_m \odot \bigodot_i x_i^{\odot a_{m,i}}) = \max_m (c_m + \langle a_m, x\rangle)$.
- **Arquitetura Híbrida de 2 Estágios em SRAM (`INT8` Max-Plus + Carta Afim):**  
  1. **Camadas de Sincronização Max-Plus (Zero Multiplicadores):** Em vez de $y = W x$ com FMAs em FP16, um bloco tropical executa produto matriz-vetor no semianel $(\max, +)$:
     $$(W_{\text{trop}} \odot x)_i = \max_{j=1}^d (W_{ij} + x_j)$$
     em **`INT8` / `INT16` puro** (apenas `VADD` + `VMAX` inteiros, **zero multiplicações**, consumo energético $\sim 5\times\text{–}10\times$ menor por operação em silício que FMA FP16!).
  2. **Compilação Dinâmica de Politopo de Newton (*Polyhedral Chart Cache*):** A observação empírica chave é que trajetórias linguísticas/código ocupam uma sub-variedade minúscula dos $O((h)^L)$ ortantes teóricos. Para regiões quentes detectadas pela assinatura de ativação binária $s(x) \in \{0,1\}^{h_{\text{eff}}}$, um sub-bloco inteiro de $L_{\text{sub}}$ camadas colapsa **exatamente (erro zero dentro da célula!)** para uma única lei afim de baixo posto sobre uma espinha compartilhada:
     $$x \in \mathcal{P}_m \implies f_{\text{sub}}(x) = (A_{\text{base}} + U_m V_m^\top) x + b_m, \qquad \text{rank}(U_m V_m^\top) = r \ll d$$
     Onde a seleção da célula $\mathcal{P}_{m^*}$ é ela própria um `argmax` tropical sobre os hiperplanos de suporte do politopo de Newton dual.

### 4. Por que NÃO Repete o Cemitério Científico
- **`H3 BPMQ` (Grupo C — `KILL` definitivo na Onda 8, `0,275×` vs Q4):** `BPMQ` morreu porque desempacotar planos de 1 bit (`uint8` $\to$ 8 sinais) saturava a ALU de inteiros da T4 com `bit-shifts` e máscaras em `35–40 GB/s`. Em `Trop-Compile`, os pesos tropicais são bytes/int16 alinhados diretamente em registradores e usam instruções nativas vetoriais `dp4a`/`VADD`/`VMAX` sem *bit-unpacking*.
- **`T8 MPOLinear` (`6,38×` lento) & `T37 K-FFT-Linear` (`109×` lento) & `T34b Haar-FFN` (perdeu em `100M` tok):** Nenhum deles capturava decomposição poliédrica por partes condicionada à entrada; `Haar-FFN` impôs um filtro fixo de 2 taps que estrangulou capacidade em escala real. `Trop-Compile` modela exatamente a geometria linear por partes da família `ReLU` (como `SL-ReLU2-DEQ` da Onda 8 H1!).
- **Evolução sobre `T10 Trop-Branch` (Grupo B):** `T10` testou apenas um ramo ad-hoc em escala byte (`-0,03 BPB`), sem compilação de cartas poliédricas afins nem aritmética inteira max-plus livre de multiplicadores.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) Na matemática do semianel $(\max, +)$, o gradiente $\frac{\partial}{\partial W_{ij}} \max_k (W_{ik} + x_k)$ é **1-esparso** (só flui pelo índice vencedor $k^*$), causando estagnação severa no pré-treino (*dead tropical units*) a menos que se use suavização LogSumExp ($\text{LSE}_\tau$) com recozimento; (2) Se a diversidade real de linguagem em `FineWeb-Edu` (`100M+` tokens) exigir milhões de regiões poliédricas distintas sem repetição frequente, a *Polyhedral Chart Cache* terá *cache miss* constante e cairá no custo denso.

---

## H-P5 — `AG-Syndrome`: Memória Associativa por Síndromes Algébrico-Geométricas e Códigos Polares

### 1. Nome e Origem Interdisciplinar
- **Nome:** `AG-Syndrome` (*Algebraic-Geometric & Polar Syndrome Associative Memory*).
- **Origem:** Teoria da informação e códigos corretores de erro — **Códigos Algébrico-Geométricos (AG / Goppa)** sobre curvas algébricas sobre corpos finitos $\mathbb{F}_q$ (que superam o limite assintótico de Gilbert-Varshamov), **Códigos Polares** de Arıkan (que atingem a capacidade do canal por polarização com *Successive Cancellation List* — SCL), decodificação iterativa **LDPC Normalized Min-Sum** e **Compressed Sensing** sobre corpos finitos/reais.

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos factuais:** Retira o armazenamento de fatos discretos das matrizes densas $W_{\text{FFN}}$ e o move para grafos esparsos de paridade $H$ + bits congelados compactos que cabem em L2/RAM *pinned*.
- **(b) Atenção $QK^\top$:** Substitui a busca por similaridade de cosseno $O(M \cdot d)$ sobre $M$ fatos por decodificação iterativa $O(\text{nnz}(H))$ de complexidade quase-linear no tamanho do bloco.
- **(c) Petabytes estatísticos → Invariantes algébricos:** Fatos são armazenados como *palavras-código* e *deslocamentos de coset (síndromes)* no limite de Shannon, sem redundância paramétrica.
- **(e) Adaptação contínua local:** Inserir ou corrigir um fato novo exige apenas gravar um novo bit congelado / deslocamento de síndrome local sem retreinar nenhum peso da rede neural!

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Codificação Polar / AG em Grafo de Tanner Esparso:**  
  Projetamos um banco de memória de $M$ fatos discretos (entidades, relações, regras de API/JSON) como pontos em um código polar/AG sistemático de comprimento $N = 2^k$ sobre $\mathbb{F}_q$ ($q = 2^8$ ou $\mathbb{F}_2$ com matriz de verificação de paridade LDPC/AG esparsa $H \in \mathbb{F}_2^{(N-K)\times N}$, grau de vértice constante $d_v \le 4, d_c \le 8$).
  - O vetor oculto contínuo da rede $h_t \in \mathbb{R}^d$ é projetado por uma camada linear pequena para **Log-Likelihood Ratios (LLRs)** suaves por canal:
    $$\ell_i^{(0)} = \log \frac{P(c_i = 0 \mid h_t)}{P(c_i = 1 \mid h_t)} = w_i^\top h_t \in \mathbb{R}^N$$
  - **Recuperação via Min-Sum Belief Propagation (ou Polar SCL):** Em vez de multiplicar $h_t$ por uma matriz de $M$ chaves, executam-se $I \le 5$ iterações de passagem de mensagens no grafo de Tanner esparso de $H$ (apenas somas, sinais e `min` — zero exponenciais!):
    $$m_{c \to v}^{(t)} = \alpha \left(\prod_{v'\in \mathcal{N}(c)\setminus v} \text{sgn}(m_{v'\to c}^{(t-1)})\right) \min_{v'\in \mathcal{N}(c)\setminus v} |m_{v'\to c}^{(t-1)}|$$
  - **Síndrome como Detector de Alucinação ($s = H \hat{c}$):** Se após $I$ iterações a síndrome residual $s = H\hat{c} \neq 0$, o modelo *sabe matematicamente* que a pista de entrada não corresponde a nenhum fato válido ou houve conflito de memória — disparando decodificação por lista (Guruswami-Sudan / SCL com lista $L=4$) ou abstendo-se de alucinar! Os bits recuperados $\hat{u}_{\mathcal{A}}$ indexam diretamente o vetor de valor em RAM (compatível com `T14 SDM-RAM` / `Onda 8 H2 Bank S`, mas com correção algébrica de erro em vez de hash bruto!).

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `T13 ECC-State` e `T12 Welch-DAM` falharam (Grupo C — `5%–17%` recall na Onda 3):** Ambos tentaram sobrepor múltiplos fatos continuamente em uma única matriz densa $S \in \mathbb{R}^{d\times d}$ esperando que uma matriz linear ou códigos de Welch em $\mathbb{R}^d$ separassem os itens. Isso bateu exatamente na **parede algébrica $\text{rank}(S) \le D$**: superposição linear contínua sofre interferência acumulativa proporcional a $\sqrt{M/D}$.
- **A Ruptura de `AG-Syndrome`:** Separa o *cálculo de verossimilhança suave* ($\mathbb{R}^d \to \text{LLRs}$ no espaço contínuo) da *correção combinatória de erro e armazenamento* (feita em grafos de Tanner / canais polarizados discretos sobre $\mathbb{F}_q$ via verificação não-linear de paridade $H\hat{c}=s$). Códigos Polares e AG quebram o limite linear e atingem a **capacidade de Shannon** com probabilidade de erro $O(2^{-\sqrt{N}})$, eliminando o cross-talk linear da matriz $S$.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) O gargalo crítico está na **interface contínuo $\to$ discreto**: se $w_i^\top h_t$ tiver ruído correlacionado entre canais próximos (violando a hipótese de canal sem memória do código Polar/LDPC), a taxa de erro do decodificador colapsa abruptamente (*error floor* ou *trapping sets* em ciclos curtos de $H$); (2) A diferenciação ponta-a-ponta através de `min` e `sgn` do Min-Sum BP exige *Straight-Through Estimators* ou relaxação suave cara, dificultando aprender a projeção $h_t \mapsto \ell^{(0)}$ sem pré-alinhamento supervisionado.

---

## H-P6 — `CRN-Toehold`: Roteamento Catalítico por Reação Química e Deslocamento de Fita

### 1. Nome e Origem Interdisciplinar
- **Nome:** `CRN-Toehold` (*Toehold-Gated Chemical Reaction Networks for Sparse Catalytic Computation*).
- **Origem:** Programação molecular e biologia sintética — **Redes de Reações Químicas Formais (CRNs)** com cinética de ação das massas (*mass-action kinetics*, Turing-universais por Soloveichik, Cook, Winfree & Bruck) e **Deslocamento de Fita de DNA (*DNA Strand Displacement* — DSD)** mediado por *toeholds* (Qian & Winfree), onde uma fita invasora desloca competitivamente um bloqueador expondo sítios catalíticos.

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos estáticos:** Substitui matrizes densas $W$ por um pequeno dicionário estático de estequiometrias esparsas ($|\text{supp}(\nu_r)| \le 4$) residente em SRAM; o estado ativo é um multiconjunto esparso de concentrações de espécies.
- **(b) Atenção global $QK^\top$:** Interações ocorrem apenas quando duas espécies compatíveis colidem localmente na "solução" de trabalho ($x_a x_b > 0$) com *toehold* desbloqueado.
- **(e) Separação treino/inferência ($\sim 20\text{ W}$):** Espécies **autocatalíticas** ($T + A + B \to 2T$) e inibidores competitivos adaptam as taxas efetivas do circuito em tempo real durante a sessão sem gradiente global.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Estado Esparso Conservativo e Regras Bimoleculares:**  
  O estado do modelo consiste em $S$ espécies moleculares conceituais com concentrações não-negativas $x \in \mathbb{R}_{\ge 0}^S$, das quais apenas $k \ll S$ são não-nulas por contexto (armazenadas em SRAM como pares esparsos `(species_id, conc)`).  
  Um conjunto de $R$ reações catalíticas elementares com suporte $\le 4$ define a dinâmica:
  $$E_r + S_a \xrightarrow{k_r} E_r + S_b + \text{W}_r \quad (\text{catálise}), \qquad S_a + B_r \rightleftharpoons C_r \quad (\text{sequestro de toehold})$$
  A evolução em tempo contínuo (ou integração explícita preservadora de positividade / *Patankar-Euler*) obedece à cinética de ação das massas com porta competitiva de *toehold*:
  $$\frac{dx}{dt} = \sum_{r=1}^R \nu_r \, k_r \, x_{E_r} x_{S_a} \cdot \frac{1}{1 + \gamma_r x_{\text{blocker}(r)}}, \qquad \text{sujeito a } C x(t) = C x(0) \text{ (leis de conservação)}$$
- **Propriedade Computacional Crucial:**  
  1. **Zero LayerNorm / Zero Explosão de Norma:** Pela matriz estequiométrica conservativa $C \nu_r = 0$ (conservação de massa/átomos), a norma $\ell_1$ ponderada $\|C x(t)\|_1$ é invariante exata!
  2. **Inibição por Toehold como Controle de Fluxo Semântico:** Um sub-circuito de raciocínio permanece *quimicamente inerte* enquanto `x_blocker > 0`; um único token ou evidência (a fita invasora) desloca o bloqueador ($x_{\text{blocker}} \to 0$), liberando em cascata toda uma via metabólica de inferência sem executar os ramos inertes!

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `T6 SlowAstrocyticMLP` & `Spine+Astrocítico+LB` falharam (Grupo C — `+0,2176` a `+0,36 BPB`):** `SlowAstrocyticMLP` calculava uma **FFN densa inteira** e só aplicava a máscara lenta *depois* (esparsidade simulada, zero economia real de FLOPs, e roteador astrocítico sufocou capacidade). Em `CRN-Toehold`, **não existe FFN densa de base**: apenas reações cujos reagentes estão simultaneamente presentes com concentração $> \epsilon$ e *toehold* desbloqueado entram na lista ativa (custo proporcional ao número de colisões ativas $k_{\text{active}}$, não a $S^2$!).
- **Por que `T1 Morpho-ODE` falhou:** `Morpho-ODE` aplicava matrizes densas em um espaço linear sem leis de conservação nem portas de deslocamento competitivo.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) Em hardware SIMD/SIMT (como GPUs NVIDIA `T4/L4/A100`), indexar concentrações esparsas via `species_id` em reações arbitrárias de suporte $\le 4$ causa **divergência severa de warp, acessos não-coalescentes e contenção atômica** (`atomicAdd` em `dx`), podendo rodar $10\times$ mais devagar em GPU do que um GEMM denso mesmo com $99\%$ menos FLOPs teóricos (mesmo dilema de hardware que atingiu `T8` e `T37` em GPUs atuais); (2) ODEs de ação das massas exibem **rigidez numérica (*stiffness*)** quando taxas $k_r$ diferem por ordens de grandeza, exigindo passos $\Delta t$ minúsculos ou resolvedores implícitos caros.

---

## H-P7 — `MERA-RG`: Fluxo de Renormalização Multi-Escala em Ponto Fixo

### 1. Nome e Origem Interdisciplinar
- **Nome:** `MERA-RG` (*Scale-Invariant Multiscale Entanglement Renormalization Ansatz Flow*).
- **Origem:** Física teórica da matéria condensada e informação quântica — **Grupo de Renormalização (RG)** no espaço real de Kenneth Wilson e o ansatz tensorial **MERA** de Guifre Vidal (disentanglers unitários $u$ + isometrias de granulação grossa $w$ alcançando pontos fixos invariantes de escala com correlações em lei de potência).

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos:** No ponto fixo do Grupo de Renormalização ($s \ge s_0$), **o mesmo par pequeno de tensores $(u^*, w^*)$ é reutilizado em todas as $\log_2 T$ escalas**, cabendo integralmente em SRAM/L2 sem buscar pesos novos por profundidade!
- **(b) Atenção $QK^\top$ ($O(T^2)$):** Substitui o grafo completo $T\times T$ por um **cone de luz causal MERA** de profundidade $O(\log T)$ e largura limitada $O(1)$ por escala, mantendo correlações de longo alcance em lei de potência ($C(\Delta t) \propto \Delta t^{-\Delta}$) sem KV-cache quadrático.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Arquitetura de Camadas Alternadas $(u, w)$:**  
  Dada uma sequência de comprimento $T$ com estados locais $x^{(0)}_1, \dots, x^{(0)}_T \in \mathbb{R}^d$, cada escala $s = 0, \dots, \lceil \log_2 T \rceil - 1$ executa duas operações locais paralelas em blocos contíguos:
  1. **Disentangler Ortogonal $u_s \in O(2d_{\text{sub}})$ (ou blocos Cayley):** Atua em pares deslocados $(2i-1, 2i)$ *antes* do agrupamento para desacoplar correlações sintáticas de curtíssimo alcance e evitar que ruído local polua a escala macroscópica:
     $$(\tilde{x}_{2i-1}, \tilde{x}_{2i}) = u_s(x^{(s)}_{2i-1}, x^{(s)}_{2i})$$
  2. **Isometria de Granulação Grossa $w_s : \mathbb{R}^{2d} \to \mathbb{R}^d$ ($w_s^\top w_s = I_d$):** Mapeia pares adjacentes $(2i, 2i+1)$ para um único estado renormalizado na escala $s+1$:
     $$x^{(s+1)}_i = \phi_{\text{isom}}\big(w_s [\tilde{x}_{2i}; \tilde{x}_{2i+1}]\big)$$
- **Ponto Fixo de RG ($s \ge 2$):**  
  As escalas microscópicas $s=0,1$ aprendem $(u_0, w_0), (u_1, w_1)$ específicos de léxico/morfologia; todas as escalas $s \ge 2$ compartilham **um único par de ponto fixo $(u^*, w^*)$**.  
  Para prever ou consultar na posição $t$, o **cone causal passado** atravessa apenas $O(\log_2 T)$ nós ancestrais e irmãos imediatos (custo $O(\log T)$ por token em inferência, paralelo em blocos durante *prefill*, **zero KV-cache crescendo linearmente com $T$**!).

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `T9 FMM-Mixer` falhou (Grupo C — apagou a agulha `cos=0,075`):** `FMM-Mixer` usava expansão multipolar linear que calculava *médias/momentos de blocos distantes*, diluindo sinais raros (uma única agulha no palheiro) por $1/\text{tamanho do bloco}$. Na MERA, o **disentangler $u$ + projeção isométrica $w^\top w = I$** preserva a norma de operadores relevantes no cone de luz causal: uma informação rara de alta relevância sobrevive intacta até o topo da árvore sem ser diluída por média aritmética.
- **Por que `T8 MPOLinear` (`6,38×` mais lento) e `T34b Haar-FFN` (perdeu em `100M` tok) falharam:** `MPOLinear` fatorava camadas individuais em cadeias 1D sequenciais (forçando múltiplos kernels em série para `batch=1`); `Haar-FFN` usava filtros fixos de 2 taps sem aprendizado nem hierarquia multi-escala. `MERA-RG` contrai em árvore binária rasa $O(\log T)$ com tensores ortogonais aprendidos.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) Impor ortogonalidade/isometria ($u^\top u = I, w^\top w = I$) durante o pré-treino exige parametrização de Cayley $(I - A)(I + A)^{-1}$ ou iterações de Newton-Schulz, adicionando custo por passo de otimização; (2) A árvore binária rígida sofre de **artefatos de fronteira diádica** (*brick-wall problem*: dois tokens adjacentes nos índices $2^k-1$ e $2^k$ só se encontram no nível $k$ da árvore!), exigindo sobreposição de fases ou MERA ternária (3:1) que aumenta o fator de ramificação e a memória de ativação intermediária.

---

## H-P8 — `Levin-EGraph`: Compilador de Leis MDL via Busca Universal de Levin e E-Graphs

### 1. Nome e Origem Interdisciplinar
- **Nome:** `Levin-EGraph` (*Levin-Prioritized Universal Search & Equality-Saturation Law Induction*).
- **Origem:** Teoria algorítmica da informação — **Complexidade de Kolmogorov** $K(x)$, **Indução de Solomonoff** (prior universal $2^{-|p|}$), **Busca Universal de Levin** (escalonamento ótimo minimizando $|p| + \log t(p)$) + **Saturação de Igualdade via E-Graphs** e **Aprendizado de Biblioteca MDL** estilo *DreamCoder* (Ellis et al.).

### 2. Axiomas Atacados
- **(c) Petabytes estatísticos → Leis compactas:** Comprime padrões recorrentes de código, matemática, lógica e planejamento em uma biblioteca crescente de funções/regras tipadas $\mathcal{L}_t$, reduzindo drasticamente a informação mútua armazenada nos pesos neurais.
- **(d) Geração 1-token-por-passo:** Emite uma *referência compacta a uma lei/macro-DAG* e seus argumentos em 1–3 passos neurais; um motor determinístico desdobra dezenas ou centenas de tokens exatos a custo praticamente zero.
- **(e) Adaptação contínua local:** Cada novo domínio resolvido refina a biblioteca $\mathcal{L}_t \to \mathcal{L}_{t+1}$ por anti-unificação simbólica sem alterar os pesos principais do backbone (ou ajustando apenas um pequeno adaptador de política $\pi_\theta$).

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Arquitetura Dual (`Política Neural Compacta` $\pi_\theta$ + `Motor E-Graph MDL` em RAM):**  
  Dada uma tarefa $x$ com especificação ou invariantes parciais $\mathcal{V}_x$ (tipos, assinaturas, casos-teste, conservação física):
  1. **Fase Acordada (*Levin-Prioritized Synthesis*):** Em vez de gerar texto livre `<think>`, a política neural $\pi_\theta(a \mid x, \mathcal{L}_t)$ atribui probabilidades sobre primitivas e táticas de reescrita em um e-graph. A busca de Levin explora programas/provas candidatos $p$ alocando fração de tempo computacional proporcional à penalidade conjunta de descrição e tempo de execução:
     $$\text{Custo}_{\text{Levin}}(p \mid x) = -\log_2 \pi_\theta(p \mid x, \mathcal{L}_t) + \log_2 t_{\text{exec}}(p)$$
     Garantindo que soluções curtas e rápidas recebam orçamento exponencialmente maior.
  2. **Fase de Sono (*E-Graph Anti-Unification Compression*):** As árvores de derivação bem-sucedidas são inseridas em um **e-graph** (que compacta exponencialmente muitas reescritas equivalentes em memória polinomial). Um extrator busca sub-DAGs candidatos $\lambda_{\text{new}}$ que maximizam estritamente a redução do **Comprimento Mínimo de Descrição (MDL)**:
     $$\Delta \text{MDL}(\lambda_{\text{new}}) = |\lambda_{\text{new}}| + \sum_{p \in \mathcal{D}_{\text{solved}}} \Big(|p|_{\mathcal{L}_t \cup \{\lambda_{\text{new}}\}} - |p|_{\mathcal{L}_t}\Big) < 0$$
     Apenas abstrações com $\Delta\text{MDL} < -\tau$ são promovidas à biblioteca $\mathcal{L}_{t+1}$ e destronam tokens repetitivos da rede neural.

### 4. Por que NÃO Repete o Cemitério Científico
- **Evolução radical sobre `T19 MDL-Macro (LZ78)` (Grupo B):** `T19` comprimiu apenas sequências lineares superficiais de IDs BPE (`3,842×` em código) sem equivalência semântica nem verificação; se dois programas eram semanticamente idênticos com nomes de variáveis diferentes ($\alpha$-equivalência) ou ordem comutativa (`a+b` vs `b+a`), `LZ78` tratava como padrões distintos! `Levin-EGraph` opera sobre **classes de equivalência semântica em e-graphs** e verifica executabilidade.
- **Por que `T22 VOI-Tree` falhou (Grupo C — `-10 pp` em `MATH-500`):** `VOI-Tree` fazia *rollouts* caros sobre texto livre não-verificado usando estimativa heurística ruidosa do próprio modelo como oráculo. `Levin-EGraph` usa o verificador formal/e-graph como filtro duro e limita o tempo de busca pela função exata de Levin ($|p|+\log t$).

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) A Complexidade de Kolmogorov $K(x)$ é incomputável em geral, e a **Busca de Levin sofre de constantes ocultas astronômicas** caso a política neural $\pi_\theta$ tenha baixa qualidade em domínios *out-of-distribution*; (2) Crucialmente, linguagem natural aberta, multimodalidade perceptiva e ambiguidade pragmática **não possuem especificações verificáveis nem reescritas exatas em e-graph**: tentar forçar prosa ambígua em MDL de programas joga quase toda a entropia para o termo de "ruído residual" $K(x \mid p)$, devolvendo o problema inteiro à modelagem estatística densa.

---

## H-P9 — `Lax-Soliton`: Memória Isospectral de Toda-Lax e Dispersão Multi-Token

### 1. Nome e Origem Interdisciplinar
- **Nome:** `Lax-Soliton` (*Isospectral Flaschka-Toda Lax Pair Memory & Inverse-Scattering Block Decoding*).
- **Origem:** Física matemática de **sistemas integráveis não-lineares** — **Rede de Toda (*Toda Lattice*)**, **Pares de Lax** $\frac{dL}{dt} = [B, L]$ (Peter Lax, 1968), coordenadas de Flaschka e **Transformada de Espalhamento Inverso (*Inverse Scattering Transform* — IST)** onde sólitons colidem elasticamente conservando infinitos invariantes espectrais e registrando interações como **deslocamentos de fase (*phase shifts*)**.

### 2. Axiomas Atacados
- **(b) Atenção $QK^\top$ ($O(T^2)$):** Substitui atenção quadrática por evolução não-linear sobre uma **matriz tridiagonal de Lax** $L \in \mathbb{R}^{T\times T}$ que ocupa apenas **$O(T)$ memória** (dois vetores: diagonal $b$ e subdiagonal $a > 0$) e conserva exatamente seu espectro ao longo de toda a profundidade!
- **(d) Geração 1-token-por-passo:** A leitura por espalhamento inverso projeta simultaneamente o pacote assintótico de sólitons emergentes em um bloco de $B$ tokens futuros por colisão.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Codificação em Variáveis de Flaschka-Toda:**  
  Um contexto (ou bloco de memória episódica) de $T$ itens injeta estados na matriz simétrica tridiagonal de Lax $L \in \mathbb{R}^{T \times T}$ com entradas vetoriais/por cabeça $b_i \in \mathbb{R}$ (momento/valor local) e $a_i > 0$ (acoplamento exponencial entre posições adjacentes $i, i+1$).
- **Fluxo Isospectral Discreto (Algoritmo QR / Symplectic Toda Step):**  
  Em vez de multiplicar estados por matrizes densas $W$ que misturam e apagam identidades passadas, cada camada evolui $L$ pelo **par de Lax discreto** usando fatoração $L_k = Q_k R_k$ (ou transformada discreta de Hirota-Toda preservadora de positividade):
  $$L_{k+1} = R_k Q_k = Q_k^\top L_k Q_k \iff \frac{dL}{dt} = [B(L), L], \quad B(L) = L_+ - L_-$$
  **Teorema Espectral Fundamental:** Como $L_{k+1}$ é ortogonalmente semelhante a $L_k$, **todos os autovalores $\{\lambda_1,\dots,\lambda_T\}$ (e todas as quantidades conservadas $\text{Tr}(L^m)$) são invariantes exatos** através de profundidade arbitrária!
  - **Computação por Colisão de Sólitons:** Cada autovalor $\lambda_j$ corresponde a um *sóliton* (conceito/entidade) viajando com velocidade $\propto \lambda_j$. Quando dois sólitons se cruzam sob o fluxo QR de Toda, eles **interagem não-linearmente** produzindo um deslocamento de fase determinístico $\Delta \phi_{ij} = \ln\left|\frac{\lambda_i - \lambda_j}{\lambda_i + \lambda_j}\right|$ (codificando composição relacional!), e depois se separam mantendo exatamente suas amplitudes originais — **zero diluição e zero esquecimento exponencial**!
  - **Decodificação em Bloco por Espalhamento Assintótico:** Após $K$ passos de colisão (ajustados por um termo de acoplamento condicionado à pergunta), lê-se os $B$ modos principais emergentes na extremidade direita do reticulado em paralelo.

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `T15 Koopman` falhou (Grupo C):** `Koopman` assumia um operador *linear* para evoluir observáveis; sistemas lineares não produzem interação condicional entre estados nem deslocamentos de fase não-lineares dependentes de amplitude. O par de Lax é genuinamente **não-linear** em $L$ (com acoplamentos exponenciais $a_i = \frac{1}{2}e^{(q_i-q_{i+1})/2}$), mas ainda assim possui solução espectral exata.
- **Por que `T48 Diff-CKDA` e `T9 FMM-Mixer` sofreram esquecimento/borramento:** Estados recorrentes lineares com esquecimento multiplicativo $\gamma_t S_{t-1}$ destroem informação antiga exponencialmente ou colapsam o posto; `FMM-Mixer` apaga a agulha (`cos=0,075`). Em `Lax-Soliton`, uma agulha com autovalor distinto $\lambda_{\text{needle}}$ **jamais pode ser destruída** pelo fluxo isospectral ($\det(L-\lambda I) = \text{const}$).

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) **Paradoxo da Integrabilidade vs. Raciocínio Irreversível:** Inteligência exige *abstração e descarte* (esquecer ruído, fazer *many-to-one* em decisões lógicas — i.e., dissipação!). Um sistema estritamente isospectral conserva *tudo*, inclusive lixo e distratores, a menos que se introduzam portas dissipativas controladas que quebram a integrabilidade exata; (2) A fatoração QR de uma matriz tridiagonal $T\times T$ (rotações de Givens em série) possui dependência sequencial $O(T)$ ao longo da diagonal, limitando o paralelismo intra-camada em contextos muito longos ($T \gg 4096$) se não for particionada em janelas/blocos.

---

## H-P10 — `ZX-Rewrite-Net`: Diagramas Frobenius-ZX Reescrevíveis com Plasticidade Preditiva

### 1. Nome e Origem Interdisciplinar
- **Nome:** `ZX-Rewrite-Net` (*Algebraic-Clifford ZX-Frobenius Diagram Compilation with Local Predictive Coding*).
- **Origem:** Teoria de categorias monoidais simétricas e computação gráfica — **Cálculo ZX (*ZX-Calculus*)** e **Álgebras de Frobenius Comutativas Especiais** mutuamente não-viesadas (Coecke & Duncan; van de Wetering), **Redes Tensoriais de Clifford** (*Clifford/Geometric Algebra* $Cl(p,q)$) e **Codificação Preditiva (*Predictive Coding* — PCNs)** local em energia livre (Friston; Millidge et al., unificada com EqProp no limite infinitesimal).

### 2. Axiomas Atacados
- **(a) Tráfego DRAM→SRAM de pesos estáticos:** Aplica regras algébricas de reescrita diagramática *em tempo de compilação/contexto* (*spider fusion*, regra bi-algébrica e complementação local) para colapsar grafos tensoriais densos e reduzir drasticamente o *treewidth* **antes** de qualquer transferência DRAM→SRAM!
- **(c) Armazenamento estatístico petabyte → Formas normais estruturais:** Fatores simétricos e cliques completas bipartidas $K_{m,n}$ em pesos são substituídos pela forma normal bi-algébrica $O(m+n)$ com preservadores de simetria geométrica em Álgebra de Clifford $Cl(p,q)$.
- **(e) Separação rígida treino/inferência ($\sim 20\text{ W}$):** Cada aranha (*spider*) atualiza seus parâmetros de fase localmente apenas a partir dos erros de predição $\epsilon_e$ nas arestas incidentes, sem *backprop* global.

### 3. Mecanismo Concreto e Formulação Matemática Preliminar
- **Diagrama de Aranhas $Z$ e $X$ sobre Multivetores de Clifford $Cl(p,q)$:**  
  Em vez de camadas matriciais opacas `W_2 @ SiLU(W_1 @ x)`, a rede é um diagrama de fios conectando:
  - **Aranha-$Z$** $Z_m^n(\alpha)$: copia/soma sinais em uma base e aplica rotor de fase $\exp(-\alpha B/2)$ em bivetores de Clifford.
  - **Aranha-$X$** $X_m^n(\beta)$: age na base dual de Hadamard.
- **Motor de Reescrita em Tempo Real (Redução de *Treewidth*):**  
  Quando uma sub-rede é condicionada por um contexto ou máscara estrutural (e.g., fixando fios de entrada conhecidos ou restrições de tarefa), o compilador executa em microssegundos 3 regras exatas de Frobenius antes de tocar na GPU:
  1. *Fusão de Aranhas:* duas aranhas da mesma cor ligadas se fundem em uma só somando fases ($\alpha + \beta$).
  2. *Lei Bi-Algébrica:* qualquer subgrafo completo bipartido $K_{m,n}$ alternado $Z$–$X$ colapsa para $m+n$ pernas via um único nó de comultiplicação (corte quadrático $O(mn) \to O(m+n)$!).
  3. *Cancelamento de Clifford / Estabilizadores:* subgrafos de ângulos Clifford ($\alpha \in \frac{\pi}{2}\mathbb{Z}$) reduzem simbolicamente em tempo polinomial $O(n^2)$ pelo teorema de Gottesman-Knill, executando apenas a parte não-Clifford ("*magic*") em aritmética contínua!
- **Adaptação Contínua Local por Predictive Coding:**  
  Cada fio $e=(u,v)$ mantém uma variável latente $\mu_e$ e um erro local $\epsilon_e = \mu_e - \hat{\mu}_e(v)$. A energia livre variacional total é puramente soma local de arestas, $F = \frac{1}{2}\sum_{e\in E} \Pi_e \|\epsilon_e\|_2^2$, de modo que a atualização contínua em inferência usa apenas grandezas incidentes ao nó $v$:
  $$\Delta \alpha_v = -\eta \sum_{e \ni v} \epsilon_e^\top \frac{\partial \hat{\mu}_e}{\partial \alpha_v}$$

### 4. Por que NÃO Repete o Cemitério Científico
- **Por que `ABSC` Butterfly (`5,15×` lento) e `T8 MPOLinear` (`6,38×` lento) falharam (Grupo C):** Impuseram uma fatoração estática rígida que *aumentava* o número de lançamentos de kernel sequenciais sem nunca simplificar a topologia dependente dos dados. `ZX-Rewrite-Net` usa reescrita algébrica *para deletar nós e fundir tensores antes da execução* (diminuindo o *treewidth* efetivo do circuito).
- **Por que `T42 CTAL` (não-SPD) falhou (Grupo C — estagnou em 600 iters, `0,17×`):** Usava aprendizado local sem garantia de função de Lyapunov / energia definida positiva. Ao formular a energia sobre os erros $\epsilon_e$ com matrizes de precisão $\Pi_e \succ 0$ definidas positivas em um diagrama de Frobenius, $F \ge 0$ é estritamente convexo nos estados latentes locais e garante convergência de relaxação.

### 5. Vulnerabilidade Física / Matemática Antecipada
- **Atacado para o Físico Cético:** (1) **Conflito Não-Linearidade vs. Bi-Álgebra:** As leis exatas de fusão e bi-álgebra do ZX-calculus valem para mapas *lineares/unitários* (álgebras de Frobenius); assim que inserimos não-linearidades reais elementwise (como `ReLU²` ou `SiLU`, indispensáveis para expressividade universal em linguagem), as regras exatas de reescrita ZX **quebram** ou exigem "caixas não-lineares" opacas que bloqueiam a redução de *treewidth*! (2) Encontrar a sequência ótima de reescritas que minimiza *treewidth* em um diagrama geral é **NP-difícil** (o custo do otimizador em CPU pode superar o ganho da contração reduzida em GPU se o grafo for grande).

---

## Síntese para o Debate Adversarial (Convite ao Ataque)

Para maximizar a utilidade da Rodada 2 (**Agente Físico Cético** e **Arquiteto de Hardware/Sistemas**), submetemos explicitamente as três linhas de fratura mais agudas deste portfólio:
1. **Conflito GPU-atual vs. Física-nativa:** `H-P1` (`SRF-Fold`), `H-P6` (`CRN-Toehold`) e `H-P10` (`ZX-Rewrite-Net`) ganham em energia física real apenas se evitarem *warp divergence* e dependências sequenciais curtas — desafio: quais delas sobrevivem ao crivo de `T4/L4/A100` sem exigir silício analógico/neuromórfico inexistente, e quais exigem compilação estática em blocos?
2. **Parede de Capacidade vs. Não-Linearidade:** `H-P2` (`Lohe-SU(2)`), `H-P7` (`MERA-RG`) e `H-P9` (`Lax-Soliton`) atacam o $O(T^2)$ por vias geométricas/integráveis distintas — desafio: qual delas sobrevive a `Overload Recall` com chaves aleatórias **e** a `100M+ tokens` de linguagem real (evitando o falso positivo `<10M` que derrubou `Haar-FFN`)?
3. **Fronteira Discreto-Contínuo:** `H-P4` (`Trop-Compile`), `H-P5` (`AG-Syndrome`) e `H-P8` (`Levin-EGraph`) substituem pesos estatísticos por estrutura combinatória/algébrica — desafio: onde a interface diferenciável com sinais contínuos ruidosos quebra sob gradientes estocásticos reais?
