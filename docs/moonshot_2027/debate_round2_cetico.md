# Dossiê Moonshot 2027 — Rodada 2: Agente Físico Cético (Feynman / Shannon)

> *"For a successful technology, reality must take precedence over public relations, for Nature cannot be fooled."* — Richard P. Feynman  
> **Papel:** Auditoria implacável de primeiros princípios sobre todas as 10 hipóteses (`H-P1` a `H-P10`) de `debate_round1_polimata.md`. Toda "poesia matemática" é tratada como culpada até prova física, informacional e de silício em contrário.  
> **Base Empírica Obrigatória:** `VALIDATION.md` (até Onda 8 / Runtime v1.1 em `31/12/2026`) e `docs/PRINCIPIA_LUMINA_THEORIES.md` (Ondas 1–7B).  
> **Resultado da Rodada:** **7 `MORTO`** (`H-P1`, `H-P3`, `H-P4`, `H-P6`, `H-P7`, `H-P9`, `H-P10`) com Registro Formal de Falsificação · **3 `SOBREVIVENTE`** (`H-P2`, `H-P5`, `H-P8`) após amputação cirúrgica das partes antifísicas.

---

## 0. Padrão-Ouro Físico, Informacional e de Silício (Régua de Falsificação)

Antes de julgar as hipóteses, fixamos as quatro leis quantitativas contra as quais nenhuma metáfora sobrevive:

1. **Termodinâmica Real em CMOS (`T4`/`L4`/`A100`/CPU):**
   - O limite de Landauer a $T = 300\text{ K}$ é $E_L = k_B T \ln 2 \approx 2{,}87 \times 10^{-21}\text{ J/bit}$.
   - Transistores CMOS digitais irreversíveis operam na escala de $C V^2 \sim 10^{-14}\text{–}10^{-11}\text{ J}$ por chaveamento ($10^7\text{–}10^{10}\times$ acima de Landauer), **sem** hardware adiabático de recuperação de carga em `T4/L4/A100/CPU`.
   - Em nível de chip (Horowitz / NVML real): **ler 32 bits da DRAM/HBM custa $\sim 5\text{–}20\text{ pJ/bit}$ ($\sim 160\text{–}640\text{ pJ}$)**, enquanto uma soma `INT8` em ALU custa $\sim 0{,}03\text{ pJ}$ e uma FMA `FP16` custa $\sim 0{,}2\text{ pJ}$. **Energia de inferência em `batch=1` é dominada por movimento de bytes DRAM$\to$SRAM ($50\text{–}500\times$), não por multiplicações.**
2. **Limites de Shannon e Computabilidade:**
   - **Parede Iso-Byte (`T12`/`T13`/`T48`):** Um estado recorrente de tamanho fixo com $B$ bytes carrega no máximo $8B$ bits de capacidade de Shannon. Superposições lineares/bilineares em $S \in \mathbb{R}^{d\times d}$ têm $\text{rank}(S) \le D$ e sofrem interferência $\propto \sqrt{M/D}$ para $M > D$ pares aleatórios.
   - **Canais Sem Memória vs. Ruído Correlacionado:** Códigos Polares e LDPC só atingem a capacidade de Shannon sob ruído independente/estacionário; projeções lineares $W h_t$ com $N \gg \text{rank}(h_t)$ têm ruído altamente correlacionado e colapsam em *trapping sets*.
   - **Incomputabilidade:** $K(x)$ é incomputável e a Busca Universal de Levin sofre explosão de constante oculta $2^{|p|}$ em linguagem/percepção sem oráculo formal.
3. **Física Real do Silício (`sm_75` T4 / `sm_80` A100 / `sm_89` L4):**
   - **Latência de Micro-Kernel (`~12 μs/kernel`):** Na Onda 8 H1 (`d=512`), `~220` micro-kernels/token consumiram `~2,65 ms` de `2,76 ms` (`~96%` do tempo), tornando impossível ver ganhos de L2 hit; cortar `37,8 MiB` economizou apenas `0,112 ms` (`354 GB/s`). Qualquer algoritmo com $K \gg 1$ passos sequenciais por token morre nessa parede.
   - **Throughput Tensor Core vs. SIMT ALU / `gather-scatter`:** Tensor Cores entregam `65–312 TFLOP/s` (`T4` FP16 / `A100` BF16-INT8), contra `8–19 TOP/s` em ALU escalar/SIMT (`10–30×` menos) e $<5\%$ de eficiência em `gather/scatter` irregular com divergência de warp e contenção de `atomicAdd`.
   - **Teto de Desempacotamento de Bits (`H3 BPMQ`, Onda 8):** `uint8` $\to$ bit-planes saturaram ALU inteira em `35,7–40,1 GB/s` (`0,275×` vs `Lumina-Q4` a `151–179 GB/s`, `+255,8%` mJ).
4. **Precedentes Obrigatórios do Cemitério Científico:**
   - **Armadilha `<10M` tokens (`T34b Haar-FFN`):** Venceu em `2,3M` tokens (`-17,4%` PPL) e perdeu em `99,94M` tokens `FineWeb-Edu` (`+9,9% FW_PPL`, `+11,7% WT_PPL`).
   - **Quenching cego (`H-Aut 2` / `T51`):** Venceu em `GSM8K n=20`, mas colapsou **`-35,0 pp`** em `MATH-500 L3-5` (`67,5% -> 32,5%`) e piorou `J/resolvido`.
   - **Falsificações estruturais:** `T6 SlowAstrocyticMLP` (`+0,36 BPB`), `T8 MPOLinear` (`6,38×` lento), `T9 FMM-Mixer` (`cos=0,075`), `T13 ECC-State` (`5–17%`), `T15 Koopman` (`~1%` $S_5$), `T16 Poincaré` (`76,2%` vs `87,4%`), `T42 CTAL` (`0,17×`), `T37 K-FFT` (`109×` lento), `ABSC` (`5,15×` lento), estado $\mathbb{C}^{d\times d}$ (perdeu p/ Real iso-byte em $M>32$).

---

## 1. Tabela Sumária de Vereditos (`H-P1` a `H-P10`)

| ID | Hipótese | Veredito | Lei / Gargalo Fatal (ou Brecha Depurada) | Axiomas Cobertos (se Sobrevivente) |
|---|---|---|---|---|
| **H-P1** | `SRF-Fold` | **MORTO** | CMOS sem hardware adiabático ($10^7\times$ acima de Landauer); variância exponencial de Jarzynski $e^{\beta^2\sigma_W^2}$; descontinuidade $\bmod 2^b$ quebra EqProp; $K$ passos sequenciais colidem com `12 μs/kernel` | — |
| **H-P2** | `Lohe-SU(2)` | **SOBREVIVENTE** *(depurado)* | **Amputa** ODE contínua $\dot{U}_i$, $S_5$ e promessa de overload Shannon; **mantém** transporte associativo não-abeliano em blocos $SU(2) \hookrightarrow SO(4)$ (*WY-chunked* em Tensor Cores) | **(b)** *(estado $O(T)$ não-comutativo)* |
| **H-P3** | `Sheaf-Hodge` | **MORTO** | Construção de grafo é $O(T^2)$ ou local-rígida; `gather/scatter` + `atomicAdd` estrangulam SIMT; Hodge linear não capta contradições semânticas não-lineares | — |
| **H-P4** | `Trop-Compile` | **MORTO** | Tensor Cores não têm `max-plus` (`16–30×` mais lento); energia de DRAM ($5\text{–}20\text{ pJ/bit}$) domina FMA ($0{,}2\text{ pJ}$); explosão exponencial de regiões do politopo de Newton ($O(2^{h_{\text{eff}}})$) | — |
| **H-P5** | `AG-Syndrome` | **SOBREVIVENTE** *(depurado)* | **Amputa** projeção correlacionada $N \gg d$ e STE Polar-SCL; **mantém** decorrelação Walsh-Hadamard ($N \le d$) + verificação de síndrome esparsa $H\hat{c}=0$ sobre memória endereçada (`SDM-RAM`) | **(a), (b), (c), (e)** |
| **H-P6** | `CRN-Toehold` | **MORTO** | Divergência SIMT + `atomicAdd` em reações esparsas de suporte $\le 4$; rigidez numérica (*stiff ODE*) exige $\Delta t$ minúsculo (`12 μs/kernel`); repete `T6`; autocatálise colapsa para atrator único | — |
| **H-P7** | `MERA-RG` | **MORTO** | **Teorema No-Go Causal-Ortogonal:** $u_s \in O(2d) \cap \text{Causal} \implies$ diagonal por blocos (zero disentangling); isometria $2d \to d$ descarta $\dim\ker(w_s)=d$ por escala ($O(d\log T)$); artefato *brick-wall*; ecoa `T34b Haar-FFN` | — |
| **H-P8** | `Levin-EGraph` | **SOBREVIVENTE** *(depurado)* | **Amputa** $K(x)$ incomputável e prosa aberta; **mantém** síntese guiada por política neural com orçamento limitado sobre DSL tipada + saturação por *e-graph* + promoção $\Delta\text{MDL} < -\tau$ | **(c), (d), (e)** |
| **H-P9** | `Lax-Soliton` | **MORTO** | Paradoxo da integrabilidade: fluxo isospectral não pode esquecer ruído (inteligência exige dissipação *many-to-one*); QR tridiagonal por Givens tem dependência sequencial $O(T)$ anti-Tensor-Core; capacidade semântica 1D insuficiente | — |
| **H-P10** | `ZX-Rewrite-Net` | **MORTO** | Não-linearidades (`ReLU²`/`SiLU`) quebram exatidão de fusão e bialgebra Frobenius/ZX; Gottesman-Knill não vale em reais contínuos; extração mínima de *treewidth* é NP-difícil; relaxação PCN é lenta (`T42 CTAL`) | — |

---

## 2. Registros Formais de Falsificação (`MORTO` — 7 Hipóteses)

### Falsificação 1: `H-P1` (`SRF-Fold` — Motor Simplético-Reversível de Dobramento Hamiltoniano-Jarzynski) — **VEREDITO: `MORTO`**
1. **Violação Termodinâmica (Falácia CMOS-Landauer + Variância Exponencial de Jarzynski):**
   - **Zero ganho energético em CMOS digital:** Computação reversível bit-a-bit ($\bmod 2^b$) só economiza energia em hardware adiabático/ressonante que recicla carga capacitiva do capacitor de porta. Em `T4`, `L4`, `A100` e CPUs x86, cada inversão de bit drena $E_{\text{switch}} \approx C V^2 \sim 10^{-13}\text{–}10^{-12}\text{ J}$ irreversivelmente para o terra ($\sim 10^8\times$ acima do limite de Landauer $2{,}87\times 10^{-21}\text{ J}$). Executar $K$ passos de Störmer-Verlet para "dobrar" um bloco **multiplica** o gasto de energia de chaveamento por $\sim K\times$ frente a um passe direto $K=1$.
   - **Divergência do Estimador de Jarzynski:** Na identidade $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$, o segundo momento escala exponencialmente com a variância do trabalho dissipado:
     $$\text{Var}\big(e^{-\beta W}\big) \approx e^{\beta^2 \sigma_W^2} - 1, \qquad \sigma_W^2 \propto B \cdot d$$
     Em dimensão real ($B\cdot d \sim 10^3\text{–}10^5$), a média exponencial é dominada por trajetórias raras de probabilidade $\sim e^{-O(Bd)}$ (Jarzynski *sampling bottleneck*), tornando o critério de parada estatisticamente cego em amostras finitas.
   - **Paradoxo de Liouville na Inferência:** Decisões lógicas são contrações *many-to-one* (dissipativas). Por $|\det J|=1$, para esfriar o estado até o fundo do funil, a hipótese é forçada a despejar o momento $p$ em registradores ancilla de tamanho $O(K B d)$ — reconstruindo exatamente a "fita de ativações" em DRAM que prometia eliminar!
2. **Violação Matemática (Descontinuidades $\bmod 2^b$ quebram EqProp):**
   - A Propagation de Equilíbrio (EqProp) exige que o potencial $U_\theta(q)$ seja $C^2$ suave para que o limite $\lim_{\beta\to 0} \frac{1}{\beta}(\partial_\theta U^{\text{nudged}} - \partial_\theta U^{\text{free}})$ iguale $-\nabla_\theta \mathcal{L}$. A operação $(p - \text{round}(\dots)) \bmod 2^b$ introduz saltos descontínuos de amplitude $2^b$ (*wrap-around cliffs*) em qualquer ultrapassagem de faixa dinâmica e derivadas nulas quase em toda parte pelo `round()`, invalidando a identidade de EqProp.
3. **Gargalo de Silício & Precedente do Cemitério:**
   - Iterar $K$ passos sequenciais em `batch=1` repete o gargalo de latência da **Onda 8 H1** (`~12 μs/kernel`, `2,65 ms` de latência fixa em `d=512`), além de reencenar **`T1 Morpho-ODE L=16`** (piorou BPB de `2,4051` para `2,4739`) e **`T51 Watt-Maxwell` / `<think>` Quenching** (critério termodinâmico de parada custou `-35,0 pp` em `MATH-500`).

---

### Falsificação 2: `H-P3` (`Sheaf-Hodge` — Coomologia de Feixes Celulares e Decomposição de Hodge) — **VEREDITO: `MORTO`**
1. **Paradoxo de Complexidade da Construção do Complexo $(V, E)$:**
   - O mecanismo assume dado um grafo esparso $(V, E)$ com mapas ortogonais por incidência $\mathcal{F}_{v\unlhd e} = \prod_{m=1}^r (I - 2 u_m u_m^\top)$. Em linguagem aberta ou raciocínio livre, *quais* nós distantes devem formar arestas $e=(u,v)$ depende do conteúdo! Prever $|E|$ arestas relevantes entre $T$ tokens exige comparar pares $(u,v)$ — **reintroduzindo custo $O(T^2)$** — ou se restringe a vizinhanças locais fixas (perdendo dependências de longo alcance, exatamente como janelas locais sem atenção global).
2. **Gargalo Físico de Silício (Divergência SIMT + `gather/scatter` + `atomicAdd`):**
   - A atualização do Laplaciano de Feixe $(L_{\mathcal{F}} x)_v = \sum_{e=(u,v)} \mathcal{F}_{v\unlhd e}^\top (\mathcal{F}_{v\unlhd e} x_v - \mathcal{F}_{u\unlhd e} x_u)$ sobre topologia irregular exige: (i) leituras indiretas não-coalescentes por aresta, (ii) $2r$ produtos escalares sequenciais por reflexão de Householder em sub-vetores de dimensão $d_s$ pequena (sem uso de Tensor Cores), e (iii) redução por `atomicAdd` nos nós de destino com contenção de warp. Em `T4/L4/A100`, isso entrega `<5%` do throughput de GEMM em Tensor Core e é $10\text{–}30\times$ mais lento por FLOP útil, repetindo a patologia de silício de **`T8 MPOLinear`** (`6,38×` lento) e **`T37 K-FFT`** (`109×` lento).
3. **Falha Matemática de Expressividade ($H^1$ Linear vs. Contradições Não-Lineares) & Cemitério:**
   - A decomposição de Hodge $L_{\mathcal{F}} = \delta^\top \delta$ só mede obstruções coomológicas **lineares** entre talos euclidianos. Contradições aritméticas, sintáticas ou lógicas (`x^2 = -1` em $\mathbb{R}$, chave JSON faltante, bug de índice em Python) são restrições fortemente não-lineares; se $\Phi(x)$ é não-linear, $E_{\text{coh}} = \|L_{\mathcal{F}} x\|^2$ deixa de caracterizar o conjunto solução. Na prática, o próprio histórico em `VALIDATION.md` mostrou que verificadores discretos exatos (**`T26+T52 Neuro-CDCL + Jevons-TCAM`**) atingiram **`100,0%`** (`-100%` falhas) em apenas `2,89 ms` de CPU, tornando difusão aproximada por feixes redundante e mais cara que **`T24 Denoise-CoT`** (`AUC 0,663`).

---

### Falsificação 3: `H-P4` (`Trop-Compile` — Circuitos Poliédricos Tropicais Max-Plus) — **VEREDITO: `MORTO`**
1. **Falácia Energética e de Silício ("Zero Multiplicadores" em GPUs Modernas):**
   - A hipótese parte da premissa obsoleta de que remover multiplicações FMA economiza `5–10×` de energia. Em silício real (`T4`/`L4`/`A100`), o custo de mover 1 peso `INT8` da HBM/DRAM até o registrador é $\sim 40\text{–}160\text{ pJ}$, enquanto a diferença entre `INT8 ADD` ($\sim 0{,}03\text{ pJ}$) e `FP16 FMA` ($\sim 0{,}2\text{ pJ}$) é **$<0{,}2\text{ pJ}$** — ou seja, **$<0{,}5\%$ da energia do sistema em regime *memory-bound* (`batch=1`)**!
   - Pior ainda: **Tensor Cores (`sm_75`/`sm_80`/`sm_89`) não possuem instrução `(max, +)`**. Um GEMM `INT8` via Tensor Core roda a `130–624 TOP/s` (`T4`–`A100`), ao passo que `VADD + VMAX` em CUDA cores SIMT cai para `8–19 TOP/s` (`16–30×` menos computação de pico) enquanto paga **exatamente a mesma banda de DRAM** que `Lumina-Q4` (`151–179 GB/s` na `T4`, Onda 8 H3).
2. **Explosão Combinatória dos Politopos de Newton (Falha da *Polyhedral Chart Cache*):**
   - Em uma sub-rede `ReLU` de largura $h = 1536$ e profundidade $L_{\text{sub}} = 4$, o número de ortantes de ativação $s(x) \in \{0,1\}^{h_{\text{eff}}}$ cresce exponencialmente com a dimensão intrínseca $d_{\text{eff}}$ da variedade linguística. Mesmo com $d_{\text{eff}} = 30$ hiperplanos ativos independentes por camada, existem $2^{30} > 10^9$ células poliédricas $\mathcal{P}_m$. Armazenar cartas $(U_m, V_m, b_m)$ gera *cache miss* próximo de $100\%$ em texto diverso (`FineWeb-Edu`) ou explode a DRAM muito além dos pesos densos originais — **violando o Axioma (a)** em vez de resolvê-lo.
3. **Patologia de Gradiente & Precedentes:**
   - A derivada de $\max_k (W_{ik} + x_k)$ é $1$-esparsa (apenas o índice vencedor $k^*$ recebe gradiente), causando morte massiva de pesos (*dead tropical units*) no pré-treino. Suavizar com $\text{LSE}_\tau$ reintroduz exponenciais caras e destrói a partição poliédrica exata que justificava a compilação. Não escala além de micro-experimentos como `T10 Trop-Branch` (`-0,03 BPB` byte).

---

### Falsificação 4: `H-P6` (`CRN-Toehold` — Roteamento Catalítico por Reação Química e Deslocamento de Fita) — **VEREDITO: `MORTO`**
1. **Catástrofe SIMT em GPUs Atuais:**
   - Manter apenas $k \ll S$ espécies ativas `(species_id, conc)` e disparar $R$ reações arbitrárias de suporte $\le 4$ exige: lookup dinâmico por ID de espécie, divergência extrema entre threads do mesmo warp (cada reação ativa tem reagentes e bloqueadores diferentes), leituras esparsas não-coalescentes e contenção pesada de `atomicAdd` ao acumular $\nu_r k_r x_E x_S$ sobre as mesmas espécies. Como já demonstrado pelo cemitério de **`T8 MPOLinear`** (`6,38×` lento) e **`T37 K-FFT`** (`109×` lento), `99%` menos FLOPs teóricos com acesso irregular rodam **$10\text{–}50\times$ mais devagar** que um único GEMM denso em Tensor Core.
2. **Rigidez Numérica (*Stiff ODEs*) & Parede de Latência:**
   - Equações diferenciais de ação das massas com termos bilineares $x_E x_S$ e autocatálise ($T + A + B \to 2T$) têm constantes de tempo que variam por ordens de grandeza. Integradores explícitos preservadores de positividade (Patankar-Euler) estão presos à condição de estabilidade $\Delta t < O(1 / \max_r k_r x)$, exigindo dezenas ou centenas de sub-passos sequenciais por token — multiplicando a latência fixa de `~12 μs/kernel` da Onda 8 H1 até destruir completamente o *throughput*.
3. **Violação de Precedente (`T6 SlowAstrocyticMLP`) & Colapso de Autocatálise:**
   - Interações bilineares restritas a suporte $\le 4$ têm *fan-in* microscópico e não substituem mistura linear densa antes de não-linearidades em linguagem natural (`T6` perdeu `+0,2176` a `+0,36 BPB` mesmo com entropia saudável de `0,9518`). Além disso, adaptação contínua por autocatálise sem sinal discriminativo de erro (apenas conservação $Cx = C_0$) sofre **exclusão competitiva**: espécies autocatalíticas dominantes drenam toda a massa conservada $C_0$, causando esquecimento catastrófico por colapso em atrator único.

---

### Falsificação 5: `H-P7` (`MERA-RG` — Fluxo de Renormalização Multi-Escala em Ponto Fixo) — **VEREDITO: `MORTO`**
1. **Teorema No-Go Causal-Ortogonal (Aniquilação do Disentangler):**
   - A hipótese alega superar `T9 FMM-Mixer` e `T34b Haar-FFN` usando um *disentangler* ortogonal $u_s \in O(2d_{\text{sub}})$ atuando antes da isometria $w_s$. Considere a matriz em blocos $2\times 2$ atuando em pares adjacentes $(x_{2i-1}, x_{2i})$:
     $$u_s = \begin{pmatrix} A & C_{12} \\ B & D \end{pmatrix} \in O(2d_{\text{sub}})$$
     Em modelagem autoregressiva **estritamente causal**, a saída na posição anterior $2i-1$ **não pode** depender da posição futura $2i$, o que impõe $C_{12} = 0$. Aplicando a condição de ortogonalidade $u_s^\top u_s = I_{2d_{\text{sub}}}$:
     $$D^\top D = I \;\text{(invertível)}, \qquad B^\top D = 0 \implies B = 0$$
     **Conclusão exata:** qualquer *disentangler* simultaneamente **causal e ortogonal** degenera em $u_s = \text{diag}(A, D)$ — **zero mistura entre posições adjacentes**! E se o *disentangler* for aplicado apenas após ambos os tokens estarem no passado (para resumos futuros), os tokens dentro de cada bloco continuam sofrendo o problema de fronteira diádica (*brick-wall*: índices $2^k-1$ e $2^k$ só se comunicam no topo da árvore de profundidade $k$).
2. **Colapso de Shannon por Subespaço Nulo (`2^s : 1`):**
   - Uma isometria $w_s : \mathbb{R}^{2d} \to \mathbb{R}^d$ ($w_s^\top w_s = I_d$) **não é invertível**: ela possui $\dim \ker(w_s) = d$, descartando exatamente metade da informação a cada nível! Após $s$ escalas, $2^s d$ escalares são espremidos em $d$ escalares. Logo, o cone causal inteiro para a posição $T$ carrega apenas $O(d \log_2 T)$ graus de liberdade — impossível armazenar $M \gg \log_2 T$ agulhas arbitrárias sem colisão destrutiva no núcleo $\ker(w_s)$.
3. **Precedentes do Cemitério:**
   - Sem o *disentangler* causal-ortogonal, o bloco colapsa para uma árvore hierárquica de pooling de 2 ramos com filtros compartilhados — reproduzindo o risco estrutural de **`T34b Haar-FFN`** (que parecia forte em `<10M` tokens e perdeu **`+9,9% FW_PPL` / `+11,7% WT_PPL`** em `100M` tokens `FineWeb-Edu`), além de incorrer no custo de parametrização de Cayley/Newton-Schulz em cada passo de treino.

---

### Falsificação 6: `H-P9` (`Lax-Soliton` — Memória Isospectral de Toda-Lax e Dispersão Multi-Token) — **VEREDITO: `MORTO`**
1. **Paradoxo Termodinâmico da Integrabilidade vs. Inteligência:**
   - O fluxo de Lax $L_{k+1} = Q_k^\top L_k Q_k$ conserva exatamente todos os autovalores $\{\lambda_1,\dots,\lambda_T\}$ e todas as $T$ quantidades $\text{Tr}(L^m)$. Isso **proíbe** o sistema de descartar informação! Inteligência e generalização exigem **computação dissipativa *many-to-one*** (abstrair equivalências e apagar distratores irrelavantes, pagando custo de apagamento lógico). Em um sistema estritamente isospectral, todo token de ruído injeta um sóliton permanente $\lambda_{\text{ruído}}$ que contamina todas as colisões futuras indefinidamente.
2. **Catástrofe de Dependência Sequencial em Silício ($O(T)$ Givens QR):**
   - Calcular a fatoração $L_k = Q_k R_k$ de uma matriz tridiagonal $T\times T$ exige aplicar $T-1$ rotações de Givens **estritamente em sequência** da entrada $(1,2)$ até $(T-1, T)$ porque cada rotação altera a linha $i+1$ antes que a próxima rotação a leia. Em contexto longo ($T = 16\text{K}\text{–}64\text{K}$), cada camada tem profundidade crítica sequencial $O(T)$ em ALU escalar/vetorial com **zero uso de Tensor Cores**, sendo ordens de grandeza mais lenta que atenção em bloco ou `WY-Chunked` (`chunk_64`, `8.585 tok/s` na Onda 8 H4). Além disso, decodificar os modos por espalhamento inverso (autoproblema ou busca de raízes) custa $O(T^2)$ a $O(T^3)$.
3. **Sub-dimensionamento Semântico & Cemitério:**
   - A matriz tridiagonal escalar $L \in \mathbb{R}^{T\times T}$ tem apenas $2T-1$ parâmetros reais ($1$ escalar de momento + $1$ acoplamento por token), incapaz de carregar vetores semânticos $d$-dimensionais ($d=512\text{–}4096$); promovê-la a blocos $d\times d$ eleva o QR sequencial para $O(T d^3)$ inversões/ortogonalizações.

---

### Falsificação 7: `H-P10` (`ZX-Rewrite-Net` — Diagramas Frobenius-ZX Reescrevíveis com Plasticidade Preditiva) — **VEREDITO: `MORTO`**
1. **Ruptura Algébrica Imediata pela Não-Linearidade:**
   - Toda a mágica de compressão do Cálculo ZX (fusão de aranhas, lei bi-algébrica $K_{m,n} \to m+n$, cancelamento de fase) depende de os morfismos pertencerem a uma **álgebra de Frobenius linear em categoria monoidal** (onde $f(x+y) = f(x) + f(y)$ ou composições unitárias/lineares). Assim que inserimos qualquer não-linearidade ponto-a-ponto real (`ReLU²`, `SiLU`, `softmax`) necessária para universalidade e competitividade em `100M+` tokens, a bi-álgebra **quebra exatamente**: a não-linearidade atua como caixa preta não-comutativa com comultiplicação, bloqueando toda fusão e reescrita entre camadas!
   - Ademais, o teorema de Gottesman-Knill vale para operadores de Clifford sobre o grupo de Pauli discreto ($\mathbb{F}_2$), **não** para pesos contínuos `FP16`/`BF16` em $\mathbb{R}^d$.
2. **Intratabilidade do Compilador Online & Latência de CPU:**
   - Encontrar a sequência ótima de reescritas ZX que minimiza o *treewidth* de um diagrama arbitrário é **NP-difícil**. Executar heurísticas de reescrita de grafos em CPU *por contexto/amostra* antes de despachar para GPU viola a lição física da **Onda 8 H2** (onde meras 4 operações de hash em Python adicionaram `+1,74 ms/tok`, `+13%` latência) e reencena os fracassos de compilação estática/fatorada **`ABSC Butterfly`** (`5,15×` lento) e **`T8 MPOLinear`** (`6,38×` lento).
3. **Falha da Adaptação Preditiva Iterativa (`T42 CTAL`):**
   - Minimizar a energia livre $F = \frac{1}{2}\sum_e \Pi_e \|\epsilon_e\|_2^2$ sobre variáveis latentes $\mu_e$ em grafos profundos exige $K \sim 10\text{–}50$ passos iterativos sequenciais de relaxação antes de atualizar pesos, esbarrando na parede de `12 μs/kernel`, multiplicando o consumo CMOS na inferência e repetindo a estagnação de **`T42 CTAL`** (`0,17×` em `600` iterações).

---

## 3. Autópsia e Depuração dos Sobreviventes (`SOBREVIVENTE` — 3 Hipóteses)

As 3 hipóteses abaixo **não** sobrevivem intactas como escritas na Rodada 1. Elas sobrevivem **apenas** porque, após amputarmos implacavelmente suas partes antifísicas, resta um núcleo matematicamente fechado, compatível com silício real e empiricamente falsificável em CPU PyTorch (`scratch/moonshot_toys/`).

---

### Sobrevivente 1: `H-P2` $\to$ **Núcleo Depurado: `SU2-Chunk` (Transporte Associativo Não-Abeliano em $SU(2) \hookrightarrow SO(4)$)**

- **O que foi AMPUTADO (Morto sob Scrutínio):**
  1. **Morte da ODE Iterativa $\dot{U}_i$ com $\kappa_2$ em Tempo de Inferência:** A relaxação iterativa estilo Hopfield gera mínimos locais espúrios (*spin-glass*), passos sequenciais caros em GPU e viola a latência de inferência.
  2. **Morte da Falácia de Capacidade Shannon / $S_5$:** O estado recorrente $Z_{t,h} \in \mathbb{H}^{d_s \times d_v}$ continua estritamente limitado por sua contagem de bytes ($4 d_s d_v$ reais) e **não** quebra a parede `rank(S) <= D` para recuperação aleatória sem estrutura; além disso, $S_5$ **não** é subgrupo de $SU(2)$ ($S_5 \not\subset SO(3)$).

- **A Brecha Física e Algébrica que Sobrevive:**
  A **Onda 8 H4** (`WY-Chunked Antikythera Action-Angle CKDA`) provou em GPU real (`8.585 tok/s`, `-41,06 FW_PPL` em `15M` tok) que transporte unitário em $SO(2)$ funciona em `chunk_64`. Porém, $SO(2)$ é **abeliano** ($R(\theta_1)R(\theta_2) = R(\theta_2)R(\theta_1)$), tornando o estado recorrente matematicamente cego para composição não-comutativa dependente de ordem ($A\circ B \neq B\circ A$, grupos $S_3, A_4, S_4 \subset SO(3)$ e transformações de referencial 3D).  
  O grupo $SU(2)$ (quatérnions unitários $q_t = (w, x, y, z)$, $\|q_t\|_2 = 1$) é o **menor grupo de Lie compacto não-abeliano**, e possui um **isomorfismo exato em matrizes ortogonais reais $4\times 4$** $\rho: SU(2) \hookrightarrow SO(4)$:
  $$\rho(q) = \begin{pmatrix} w & -x & -y & -z \\ x & w & -z & y \\ y & z & w & -x \\ z & -y & x & w \end{pmatrix}, \qquad \rho(q)^\top \rho(q) = I_4, \quad \det \rho(q) = +1$$
  - **Por que passa em Silício (`T4/L4/A100`):** A composição de transporte $\Lambda_t \cdots \Lambda_1$ é **associativa** (permite *WY-chunking* intra-bloco exatamente como H4, mas operando em blocos $4\times 4$ reais sobre Tensor Cores em `FP16`/`BF16`, sem `sin/cos` transcendentais — normalização direta $q = \tilde{q}/(\|\tilde{q}\|_2 + \epsilon)$!).
  - **Por que passa no Cemitério:** Não tenta usar operador linear global comutativo como `T15 Koopman`, nem promete vitória sobre real iso-byte em overload aleatório ($\mathbb{C}^{d\times d}$), e sim corrige o ponto cego **não-abeliano** de `H4 SO(2)`.

- **Formalização em Forma Fechada (Para o Núcleo `SU2-Chunk`):**
  Para bloco $c$ de tamanho $B=64$ e cabeças $h$, seja $\tilde{q}_{t,h} \in \mathbb{R}^4$ projetado do token $t$, normalizado para $q_{t,h} = \tilde{q}_{t,h} / \|\tilde{q}_{t,h}\|_2$, com matriz de transporte $\Lambda_{t,h} = \rho(q_{t,h}) \in SO(4)$ e fator de esquecimento seletivo $\gamma_{t,h} \in (0, 1]$ (necessário por Landauer para descartar distratores!):
  $$S_{t,h} = \big(\gamma_{t,h} \Lambda_{t,h}\big) S_{t-1,h} + \phi_{\text{poly}}(k_{t,h}) v_{t,h}^\top, \qquad y_{t,h} = \phi_{\text{poly}}(q_{t,h})^\top S_{t,h}$$
  onde $S_{t,h} \in \mathbb{R}^{4 d_s \times d_v}$ e $\phi_{\text{poly}}(u) = [u; \text{norm}((u \otimes_{\text{diag}} u))]$ injeta o termo de 2º harmônico diretamente no espaço de características sem ODE iterativa.

- **Experimento Toy Standalone (PyTorch CPU — `scratch/moonshot_toys/toy_hp2_su2.py`):**
  - **Tarefa:** Rastreamento de composição não-abeliana no grupo diedral/simétrico $S_3 \subset SO(3)$ e tarefa sensível à ordem ($AB \neq BA$) com comprimentos $T_{\text{train}}=32 \to T_{\text{eval}}=128$ ($4\times$ OOD), comparando sob **mesmo orçamento de bytes de estado** (`iso-byte`): (1) `SO(2)` abeliano (`H4`), (2) Linear real irrestrito, e (3) `SU2-Chunk` ($\rho(q) \in SO(4)$).
  - **Critério de Falsificação:** Se `SU2-Chunk` não superar `SO(2)` por $\ge +30\text{ pp}$ em $S_3$ / ordem $AB \neq BA$ com $T_{\text{eval}} = 4\times T_{\text{train}}$, ou se divergir em norma sem LayerNorm, a hipótese é **rebaixada a `MORTO`**.

---

### Sobrevivente 2: `H-P5` $\to$ **Núcleo Depurado: `Hadamard-Syndrome` (Memória Endereçada por Síndrome Esparsa Decorrelacionada por Hadamard)**

- **O que foi AMPUTADO (Morto sob Scrutínio):**
  1. **Morte da Projeção Linear $N \gg d$ para Polar/LDPC:** Projetar $h_t \in \mathbb{R}^d$ para $N \gg d$ LLRs gera ruído fortemente correlacionado de posto $\le d$, violando a hipótese de canal sem memória e destruindo o limiar do código Polar/LDPC.
  2. **Morte do Treino Ponta-a-Ponta com STE através de Polar SCL:** Gradientes via `min` e `sgn` de decodificação de lista são numericamente instáveis e lentos em GPU.

- **A Brecha Física e Informacional que Sobrevive:**
  1. **Decorrelação Ortogonal em Dimensão $N \le d$ (`WHT`):** Em vez de $N \gg d$, restringimos o bloco do código a $N = 2^k \le d$ (e.g., $N = 256$ ou $512$). Aplicando a **Transformada Rápida de Walsh-Hadamard (WHT)** ortogonal ($H_N^\top H_N = N I_N$, zero multiplicações, custo $O(N \log N)$), ruído isotrópico ou *outliers* concentrados de $h_t$ são distribuídos uniformemente pelos $N$ canais (o exato mecanismo físico que reduziu a PPL de 4-bit por **`445×`** na Track C do Lab 1!).
  2. **Separação Limpa entre Canal Contínuo e Armazenamento Indexado (`SDM-RAM`):** Não superpomos os $M$ fatos dentro de uma matriz linear contínua (evitando a parede `rank(S) <= D` que matou **`T13 ECC-State`** e **`T12 Welch-DAM`**). Em vez disso, os fatos válidos têm **chaves binárias que são palavras-código** $c_m \in \mathcal{C} \subset \{\pm 1\}^N$ de um código LDPC esparso regular $(d_v=3, d_c=6)$ de taxa $R = K/N$ (ou deslocamentos por síndrome fixa $s_m$).
  3. **Certificado Algébrico de Abstenção ($H \hat{c} = 0$):** Após $I \le 5$ iterações inteiras/ponto-fixo de *Normalized Min-Sum*, qualquer consulta *out-of-distribution* ou pista ambígua falha a verificação de paridade $H \hat{c} \neq 0$ — **impedindo alucinação por construção** e permitindo inserção instantânea de fatos (Axioma **(e)**) gravando apenas um par `(hash(c_m), v_m)` em RAM *pinned* (`T14 SDM-RAM`: `0 MiB` VRAM, `23,5 μs/tok`), com verificação LDPC cabendo inteira em registradores/L1 (`N <= 512`, sem acesso DRAM por aresta)!

- **Formalização em Forma Fechada (Para o Núcleo `Hadamard-Syndrome`):**
  Dado $h_t \in \mathbb{R}^N$ ($N=2^k \le d$) normalizado:
  $$\ell^{(0)} = \frac{2}{\sigma^2} \cdot \frac{1}{\sqrt{N}} H_N h_t \in \mathbb{R}^N$$
  Para $t = 1,\dots,I$ ($I \le 5$) sobre o grafo bipartido fixo $H \in \mathbb{F}_2^{(N-K)\times N}$ (grau $d_v=3$):
  $$m_{v\to c}^{(t)} = \ell_v^{(0)} + \sum_{c' \in \mathcal{N}(v)\setminus c} m_{c'\to v}^{(t-1)}, \qquad m_{c\to v}^{(t)} = \alpha \left(\prod_{v' \in \mathcal{N}(c)\setminus v} \text{sgn}\big(m_{v'\to c}^{(t)}\big)\right) \min_{v' \in \mathcal{N}(c)\setminus v} \big|m_{v'\to c}^{(t)}\big|$$
  $$\hat{c}_v = \mathbf{1}\Big[\ell_v^{(0)} + \sum_{c \in \mathcal{N}(v)} m_{c\to v}^{(I)} < 0\Big], \qquad \text{Válido} \iff H \hat{c} \equiv \mathbf{0} \pmod 2$$
  Se `Válido == True`, recupera-se o payload em $O(1)$ via tabela exata indexada por $\hat{c}$ (ou $u_{\text{info}} = \hat{c}_{1:K}$); caso contrário, **abstém-se** (`gate = 0`).

- **Experimento Toy Standalone (PyTorch CPU — `scratch/moonshot_toys/toy_hp5_syndrome.py`):**
  - **Tarefa:** Armazenar $M = 1{.}024$ fatos em dimensão $N = 128$ ($M = 8N$, **8× além da parede `rank <= N`**!), sob ruído gaussiano + *outliers* adversariais na consulta e **200 consultas falsas OOD** (testando taxa de alucinação). Comparar: (1) Matriz linear `ECC-State` / Hopfield linear ($S = \sum k_m v_m^\top$), (2) Vizinho mais próximo LSH sem correção de paridade, e (3) `Hadamard-Syndrome` ($I=5$ Min-Sum + certificado $H\hat{c}=0$).
  - **Critério de Falsificação:** Se `Hadamard-Syndrome` não atingir $\ge 95\%$ de recall nos $M=8N$ fatos sob ruído moderado OU falhar em reduzir falsos positivos OOD para $<5\%$ via $H\hat{c}=0$, é **rebaixada a `MORTO`**.

---

### Sobrevivente 3: `H-P8` $\to$ **Núcleo Depurado: `Typed-EGraph-MDL` (Compilador Neural-Guiado em DSL Tipada com Saturação E-Graph e Promoção $\Delta\text{MDL}$)**

- **O que foi AMPUTADO (Morto sob Scrutínio):**
  1. **Morte da Busca Universal de Solomonoff / Kolmogorov ($K(x)$):** $K(x)$ é incomputável e a enumeração pura de Levin sobre linguagens Turing-completas explode com constantes ocultas astronômicas.
  2. **Morte da Aplicação a Prosa Aberta e Percepção:** Linguagem natural ambígua não possui semântica equacional exata nem oráculo verificável; o mecanismo é estritamente restrito a **domínios formais/estruturais** (álgebra simbólica, código tipado, ASTs, física SI, extração JSON/schema).

- **A Brecha Informacional e Computacional que Sobrevive:**
  A campanha empírica já provou dois fatos complementares no `Lumina-2-9B`: (i) **`T4 Symbolic Offload` + `T23 Kolmogorov-Loop`** saltaram a acurácia STEM de `13,33%` para `100,0%` (`36,05×` menos Joules/resolvido) quando o modelo emite estruturas executáveis/verificáveis em vez de `<think>` verbal; (ii) **`T19 MDL-Macro (LZ78)`** comprimiu sequências geradas em `3,842×` (código) e `2,883×` (JSON), mas falhou em reconhecer equivalências semânticas ($\alpha$-renomeação, comutatividade `a+b == b+a`, associatividade).  
  Substituir LZ78 linear por um **E-Graph sobre uma DSL tipada finita** torna o problema **100% tratável em tempo polinomial na CPU** (`<3 ms`, análogo a `Neuro-CDCL` `2,89 ms` na Onda 4):
  - **Equivalência Semântica Real:** O *e-graph* canonicaliza programas distintos com a mesma semântica antes de extrair sub-DAGs comuns.
  - **Critério Computável de MDL (Zero Incomputabilidade):** Em vez de $K(x)$, mede-se o custo exato em bits sob a codificação da biblioteca finita $\mathcal{L}_t$ (número de nós AST $\times \log_2 |\mathcal{L}_t|$).
  - **Desdobramento Multi-Token sem Retreino (Axiomas (c), (d), (e)):** Promover uma macro $\lambda_{\text{new}}$ reduz passos neurais em um fator $L_{\text{macro}}\times$ e atualiza $\mathcal{L}_t \to \mathcal{L}_{t+1}$ na CPU entre sessões sem tocar nos pesos da GPU.

- **Formalização em Forma Fechada (Para o Núcleo `Typed-EGraph-MDL`):**
  Dada uma política neural $\pi_\theta(a \mid x, \mathcal{L}_t)$ sobre produções tipadas da biblioteca $\mathcal{L}_t$, a busca com orçamento fixo $B_{\max}$ prioriza candidatos $p$ pelo escore computável de Levin-truncado:
  $$J(p \mid x) = -\log_2 \pi_\theta(p \mid x, \mathcal{L}_t) + \log_2 \big(1 + \text{ops}_{\text{eval}}(p)\big), \qquad \text{sujeito a } \text{ops}_{\text{eval}}(p) \le B_{\max}$$
  Para programas verificados $\mathcal{D}_{\text{ok}}$, o *e-graph* aplica regras equacionais finitas $\mathcal{R}$ até ponto fixo (ou limite de nós $N_{\text{egraph}}$) e admite uma abstração candidata $\lambda_{\text{new}}$ em $\mathcal{L}_{t+1} = \mathcal{L}_t \cup \{\lambda_{\text{new}}\}$ **se e somente se**:
  $$\Delta \text{MDL}(\lambda_{\text{new}}) = |\lambda_{\text{new}}| \log_2(|\mathcal{L}_t|+1) + \sum_{p \in \mathcal{D}_{\text{ok}}} \Big(\text{Cost}_{\mathcal{L}_t \cup \{\lambda_{\text{new}}\}}^*(p) - \text{Cost}_{\mathcal{L}_t}^*(p)\Big) < -\tau < 0$$
  onde $\text{Cost}_{\mathcal{L}}^*(p)$ é o tamanho mínimo do DAG equivalente na classe de equivalência do *e-graph* de $p$.

- **Experimento Toy Standalone (PyTorch CPU — `scratch/moonshot_toys/toy_hp8_egraph_mdl.py`):**
  - **Tarefa:** Síntese de expressões/programas em uma DSL tipada de listas e aritmética (e.g., `map/fold/add/mul` com comutatividade e associatividade) sobre 50 tarefas geradas de leis compostas; política neural pequena em PyTorch (MLP/GRU sobre tokens de especificação I/O) guiando busca com orçamento $B_{\max}$ antes e depois de 2 ciclos de extração *e-graph* $\Delta\text{MDL} < -\tau$, comparando contra: (1) busca uniforme sem política $\pi_\theta$ e (2) compressão sintática pura (estilo `LZ78` sem equivalência semântica em *e-graph*).
  - **Critério de Falsificação:** Se a biblioteca extraída via *e-graph* não reduzir os passos de geração (tokens/nós médios por solução) em $\ge 30\%$ nem superar a taxa de resolução sob mesmo orçamento $B_{\max}$ frente à síntese sem abstração e à extração puramente sintática, a hipótese é **rebaixada a `MORTO`**.

---

## 4. Verificação de Cobertura dos 5 Axiomas pelos 3 Sobreviventes

Os 3 núcleos depurados cobrem os 5 axiomas-alvo da IA sem sobreposição artificiosa e sem violar nenhum limite físico conhecido:

| Axioma-Alvo | Como os Sobreviventes Atacam o Axioma | Evidência de Base na Campanha |
|---|---|---|
| **(a) Pesos estáticos DRAM$\to$SRAM** | **`H-P5`** retira fatos discretos das matrizes densas `W_FFN` da DRAM para tabelas endereçadas em RAM/L2 (`0 MiB` VRAM); **`H-P8`** condensa padrões recorrentes em macros de biblioteca $\mathcal{L}_t$ reduzindo chamadas ao backbone | `T14 SDM-RAM` (`0 MiB` VRAM), `Onda 8 H2 Bank S` (`-830 MiB` VRAM) |
| **(b) Atenção $QK^\top$ ($O(T^2)$)** | **`H-P2`** substitui atenção quadrática por transporte associativo não-abeliano em $SU(2)\hookrightarrow SO(4)$ de custo $O(T)$ compatível com *WY-chunking*; **`H-P5`** substitui busca associativa $O(Md)$ por decodificação $O(N\log N + \text{nnz}(H))$ | `Onda 8 H4` (`8.585 tok/s`, `-41,06 FW_PPL`) |
| **(c) Petabytes $\to$ Leis compactas** | **`H-P8`** extrai sub-DAGs canônicos com $\Delta\text{MDL} < -\tau$ em *e-graphs* sobre DSLs verificáveis; **`H-P5`** codifica chaves discretas perto do limite de canal em grafos esparsos | `T19 MDL-Macro` (`3,84×` código) + `T4` (`100%`) |
| **(d) Geração 1-token-por-passo** | **`H-P8`** emite referências compactas a macros $\lambda \in \mathcal{L}_t$ que se desdobram deterministicamente em dezenas de tokens exatos no AST/código sem passar pelo modelo | `T19` (`27.008 -> 7.030` passos) |
| **(e) Separação treino/inferência ($\sim 20\text{ W}$)** | **`H-P5`** grava/corrige fatos novos por inserção direta na tabela endereçada por palavra-código sem tocar pesos; **`H-P8`** consolida novas abstrações $\mathcal{L}_t \to \mathcal{L}_{t+1}$ em fase offline sem *backprop* global | `T14 SDM-RAM` (`10K` fatos dinâmicos, `100%` recall) |

---

## 5. Encaminhamento Implacável para a Rodada 3 (Arquiteto de Hardware / Sistemas)

As 7 ideias mortas (`H-P1`, `H-P3`, `H-P4`, `H-P6`, `H-P7`, `H-P9`, `H-P10`) devem ser **permanentemente arquivadas no Cemitério Científico** sem alocar horas de GPU. Para a Rodada 3, o Arquiteto de Sistemas deve atacar exclusivamente os 3 sobreviventes depurados com três perguntas de engenharia real (`T4/L4/A100` + CPU):
1. **`H-P2` (`SU2-Chunk`):** Como empacotar a multiplicação associativa $4\times 4$ de $\rho(q_t) \in SO(4)$ dentro de um kernel Triton `chunk_64` para não sofrer a penalidade de $4\times$ registradores frente ao `SO(2)` da H4?
2. **`H-P5` (`Hadamard-Syndrome`):** Qual o orçamento exato de latência em C++/AVX2 (ou registradores GPU via `__shfl_sync` warp-level) para `WHT(N=256)` + `I=4` iterações Min-Sum + lookup `SDM-RAM` bater `< 30 μs/tok` sem contenção?
3. **`H-P8` (`Typed-EGraph-MDL`):** Como acoplar a política $\pi_\theta$ ao compilador *e-graph* em CPU (`Rust`/`egg` ou módulo C++) sem que o custo de extração anule o ganho de `3,84×` em tokens economizados no `llama-server`?
