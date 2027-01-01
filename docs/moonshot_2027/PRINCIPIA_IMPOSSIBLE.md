# PRINCIPIA IMPOSSIBLE — Síntese Adversarial Moonshot 2027

> **Missão:** Romper o gargalo de von Neumann e o paradigma Transformer padrão partindo de primeiros princípios (Física Estatística, Álgebra/Topologia, Teoria de Códigos, Dinâmica Não-Linear, Biologia Molecular e Teoria Algorítmica da Informação), filtrados por leis reais de conservação, limites de Shannon/Landauer, física do silício CMOS/GPU e pelo **Cemitério Científico** do repositório `LLM2-Lab`.  
> **Data:** `31/12/2026` · **Status:** **Debate Adversarial + Protótipos Executáveis em CPU Concluídos (`3/10` Sobreviventes Verificados, `7/10` Mortos Arquivados)**  
> **Artefatos de Origem (somente em `docs/moonshot_2027/` e `scratch/moonshot_toys/`):**  
> - `docs/moonshot_2027/debate_round1_polimata.md` (10 hipóteses radicais)  
> - `docs/moonshot_2027/debate_round2_cetico.md` (falsificação física e amputação cirúrgica)  
> - `scratch/moonshot_toys/toy_hp2_su2.py` · `toy_hp5_syndrome.py` · `toy_hp8_egraph_mdl.py`

---

## 1. Contexto e Metodologia Adversarial (Newton / Tesla / Gödel vs. Feynman / Shannon vs. Euler)

A arquitetura Transformer dominante colide simultaneamente com **cinco axiomas estruturais** que governam tanto o custo físico por token quanto a incapacidade de aprender continuamente sem retreino global:

| Código | Axioma Dominante Atacado | Custo Físico / Informacional Subjacente |
|---|---|---|
| **(a)** | **Pesos estáticos trafegados a cada token DRAM $\to$ SRAM** | Ler 32 bits da HBM/DRAM custa $\sim 5\text{–}20\text{ pJ/bit}$ ($\sim 160\text{–}640\text{ pJ}$), enquanto uma FMA `FP16` custa $\sim 0{,}2\text{ pJ}$ e uma soma `INT8` $\sim 0{,}03\text{ pJ}$ ($50\text{–}500\times$ dominado por movimento de bytes em `batch=1`). |
| **(b)** | **Atenção por produto escalar $QK^\top$** | Complexidade $O(T^2)$ em tempo/KV-cache ou estado linear recorrente de posto limitado ($\text{rank}(S)\le D$) incapaz de composição não-comutativa e sujeito a interferência $\propto \sqrt{M/D}$. |
| **(c)** | **Armazenamento estatístico de petabytes em vez de leis/programas executáveis** | Redundância paramétrica massiva em `W_FFN` para memorizar fatos discretos e padrões simbólicos equivalentes, sem certificado formal contra alucinação. |
| **(d)** | **Geração linear sequencial de 1 token por passo** | Desperdício de banda DRAM repetindo passagens inteiras da rede para emitir código, ASTs ou estruturas determinísticas previsíveis. |
| **(e)** | **Separação rígida entre treino e inferência (vs. regime contínuo $\sim 20\text{ W}$)** | Impossibilidade de inserir, corrigir ou consolidar novos fatos e abstrações locais entre sessões sem *backpropagation* global e sem esquecimento catastrófico. |

### 1.1 Protocolo Adversarial em Quatro Papéis e Base no Cemitério Científico

Nenhuma proposta pôde ignorar as lições empíricas já pagas com silício real no repositório (`VALIDATION.md` até a Onda 8 / Runtime v1.1 em `31/12/2026` e `docs/PRINCIPIA_LUMINA_THEORIES.md` Ondas 1–7B):

1. **Agente Polímata (Newton / Tesla / Gödel):** Gerou 10 hipóteses interdisciplinares (`H-P1` a `H-P10`) sem metáforas vagas, cada qual diagnosticando explicitamente por que mecanismos mortos anteriores falharam.
2. **Agente Físico Cético (Feynman / Shannon):** Submeteu cada hipótese à régua física e de silício (`sm_75`/`sm_80`/`sm_89`):
   - **Parede de latência de micro-kernel (`~12 μs/kernel`):** Na Onda 8 H1 (`d=512`, `T4`), `~220` micro-kernels/token consumiram `~2,65 ms` de `2,76 ms` (`~96%` do tempo), mascarando qualquer economia de banda em L2 (`−37,8 MiB` poupou apenas `0,112 ms`).
   - **Saturação de ALU no desempacotamento de bits (`H3 BPMQ`, Onda 8):** `uint8` $\to$ bit-planes saturaram a ALU inteira em `35,7–40,1 GB/s`, deixando o ciclo `BP-SSD` **`3,6×` mais lento (`0,275×`) e `+255,8%` mais caro em `mJ/tok`** que `Lumina-Q4` (`151–179 GB/s`).
   - **Armadilha `<10M` tokens (`T34b Haar-FFN`, Onda 7B):** Venceu com `−17,4%` PPL em `2,3M` tokens e **perdeu por `+9,9% FW_PPL` (`80,09` vs `72,86`) e `+11,7% WT_PPL`** ao saturar em `99,94M` tokens de `FineWeb-Edu`.
   - **Parede Iso-Byte (`rank(S) <= D`):** Matou `T12 Welch-DAM`, `T13 ECC-State` (`5%–17%` recall), `T48 Diff-CKDA` e estado complexo $\mathbb{C}^{d\times d}$ (derrotado por real iso-byte em $M>32$).
   - **Blindagem contra falsas vitórias de raciocínio/linearidade:** `T15 Koopman` (`~50%` paridade, `~1%` $S_5$), `T51 Watt-Maxwell` / `<think>` Quenching (`−35,0 pp` em `MATH-500`), `T6 SlowAstrocyticMLP` (`+0,36 BPB`), `T8 MPOLinear` (`6,38×` lento), `T37 K-FFT` (`109×` lento), `T9 FMM-Mixer` (`cos=0,075`), `T16 Poincaré` (`76,2%` vs `87,4%`), `T22 VOI-Tree` (`−10 pp`), `T24 Denoise-CoT` (`AUC 0,663`), `T42 CTAL` (`0,17×`), `ABSC Butterfly` (`5,15×` lento).
   - **Âncoras validadas do repositório:** `Onda 8 H4` (`WY-chunked`, `chunk_64`, `8.585 tok/s`, `−41,06 FW_PPL` em `15M` tok), `T14 SDM-RAM` (`100%` recall em `10K` fatos, `0 MiB` VRAM, `23,5 μs/tok` PCIe), `T4 Symbolic Offload` (`100%`, `36,05×` menos J/resolvido), `T23 Kolmogorov-Loop` (`46,67%`), `T26+T52 Neuro-CDCL + Jevons-TCAM` (`100%`, `2,89 ms` CPU), `T19 MDL-Macro LZ78` (`3,842×` em código).
3. **Agente Matemático & Prototipador (Euler):** Formalizou equações fechadas exatas, análise assintótica (bytes DRAM, complexidade em $T$, capacidade) e implementou **3 experimentos standalone em Python/PyTorch CPU** (`scratch/moonshot_toys/`) com *asserts* estritos de finitude e metas quantitativas de falsificação.
4. **Agente Curador (este documento):** Consolida as 7 ideias mortas, as 3 invenções sobreviventes com seus números exatos observados em CPU, os primeiros experimentos concretos em GPU (`L4`/`A100`) e a síntese arquitetural para 2030.

---

## 2. Mapa das Ideias Mortas (Cemitério do Debate Adversarial)

Sete das dez propostas originais foram **falsificadas na Rodada 2 (`MORTO`)** e arquivadas permanentemente sem alocação de horas de GPU.

| ID | Hipótese | Domínio | Motivo Primário da Falsificação (Física / Informação / Silício) | Precedente no Cemitério |
|---|---|---|---|---|
| **H-P1** | `SRF-Fold` | Termodinâmica / Dobramento Proteico | CMOS sem recuperação adiabática de carga ($10^8\times$ acima de Landauer); variância de Jarzynski explode ($e^{\beta^2\sigma_W^2}$); $\bmod 2^b$ + `round()` destroem suavidade $C^2$ do EqProp; $K$ passos batem em `12 μs/kernel` | `T1 Morpho-ODE L=16`, `T31 RevNet-L8`, `T51` |
| **H-P3** | `Sheaf-Hodge` | Topologia Algébrica | Construir $(V,E)$ em texto livre reintroduz $O(T^2)$ ou janela local rígida; `gather/scatter` + `atomicAdd` + Householder curto rendem `<5%` Tensor Core; Hodge linear $L_{\mathcal{F}}$ é cego a contradições não-lineares | `T8`, `T37`, `T24`, superado por `T26+T52` |
| **H-P4** | `Trop-Compile` | Álgebra Tropical ($\mathbb{R}_{\max}$) | Tensor Cores não possuem `(max, +)` (`16–30×` menor throughput SIMT); DRAM (`5–20 pJ/bit`) domina FMA (`0,2 pJ`, economia `<0,5%`); explosão $O(2^{d_{\text{eff}}})$ de células poliédricas gera `~100%` *cache miss*; gradiente 1-esparso mata unidades | `H3 BPMQ`, `T10 Trop-Branch` |
| **H-P6** | `CRN-Toehold` | Biologia Molecular (CRNs / DSD) | Reações esparsas suporte $\le 4$ causam divergência de warp e contenção de `atomicAdd`; ODE *stiff* força $\Delta t$ minúsculo (`12 μs/kernel`); *fan-in* $\le 4$ não mistura como FFN; autocatálise colapsa por exclusão competitiva | `T6 SlowAstrocyticMLP`, `T8`, `T37` |
| **H-P7** | `MERA-RG` | Matéria Condensada (RG / MERA) | **Teorema No-Go Causal-Ortogonal:** $u_s \in O(2d)\cap\text{Causal} \implies u_s = \text{diag}(A,D)$ (zero *disentangling*); isometria $2d\to d$ descarta $\dim\ker(w_s)=d$ por escala ($O(d\log T)$ total); fronteira diádica *brick-wall* | `T9 FMM-Mixer`, `T34b Haar-FFN` |
| **H-P9** | `Lax-Soliton` | PDEs Integráveis (Toda-Lax) | Paradoxo da integrabilidade: espectro conservado proíbe apagar ruído/distratores (inteligência requer contração *many-to-one*); QR tridiagonal por Givens tem caminho crítico sequencial $O(T)$ anti-Tensor-Core; capacidade $2T-1$ insuficiente | `T15 Koopman`, `T48 Diff-CKDA` |
| **H-P10** | `ZX-Rewrite-Net` | Cálculo ZX / Predictive Coding | Não-linearidades (`ReLU²`/`SiLU`) quebram exatamente a bi-álgebra de Frobenius; Gottesman-Knill não vale em $\mathbb{R}^d$ contínuo; minimizar *treewidth* é NP-difícil; relaxação PCN iterativa bate em `12 μs/kernel` | `ABSC`, `T8`, `T42 CTAL` |

### 2.1 Autópsia Técnica dos Descartes Críticos

- **`H-P1` (`SRF-Fold`) — A Ilusão da Reversibilidade em CMOS Irreversível:** Em hardware CMOS digital padrão (`T4`/`L4`/`A100`/x86), cada chaveamento drena $C V^2 \sim 10^{-13}\text{–}10^{-12}\text{ J}$ para o terra ($\sim 10^8\times$ acima de $k_B T \ln 2 \approx 2{,}87\times 10^{-21}\text{ J}$). Executar $K$ passos de Störmer-Verlet para "economizar energia" na inferência *multiplica* a energia de chaveamento por $\sim K\times$. Somado a isso, o estimador de Jarzynski sofre variância $\text{Var}(e^{-\beta W}) \approx e^{\beta^2 \sigma_W^2} - 1$ ($\sigma_W^2 \propto B d$), enquanto $(p - \text{round}(\dots))\bmod 2^b$ cria saltos de serra que invalidam a condição $C^2$ do Equilibrium Propagation. Além disso, pelo Teorema de Liouville ($|\det J|=1$), resfriar o momento exige registradores *ancilla* de tamanho $O(KBd)$ — recriando a própria fita de ativações em DRAM.
- **`H-P3` (`Sheaf-Hodge`) & `H-P6` (`CRN-Toehold`) & `H-P10` (`ZX-Rewrite-Net`) — A Parede SIMT/Tensor Core e a Não-Linearidade:** Todas subestimaram a assimetria física das GPUs modernas (`65–312 TFLOP/s` em Tensor Core vs. `8–19 TOP/s` em ALU SIMT) e o custo de acessos irregulares (`gather/scatter`, `atomicAdd`, *stiff ODE* e relaxação iterativa). Em `H-P10`, qualquer função de ativação não-linear (`ReLU²`, `SiLU`) rompe a lei bi-algébrica de Frobenius e impede a redução de *treewidth* em grafos profundos; em `H-P3`, o Laplaciano de Feixe $L_{\mathcal{F}} = \delta^\top\delta$ detecta apenas obstruções lineares, ficando atrás de verificadores discretos exatos (`T26+T52`, `100%` em `2,89 ms`).
- **`H-P4` (`Trop-Compile`) — Economia <0,5% e Explosão de Cartas:** Remover FMAs (`0,2 pJ`) mantendo leituras `INT8` da HBM (`40–160 pJ`) economiza menos de `0,5%` da energia total, mas troca Tensor Cores por instruções escalares `(max, +)` `16–30×` mais lentas. Além disso, mesmo com apenas $d_{\text{eff}} = 30$ hiperplanos ativos independentes, o politopo de Newton se fragmenta em $2^{30} > 10^9$ células $\mathcal{P}_m$, destruindo a localidade da *Polyhedral Chart Cache*.
- **`H-P7` (`MERA-RG`) — Teorema No-Go Causal-Ortogonal:** Escrevendo o *disentangler* sobre pares adjacentes $(x_{2i-1}, x_{2i})$ em blocos $2\times 2$:
  $$u_s = \begin{pmatrix} A & C_{12} \\ B & D \end{pmatrix} \in O(2d_{\text{sub}})$$
  Causalidade estrita exige que a saída em $2i-1$ não dependa da entrada futura $2i$, logo $C_{12} = 0$. Impondo ortogonalidade ($u_s^\top u_s = I_{2d_{\text{sub}}}$), obtém-se $D^\top D = I$ (logo $D$ invertível) e $B^\top D = 0 \implies B = 0$. Portanto, **$u_s = \text{diag}(A, D)$**: qualquer *disentangler* causal e ortogonal tem mistura inter-token **identicamente nula**. Sem *disentangling*, as isometrias $2d \to d$ descartam metade da informação ($\dim\ker(w_s)=d$) a cada escala, limitando o cone causal a $O(d\log_2 T)$ graus de liberdade e sofrendo artefatos *brick-wall* nas fronteiras $2^k-1 \mid 2^k$.
- **`H-P9` (`Lax-Soliton`) — Paradoxo da Integrabilidade:** Conservar exatamente $\det(L - \lambda I) = \text{const}$ impede o sistema de descartar ruído: todo token irrelevante injeta um sóliton eterno $\lambda_{\text{ruído}}$ que distorce a fase de todas as colisões futuras. Em silício, a fatoração QR tridiagonal por rotações de Givens tem caminho crítico sequencial $O(T)$ anti-Tensor-Core.

---

## 3. As 3 Invenções Sobreviventes (`SU2-Chunk`, `Hadamard-Syndrome`, `Typed-EGraph-MDL`)

As três sobreviventes passaram por **amputação cirúrgica** das premissas antifísicas na Rodada 2 e tiveram seu núcleo matemático validado em CPU PyTorch (`scratch/moonshot_toys/`) com **código de saída `0` e zero NaNs/Infs**.

### Resumo de Cobertura dos 5 Axiomas

| Invenção Sobrevivente | Axiomas Quebrados | Mecanismo Central | Script CPU Validado |
|---|---|---|---|
| **1. `SU2-Chunk` (`H-P2`)** | **(b)** | Transporte associativo não-abeliano $SU(2)\hookrightarrow SO(4)$ compatível com *WY-chunking* em $O(T)$ | `scratch/moonshot_toys/toy_hp2_su2.py` |
| **2. `Hadamard-Syndrome` (`H-P5`)** | **(a), (b), (c), (e)** | Decorrelação WHT ($N \le d$) + LDPC *Normalized Min-Sum* + certificado $H\hat{c}\equiv 0 \pmod 2$ + `SDM-RAM` | `scratch/moonshot_toys/toy_hp5_syndrome.py` |
| **3. `Typed-EGraph-MDL` (`H-P8`)** | **(c), (d), (e)** | Síntese neural-guiada ($\pi_\theta$, Levin truncado) em DSL tipada + *E-Graph* + promoção $\Delta\text{MDL} < -\tau$ | `scratch/moonshot_toys/toy_hp8_egraph_mdl.py` |

---

### 3.1 Sobrevivente 1: `SU2-Chunk` (Derivada de `H-P2`)

#### Amputação vs. Brecha Matemática e Axiomas Quebrados
- **O que foi amputado:** (i) A ODE iterativa contínua $\dot{U}_i$ com termo quártico $\kappa_2$ em tempo de inferência (criava mínimos *spin-glass* e latência sequencial em `batch=1`); (ii) qualquer alegação de quebrar o limite de Shannon por byte em *Overload Recall* aleatório ou de representar $S_5$ ($S_5 \not\subset SU(2)$).
- **A brecha que sobreviveu:** A **Onda 8 H4** validou o transporte unitário `WY-chunked` em $SO(2)$ (`8.585 tok/s`, `−41,06 FW_PPL`), mas $SO(2)$ é **abeliano** ($R(\theta_1)R(\theta_2)=R(\theta_2)R(\theta_1)$), logo cego à ordem de operadores não-comutativos ($AB \neq BA$). O grupo $SU(2) \cong \mathbb{S}^3$ é o menor grupo de Lie compacto não-abeliano, e sua **representação adjunta bilateral** $\Lambda(q) = \rho_L(q)\rho_R(q^\dagger) \in SO(4)$ elimina a ambiguidade de dupla cobertura ($q_s^2 = -1$ em $SU(2)$ mapeia para $\Lambda(q_s)^2 = +I_4$, crucial para reflexões em $S_3 \subset SO(3)$!) mantendo associatividade exata para *WY-chunking* em blocos $4\times 4$ reais.
- **Axioma quebrado:** **(b)** — substitui atenção $QK^\top$ ($O(T^2)$) por estado recorrente $O(T)$ genuinamente não-comutativo sem LayerNorm sobre o estado.

#### Equações Fechadas Exatas (`scratch/moonshot_toys/toy_hp2_su2.py`)
Para passo $t \in \{1,\dots,T\}$, cabeça $h \in \{1,\dots,H\}$ ($H=4$), $d_s = d_k/4 = 2$ blocos quaterniônicos por cabeça ($d_k = d_v = 8$, $\epsilon = 10^{-6}$):

1. **Projeção e Normalização Quaterniônica na Esfera Unitária:**
   $$\tilde{q}_{t,h,r} = W_{q,\text{trans}}^{(h,r)} x_t \in \mathbb{R}^4, \qquad q_{t,h,r} = \frac{\tilde{q}_{t,h,r}}{\sqrt{\|\tilde{q}_{t,h,r}\|_2^2 + \epsilon^2}} = (w, x, y, z)$$
2. **Transporte Adjunto Bilateral $SU(2) \to SO(3) \hookrightarrow SO(4)$:**
   $$\rho_L(q) = \begin{pmatrix} w & -x & -y & -z \\ x & w & -z & y \\ y & z & w & -x \\ z & -y & x & w \end{pmatrix}, \qquad \rho_R(q^\dagger) = \begin{pmatrix} w & x & y & z \\ -x & w & -z & y \\ -y & z & w & -x \\ -z & -y & x & w \end{pmatrix}$$
   $$\Lambda(q) = \rho_L(q)\rho_R(q^\dagger) \in SO(4), \qquad \Lambda_{t,h} = \text{blkdiag}\big(\Lambda(q_{t,h,1}), \dots, \Lambda(q_{t,h,d_s})\big) \in SO(4)^{d_s}$$
   Satisfazendo $\Lambda(q_1 q_2) = \Lambda(q_1)\Lambda(q_2)$, $\Lambda(q)^\top \Lambda(q) = I_4$, $\det \Lambda(q) = +1$ e $\Lambda(-q) = \Lambda(q)$.
3. **Mapa de Características de 2º Harmônico Limitado ($\phi_{\text{poly}}: \mathbb{R}^{d_k/2} \to \mathbb{R}^{d_k}$):**
   $$\phi_{\text{poly}}(u) = \frac{1}{\sqrt{2}}\left[\frac{u}{\sqrt{\|u\|_2^2 + \epsilon^2}};\; \frac{u \odot u}{\sqrt{\|u \odot u\|_2^2 + \epsilon^2}}\right] \in \mathbb{R}^{d_k}$$
4. **Estado Inicial Ortogonal Não-Nulo, Portas e Recorrência (Sem LayerNorm em $S_{t,h}$):**
   Com $S_{0,h} = I_{d_k \times d_v}$ ($\|S_{0,h}\|_F = \sqrt{8} \approx 2{,}8284$), $\gamma_{t,h} \equiv 1$ nas $2$ cabeças *Action* e $\gamma_{t,h} = \sigma(W_{\gamma,h} x_t + b_\gamma)$ nas demais ($b_\gamma = 3{,}0$), e $\beta_{t,h} = \sigma(W_{\beta,h} x_t + b_\beta)$ ($b_\beta = -7{,}0$):
   $$\tilde{\Lambda}_{t,h} = \gamma_{t,h}\Lambda_{t,h}, \qquad U_{t,h} = \beta_{t,h}\big(\phi_{\text{poly}}(k_{t,h}) v_{t,h}^\top\big)$$
   $$S_{t,h} = \tilde{\Lambda}_{t,h} S_{t-1,h} + U_{t,h} \in \mathbb{R}^{d_k \times d_v}, \qquad y_{t,h} = S_{t,h}^\top \phi_{\text{poly}}(q_{\text{read},t,h}) \in \mathbb{R}^{d_v}$$
5. **Varredura Associativa `WY-Chunked` (Bloco $B = 16$, Hillis-Steele Intra-Chunk):**
   Definindo produtos cumulativos $P_{a:b} = \prod_{j=a}^b \tilde{\Lambda}_j$ no bloco $[t_0, t_0+B)$:
   $$S_{t_0+r} = P_{t_0:t_0+r} S_{t_0-1} + \sum_{j=t_0}^{t_0+r} P_{j+1:t_0+r} U_j$$

#### Análise Assintótica
- **Complexidade de Contexto:** Tempo $O\big(T \cdot H (d_s \cdot 16 + d_k d_v)\big)$ com *prefill* paralelo em blocos de span $O(\log B)$ (Hillis-Steele) + varredura entre fronteiras de bloco $O(T/B)$; memória de inferência **$O(1)$ em $T$** ($O(H d_k d_v)$ de estado fixo, zero KV-cache).
- **Bytes Movidos da DRAM por Token (`batch=1`):** $O(H d_k d_v \cdot b_{\text{state}} + P_{\text{proj}}\cdot b_{\text{wt}})$ — independente do comprimento de contexto $T$ (vs. $O(T d)$ em atenção $QK^\top$).
- **Capacidade Expressiva / Armazenamento:** Limitada estritamente pelo orçamento de Shannon do tensor de estado ($4 H d_k d_v$ bytes em FP32; aqui $256$ floats = `1.024` bytes/camada), porém eleva a classe algébrica de grupos abelianos ($SO(2)$) para **subgrupos finitos e contínuos não-abelianos de $SO(3) \cong SU(2)/\{\pm I\}$** (como $S_3 \cong D_3$, $A_4$, $S_4$).

#### Resultados Empíricos Reais em CPU (`scratch/moonshot_toys/toy_hp2_su2.py`)
Modelo recorrente estrito de **1 camada**, treinado em $T_{\text{train}}=32$ (`230` passos `AdamW`, `batch=32`, composição cumulativa no grupo $S_3$), avaliado em $T=32$, **$4\times$ OOD ($T=128$)**, pares permutados $AB \neq BA$ em $T=128$ e estresse de norma até $T=256$, comparando três geometrias sob exatamente o mesmo tensor de estado `[4, 8, 8]` (`256` floats/camada):
- **Execução:** `53.285s` em CPU, **exit `0`**, **zero NaNs/Infs**.
- **Paridade `WY-chunk` ($B=16$) vs. sequencial:** `wy_chunk_max_err = 8.4937e-07` (init) e `trained_wy_chunk_max_err = 1.2517e-06` (pós-treino, bem abaixo do corte `1e-5`).

| Variante (`state_shape=[4,8,8]`) | `acc_t32` (ID) | `acc_t128_ood` ($4\times$) | `ab_ba_swap_acc_t128` | `ab_ba_final_acc_t128` | `init_steady_norm` | `max_norm_t128` (`ratio`) | `max_norm_t256` (`ratio`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`su2_chunk`** *(nosso)* | **`100.0%`** (`1.0`) | **`98.91%`** (`0.9891`) | **`96.88%`** (`0.9688`) | **`90.62%`** (`0.9062`) | `2.8284` | `5.158` (`1.8236×`) | `7.8045` (`2.7593×`) |
| `so2_abelian` *(ref H4)* | `39.70%` (`0.397`) | `34.07%` (`0.3407`) | `7.03%` (`0.0703`) | `0.0%` (`0.0`) | `2.8284` | — (`1.1132×`) | — |
| `real_linear` *(irrestrito)* | `99.78%` (`0.9978`) | `98.14%` (`0.9814`) | — | — | `2.8284` | `1.0769e12` (`3.8073e11×`) | `3.6292e23` (`1.2831e23×`) |

**Diagnóstico empírico:** `su2_chunk` supera `so2_abelian` por **`+64,84 pp`** em $4\times$ OOD (`98.91%` vs `34.07%`) mantendo norma rigorosamente limitada sem LayerNorm (`2.7593×` em $T=256$), enquanto `real_linear` sem projeção ortogonal explode catastroficamente para `3.6292e23` em $T=256$ (inviável em `FP16`/`BF16` real).

#### Primeiro Experimento Real em GPU (`L4` / `A100`)
- **Configuração e Dimensões:** Backbone `65M` (`dim=512, L=12, n_heads=8, hidden=1536, seq=512, V=50.257`), arquitetura híbrida **`3:1` (`9L SU2-Chunk + 3L Global`)** alinhada à **Onda 8 H4**, usando blocos $d_s=16$ (`d_k=64`, $16$ blocos $SO(4)$ por cabeça) com $25\%$ das cabeças em modo *Action* ($\gamma \equiv 1$, transporte dependente de conteúdo) e $75\%$ em modo *Angle* ($\gamma_t \in (0,1)$).
- **Estratégia de Kernel Triton:** Kernel único fundido `chunk_64` em `BF16` (acumulador/estado em `FP32` nos registradores) mantendo o vetor quaterniônico unitário $q \in \mathbb{R}^4$ durante a redução por blocos para evitar materializar matrizes $64\times 64$ na SRAM; usar Tensor Cores apenas nos produtos de escrita/leitura $k v^\top$ e $S^\top q_{\text{read}}$, eliminando o gargalo de `220` micro-kernels.
- **Baselines & Protocolo de Saturação:** Comparar contra `baseline_dense_bpe` (`72,86 FW_PPL` em `100M` tok) e **`h4_sack_top3` (`SO(2)` oficial da Onda 8 H4)** na bateria **completa de `100M+` tokens únicos em `FineWeb-Edu`** (regra anti-falso-positivo de `T34b Haar-FFN`) + avaliação OOD `WikiText-103` + `RULER` + *State-Tracking* não-abeliano ($S_3$/código). Medir via NVML: `tok/s`, `mJ/tok`, `EDP` e `peak_vram`.
- **Critério Explícito de *Kill-Switch*:**
  1. Se `SU2-Chunk` em `100M+` tokens não empatar ou superar `h4_sack_top3` em `FW_PPL` / `WT_PPL` (ou perder por `> +1,5%` PPL), **ou**
  2. Se em `batch=1` (`T=4K–16K`) ou *prefill* o consumo `mJ/tok` e `EDP` forem piores que `> 1,35×` frente ao `SO(2)` H4 devido à pressão de registradores do bloco $4\times 4$, **matar** a substituição global e restringir $SU(2)$ apenas a $1\text{–}2$ cabeças especializadas de rastreamento de estado.

---

### 3.2 Sobrevivente 2: `Hadamard-Syndrome` (Derivada de `H-P5`)

#### Amputação vs. Brecha Matemática e Axiomas Quebrados
- **O que foi amputado:** (i) Projeção linear para $N \gg d$ (que cria ruído correlacionado de posto $\le d$, viola canal sem memória e colapsa em *trapping sets*); (ii) diferenciação ponta-a-ponta com STE através de decodificação de lista Polar SCL.
- **A brecha que sobreviveu:** Trabalhar em **$N = 2^k \le d$** com a **Transformada Rápida de Walsh-Hadamard (WHT)** ortogonal ($O(N \log N)$, zero multiplicações) espalha *outliers* concentrados ou rajadas adversariais uniformemente sobre todos os $N$ canais. Separar o canal contínuo da armazenagem — codificando chaves válidas como **palavras-código de um grafo LDPC regular esparso $(d_v=3, d_c=6)$** com recuperação via *Normalized Min-Sum* ($I=5$) e **abstenção dura por síndrome $H\hat{c}\equiv 0 \pmod 2$** antes do acesso $O(1)$ em tabela `SDM-RAM` — **rompe a parede $\text{rank}(S) \le N$** (`M = 8N` fatos com `0%` de alucinação OOD!).
- **Axiomas quebrados:** **(a)** move memória factual de `W_FFN` em DRAM/VRAM para grafo esparso em L1/registradores + RAM *pinned*; **(b)** substitui busca $O(M \cdot N)$ por decodificação $O(N\log N + I d_v N)$ independente de $M$; **(c)** armazena chaves perto da capacidade de canal; **(e)** insere e corrige fatos em $O(1)$ sem retreinar pesos.

#### Equações Fechadas Exatas (`scratch/moonshot_toys/toy_hp5_syndrome.py`)
Parâmetros do código: $N = 128$, $P = 64$, $K_{\text{eff}} = 64$, matriz de paridade regular $(d_v=3, d_c=6)$ sem ciclos de comprimento 4 (`girth_min = 6`, `c6_proxy = 1686`) e geradora $G \in \mathbb{F}_2^{64\times 128}$ satisfazendo $H G^\top \equiv \mathbf{0} \pmod 2$.

1. **Codificação de Fatos Não-Nulos e Chave Rotacionada por WHT:**
   Para cada um dos $M = 8N = 1{,}024$ fatos distintos com mensagem não-nula $u_m \in \mathbb{F}_2^{64} \setminus \{\mathbf{0}\}$:
   $$c_m = (u_m G) \bmod 2 \in \mathbb{F}_2^N \setminus \{\mathbf{0}\}, \qquad b_m = 1 - 2c_m \in \{+1, -1\}^N$$
   Usando a WHT ortonormal $W_N = \frac{1}{\sqrt{N}} H_N^{\text{unnorm}}$ ($W_N^2 = I_N$):
   $$k_m = \frac{1}{\sqrt{N}} W_N b_m = \frac{1}{N} H_N^{\text{unnorm}} b_m \in \mathbb{R}^N, \qquad \|k_m\|_2 = 1$$
   A tabela exata armazena `Table[bytes(c_m)] = v_m` ($v_m \in \mathbb{R}^{128}$, norma unitária).
2. **Re-escalonamento, Clamping Pré-WHT e Estimação Pós-Clamp de $\hat{\sigma}^2_{\text{eff}}$:**
   Dada uma consulta $h_{\text{query}} \in \mathbb{R}^N$ no espaço de chaves unitárias:
   $$h_{\text{scaled}} = \sqrt{N}\, h_{\text{query}}, \qquad h_{\text{clip}} = \text{clip}\big(h_{\text{scaled}},\; -1{,}8,\; 1{,}8\big)$$
   A variância efetiva é estimada **após o *clamp*** (evitando que picos extremos atenuem as LLRs iniciais):
   $$\hat{\sigma}^2_{\text{eff}} = \text{clip}\!\left(\frac{1}{N}\|h_{\text{clip}}\|_2^2 - 1,\; \max(\sigma_{\text{floor}}^2, 0{,}20),\; 1{,}0\right)$$
   $$y_{\text{wht}} = W_N h_{\text{clip}}, \qquad \ell_v^{(0)} = \text{clip}\!\left(\frac{2}{\hat{\sigma}^2_{\text{eff}}}\, y_{\text{wht},v},\; -20{,}0,\; 20{,}0\right)$$
3. **Belief Propagation *Layered Normalized Min-Sum* ($I = 5$, $\alpha = 0{,}75$):**
   Inicializa $L_{\text{post}} \leftarrow \ell^{(0)}$ e $m_{c\to v} \leftarrow 0$. A cada iteração $1 \dots I$ e para cada nó de paridade $c = 0 \dots P-1$:
   $$m_{v\to c} = L_{\text{post},v} - m_{c\to v}^{\text{old}}, \qquad s_{v} = \begin{cases}+1 & m_{v\to c} \ge 0 \\ -1 & m_{v\to c} < 0\end{cases}$$
   $$m_{c\to v}^{\text{new}} = \alpha \left(\prod_{v'\in \mathcal{N}(c)\setminus v} s_{v'}\right) \min_{v'\in \mathcal{N}(c)\setminus v} \big|m_{v'\to c}\big|$$
   $$L_{\text{post},v} \leftarrow L_{\text{post},v} + \big(m_{c\to v}^{\text{new}} - m_{c\to v}^{\text{old}}\big)$$
4. **Certificado Algébrico Endurecido e *Fallback* de Apagamento de Picos Guiado por Síndrome:**
   $$\hat{c}_v = \mathbf{1}\big[L_{\text{post},v} < 0\big], \qquad \text{parity\_ok} \iff \big((H \hat{c}) \bmod 2 == \mathbf{0}\big)$$
   $$\text{cert\_ok} \iff \text{parity\_ok} \;\land\; \big(\|h_{\text{query}}\|_2 \ge 0{,}25\big) \;\land\; \left(\sum_{v=1}^N \hat{c}_v > 0\right) \;\land\; \left(\frac{1}{N}\sum_{v=1}^N |L_{\text{post},v}| \ge 0{,}5\right)$$
   Estritamente nas consultas que falham `cert_ok`, executa-se um *fallback* algébrico sequencial de apagamento de *outliers* extremos ($\tau_{\text{erase}} \in \{2{,}8,\; 2{,}3\}$):
   $$h_{\text{next},j} = \begin{cases} 0 & |h_{\text{scaled},j}| > \tau_{\text{erase}} \\ \text{clip}(h_{\text{scaled},j},\; -1{,}8,\; 1{,}8) & \text{caso contrário} \end{cases}$$
   recalculando $\hat{\sigma}^2_{\text{eff}}$, $W_N h_{\text{next}}$, Min-Sum BP e `cert_ok`. Retorna `Table[bytes(c_hat)]` **se e somente se** `cert_ok` for verdadeiro e `bytes(c_hat)` existir em `Table`; caso contrário, emite `ABSTAIN`.

#### Análise Assintótica
- **Complexidade de Consulta:** $O(N \log N + I \cdot d_v N)$ — **estritamente $O(1)$ em relação ao número de fatos $M$** (vs. $O(M \cdot N)$ da busca por produto escalar/LSH).
- **Bytes Movidos da DRAM por Token:** O grafo de Tanner esparso ($d_v N = 384$ arestas para $N=128$, ou $1.536$ para $N=512$) reside inteiramente em L1/registradores; ocorre apenas **1 leitura pontual** em tabela *hash* `SDM-RAM` ($O(d_{\text{val}})$ bytes de payload em RAM *pinned*, **`0` tráfego de pesos em VRAM**).
- **Capacidade de Armazenamento:** $|\mathcal{C}| = 2^{64} - 1$ palavras-código não-triviais endereçáveis em $N=128$, superando amplamente a parede linear $\text{rank}(S) \le 128$ (testado a $M = 8N = 1{,}024$ fatos com margem exponencial de capacidade livre).

#### Resultados Empíricos Reais em CPU (`scratch/moonshot_toys/toy_hp5_syndrome.py`)
Condições adversariais (`seed = 42`): $M = 1{,}024$ fatos ($8N$), ruído gaussiano $\sigma = 0{,}22$ somado a *outliers* concentrados de amplitude $\pm 2{,}5$ em $s \in [10, 12]$ coordenadas (locais a vizinhanças de paridade ou contíguos) e estresse extremo ($s=12$, amplitude $\pm 4{,}0$), mais $200$ consultas falsas OOD unitárias, $4$ consultas OOD degeneradas (`zeros`, `ones/sqrt(128)`, `ones`, `-ones/sqrt(128)`) e inserção dinâmica de $64$ fatos novos sem retreino:
- **Execução:** `3.239s` em CPU, **exit `0`**, **zero NaNs/Infs**.

| Método / Ablação | ID Recall (`check_local`) | ID Recall (`contiguous`) | ID Extremo (`s=12, amp=4.0`) | OOD Parity FPR / Alucinação | OOD Degenerado FPR / Alucinação | Inserção Dinâmica (Limpo / Ruidoso) |
|---|---:|---:|---:|---:|---:|---:|
| **`hadamard_syndrome`** *(nosso)* | **`97.67%`** (`0.9767`) | **`96.67%`** (`0.9667`) | **`94.33%`** (`0.9433`) | **`0.0%` / `0.0%`** | **`0.0%` / `0.0%`** | **`100.0%` / `100.0%`** (`1.0` / `1.0`) |
| `ecc_state_linear` *($S=\sum v_m k_m^\top$)* | `39.33%` (`0.3933`) | — | — | `—` / `100.0%` | — | — |
| `lsh_nn_no_parity` *(sem LDPC nem $H\hat{c}=0$)* | `100.0%` (`1.0`) | — | — | `—` / `100.0%` | — | — |
| `ldpc_no_hadamard` *(sem WHT nos outliers)* | `46.67%` (`0.4667`) | — | — | — | — | — |

**Diagnóstico empírico:** Sem WHT (`ldpc_no_hadamard`), os *outliers* locais saturam vizinhanças do grafo de Tanner e derrubam o recall para `46.67%` (`-51.00 pp`); sem paridade (`lsh_nn_no_parity`), o sistema alucina `100%` das consultas OOD; com a matriz linear `ecc_state_linear`, a interferência $\sqrt{M/N}$ em $M=8N$ derruba o recall para `39.33%` e alucina `100%` em OOD. Com o certificado endurecido (energia mínima, palavra-código não-nula, margem de LLR e apagamento guiado por síndrome), `hadamard_syndrome` atinge **`97.67%`** / **`96.67%`** (`94.33%` no regime extremo `s=12, amp=4.0`), **`0.0%` de alucinação em OOD padrão e degenerado**, e **`100.0%` de gravação instantânea**.

#### Primeiro Experimento Real em GPU (`L4` / `A100`)
- **Configuração e Dimensões:** Integrar `Hadamard-Syndrome` como módulo lateral de memória episódica gravável no lugar do hash bruto de **`Onda 8 H2` (`AGRE-Offload Bank S`, `65M` `L=12, d=512`, código $N=256, K_{\text{eff}}=128$, `M = 134M` entradas ou sub-bancos de $M=100\text{K}$ fatos em RAM *pinned*)**.
- **Estratégia de Kernel (GPU Warp-Level + C++/AVX2 Host):** Na GPU (`L4`/`A100`), executar a projeção $d \to N=256$, o *clamp* e a WHT em **registradores de warp via `__shfl_xor_sync`** (zero ida à DRAM para WHT), rodar `I=5` iterações Min-Sum em L1/shared memory, e despachar apenas o inteiro de palavra-código $\hat{c}$ (32 bytes) quando $H\hat{c}=0$ para leitura assíncrona em RAM *pinned* via C++ (`< 25 μs/tok`, eliminando o overhead de `+1,74 ms` Python visto na Onda 8 H2 Fase A).
- **Baselines & Protocolo:** Comparar contra `baseline_dense_bpe` (`65M`), `agre_65m_134m_ram` (hash sem correção de erro) e `sdm_ram` (`T14`), avaliando: (1) perda `FineWeb-Edu` (`100M+` tokens) + OOD `WikiText-103`, (2) *Zero-Retrain Fact Injection* ($10\text{K}$ fatos novos sob perturbação nas ativações), (3) taxa de alucinação em perguntas inexistentes, e (4) `tok/s`, `mJ/tok` NVML e `peak_vram` em `batch=1`.
- **Critério Explícito de *Kill-Switch*:**
  1. Se o overhead C++/CUDA de WHT + BP + leitura *pinned* exceder **`50 μs/tok`** em `batch=1` na `L4`, **ou**
  2. Se a projeção contínua aprendida no modelo real gerar erros correlacionados que reduzam a taxa de acerto com síndrome válida para `< 85%` (ou `FPR_OOD > 5%`) após alinhamento, **matar** o endereçamento direto por vetor contínuo e restringir o decodificador LDPC apenas a pistas simbólicas/n-gramas discretizados.

---

### 3.3 Sobrevivente 3: `Typed-EGraph-MDL` (Derivada de `H-P8`)

#### Amputação vs. Brecha Matemática e Axiomas Quebrados
- **O que foi amputado:** (i) Complexidade de Kolmogorov $K(x)$ incomputável e enumeração universal de Solomonoff sobre linguagens Turing-completas; (ii) aplicação direta a prosa natural aberta e percepção ambígua sem oráculo formal.
- **A brecha que sobreviveu:** Em domínios formais/verificáveis (álgebra, ASTs, código tipado, física SI, JSON), substituir a compressão puramente sintática de `T19 MDL-Macro (LZ78)` por um **E-Graph com saturação de igualdade limitada** sobre uma DSL tipada unifica expressões semanticamente idênticas mas sintaticamente distintas (ex.: $(x+y)(y+x)$ e $x^2 + 2xy + y^2$, ou $y(y+1)$ e $y^2 + y$). Isso torna o critério $\Delta\text{MDL}$ **exato e computável em tempo polinomial na CPU**, alimentando uma política neural compacta $\pi_\theta$ em busca de Levin truncada em regime *wake-sleep*.
- **Axiomas quebrados:** **(c)** comprime derivações verificadas em macros $\mathcal{L}_t$ em vez de memorizá-las nos pesos; **(d)** emite 1 símbolo de macro que se expande deterministicamente em uma sub-AST inteira sem novas passagens neurais; **(e)** evolui $\mathcal{L}_t \to \mathcal{L}_{t+1}$ entre sessões sem retreinar um backbone gigante.

#### Equações Fechadas Exatas (`scratch/moonshot_toys/toy_hp8_egraph_mdl.py`)
1. **DSL Tipada $\mathcal{L}_0$ e E-Graph Determinístico $G = (U, \text{hashcons}, \mathcal{C})$:**
   Primitivas tipadas `Int`: folhas `{x, y, 0, 1, 2}`, unárias `{sq, neg, inc}`, binárias `{add, mul}`, mais macros promovidas $m_j$. A estrutura `EGraph` usa dicionários ordenados por inserção (`Dict[ENode, None]`) e iteração explicitamente ordenada (`sorted`) em `rebuild`, `ematch_all` e `compute_eclass_costs`, garantindo determinismo bit-a-bit independente de `PYTHONHASHSEED` (verificado idêntico sob `PYTHONHASHSEED=1` e `42`). A saturação limitada (`max_iters = 5..7`, `max_nodes = 1200..1800`) aplica regras contrativas unidirecionais (`add(a,0)->a`, `mul(a,1)->a`, `mul(a,0)->0`) e regras estruturais bidirecionais (comutatividade, associatividade, distributividade, `mul(a,a) <-> sq(a)`, `add(a,a) <-> mul(2,a)`, `inc(a) <-> add(a,1)`) com fechamento de congruência.
2. **Extração DP em Ponto Fixo e Portão Estrito de Promoção $\Delta\text{MDL}$ ($\tau = 5{,}0$ bits):**
   Para cada e-classe $c$, o custo mínimo de AST é relaxado monotonicamente até ponto fixo:
   $$\text{Cost}^*_{\mathcal{L}_t}(c) = \min_{(op, (c_1,\dots,c_r))\in c} \left(1 + \sum_{j=1}^r \text{Cost}^*_{\mathcal{L}_t}(c_j)\right)$$
   Uma macro candidata $\lambda_{\text{new}}$ (aridade $k \in \{1,2\}$, $\ge 2$ operações base, sem variáveis livres) é promovida para $\mathcal{L}_{t+1} = \mathcal{L}_t \cup \{\lambda_{\text{new}}\}$ **se e somente se**:
   $$\Delta\text{MDL}(\lambda_{\text{new}}) = |\lambda_{\text{new}}|\log_2(|\mathcal{L}_t|+1) + \sum_{p \in \mathcal{D}_{\text{ok}}} \Big(\text{Cost}^*_{\mathcal{L}_t \cup \{\lambda_{\text{new}}\}}(p)\log_2(|\mathcal{L}_t|+1) - \text{Cost}^*_{\mathcal{L}_t}(p)\log_2|\mathcal{L}_t|\Big) < -\tau$$
3. **Política Neural PyTorch $\pi_\theta$ (FP32) & Busca de Levin Truncada ($B_{\max} = 100$):**
   Quatro pares de I/O $\{(x_i, y_i, f^*(x_i,y_i))\}_{i=1}^4$ são codificados em $z_x \in \mathbb{R}^{12}$ via $s(v) = \text{sgn}(v)\ln(1 + \min(|v|, 10^{12}))$. A MLP $\pi_\theta(\cdot \mid z_x)$ (`12 -> 192 -> 192 -> |L_t|` com `LayerNorm` + `GELU`) é treinada por entropia cruzada em FP32 sobre a distribuição suavizada dos símbolos das derivações ($\epsilon_{\text{smooth}}=0{,}03$) acrescida de *dreams* amostrados de $\mathcal{L}_t$. Na inferência, mistura-se $\tilde{\pi}_\theta = 0{,}92\,\pi_\theta + \frac{0{,}08}{|\mathcal{L}_t|}$ e a fila de prioridades expande prefixos por custo de Levin truncado:
   $$J(p \mid x) = -\sum_{s \in p}\log_2\big(\max(\tilde{\pi}_\theta(s \mid z_x), 10^{-8})\big) + \log_2\big(1 + \text{ops}_{\text{eval}}(p)\big), \qquad \text{ops}_{\text{eval}}(p) \le B_{\max}$$

#### Análise Assintótica
- **Saturação & Congruência do E-Graph:** $O(m \log m)$ amortizado para $m \le N_{\text{egraph}}$ e-nós (polinomial, executado em CPU no intervalo *sleep*).
- **Redução de Passos Neurais / Tokens:** Cada macro promovida de tamanho $|\lambda|$ comprime a emissão de $O(|\lambda|)$ chamadas à política para **$O(1)$ símbolo + expansão determinística de AST**, reduzindo proporcionalmente a profundidade da busca exponencial $O(|\mathcal{L}_t|^{L})$.
- **Memória e Tráfego DRAM:** O tamanho da política $\pi_\theta$ permanece minúsculo e fixo; o conhecimento composicional cresce simbolicamente na biblioteca $\mathcal{L}_t$ fora dos pesos neurais.

#### Resultados Empíricos Reais em CPU (`scratch/moonshot_toys/toy_hp8_egraph_mdl.py`)
Protocolo: `seed=202708`, orçamento igual e estrito **`B_max = 100`**, **`tau_bits = 5.0`**, **48 tarefas composicionais** (`32` *wake-sleep* + `16` estritamente *held-out* disjuntas do aquecimento de Ciclo 0), com superfícies algebricamente equivalentes porém sintaticamente distintas e execução **determinística entre `PYTHONHASHSEED=1` e `42`**:
- **Execução:** `13.917s` (`PYTHONHASHSEED=1`) / `11.488s` (`PYTHONHASHSEED=42`) em CPU, **exit `0`**, **zero NaNs/Infs**.
- **Verificações unitárias do E-Graph:** `binom_unified=true`, `dist_comm_unified=true`, `assoc_unified=true`, `identity_zero_unified=true` (`unit_egraph_nodes = 457`, `unit_egraph_iters = 7`).
- **Macros promovidas pelo `typed_egraph_mdl` (`promotions_count = 3`):**
  - `m_0`: `add(sq(?0), sq(?1))` (`delta_mdl = -23.2034` bits, `13` matches)
  - `m_1`: `add(sq(?0), ?0)` (`delta_mdl = -17.1309` bits, `3` matches — unificou `add(sq(x), x)` com `mul(y, inc(y))` na forma aditiva canônica!)
  - `m_2`: `m_0(?0, ?0)` (`delta_mdl = -17.4887` bits, `6` matches — macro hierárquica para $2A^2$!)

| Método (`B_max = 100`, `48` tarefas) | Resolvidas (`48`) | Held-out (`16`) | Macros (`promotions`) | Redução AST vs `L0_min` | Redução AST vs `surface` | `CE_loss` ($\pi_\theta$) |
|---|---:|---:|---:|---:|---:|---:|
| `unguided_nolib` *(busca uniforme $\mathcal{L}_0$)* | `0/48` (`0.0%`) | — | `0` | — | — | — |
| `syntactic_lz78` *(sem E-Graph nem $\pi_\theta$)* | `4/48` (`8.33%`) | — | `1` (`lz_0: add(sq(?0), sq(?1))`, `-22.3783` bits) | — | — | — |
| **`typed_egraph_mdl` — Ciclo 1** | `34/48` (`70.83%`) | `11/16` (`68.75%`) | — | `33.5%` | `42.67%` | `1.43617` |
| **`typed_egraph_mdl` — Ciclo 2** | **`42/48` (`87.5%`)** | **`14/16` (`87.5%`)** | **`3`** (`m_0, m_1, m_2`) | **`37.55%`** *(held-out: `40.45%`)* | **`46.32%`** *(held-out: `48.54%`)* | `1.53266` |

**Diagnóstico empírico:** O compressor sintático `syntactic_lz78` detectou apenas `add(sq(?0), sq(?1))` (superficialmente repetido) e fracassou em descobrir que `add(sq(x), x)` e `mul(y, inc(y))` são o mesmo conceito algébrico (`8.33%` de resolução). O `typed_egraph_mdl` unificou as equivalências no e-graph, promoveu 3 macros hierárquicas sob $\Delta\text{MDL} < -5{,}0$ bits, saltou para **`87.5%` tanto no total quanto nas 16 tarefas *held-out*** e cortou **`37.55%` do tamanho mínimo em $\mathcal{L}_0$ (`46.32%` vs. forma superficial; `40.45%` / `48.54%` em *held-out*)**.

#### Primeiro Experimento Real em GPU (`L4` / `A100`)
- **Configuração e Dimensões:** Acoplar o motor `egg` (Rust, *e-graph* em `< 3 ms` CPU análogo a `T26+T52 Neuro-CDCL` `2,89 ms`) ao **`Lumina-2-9B v2.0` (`Q8_0` / `F16` em `L4`)** com cabeça lateral de vocabulário dinâmico para **emissão real de macro-tokens `T19`** (`Macro-Token Decoding` no `llama-server` com `MTP K=2` + `Merkle-KV`), operando sobre ASTs de Python tipado / expressões SymPy / schemas JSON.
- **Protocolo & Baselines:** Rodar ciclo *wake-sleep* sobre `LiveCodeBench-v6` (split treino/validação disjunto) + `MATH-500` simbólico (`Symbolic Offload T4` + `Kolmogorov-Loop T23`) + `ExtractBench-short` (`GBNF`), comparando: (1) `Lumina-2-9B v2.0` com `<think>` padrão, (2) `T19 LZ78` puramente sintático sem *e-graph*, e (3) `Typed-EGraph-MDL` com compilação de macros de AST + *fine-tuning* LoRA leve apenas na cabeça de política/emissão entre ciclos. Medir NVML `J/resolvido`, `tok/s` efetivo (tokens expandidos/s), taxa de aceitação de macro-tokens e `pass@1`.
- **Critério Explícito de *Kill-Switch*:**
  1. Se a expansão de vocabulário com macros $\mathcal{L}_t$ e o despacho CPU `egg` aumentarem a latência fim-a-fim ou piorarem `J/resolvido` frente ao `Symbolic Offload T4` puro (`914,6 J/res`), **ou**
  2. Se a acurácia em tarefas *held-out* de `LiveCodeBench` / `MATH-500` não superar o baseline `T19 LZ78` em taxa de resolução e redução de passos de decodificação (`>= 20%` menos passos neurais), **matar** a emissão de macro-tokens em tempo de decodificação e manter o *e-graph* apenas como compilador de deduplicação para dados de treino sintético.

---

## 4. O "Santo Graal" 2030 (Arquitetura Sintetizada)

A combinação dos três sobreviventes não é uma colagem de módulos isolados, mas uma **divisão limpa do trabalho computacional segundo a física de cada tarefa**: fluxo contínuo não-abeliano em SRAM/L2 para contexto, memória algébrica exata fora dos pesos para fatos, e compilação simbólica *wake-sleep* para leis executáveis.

```
  Entrada (Tokens / AST / Símbolos)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. CAMADA DE TRANSPORTE GEOMÉTRICO — SU2-Chunk (SRAM / L2 GPU)      │
  │    • Híbrido 3:1 (WY-Chunked SO(4) + Atenção Global esparsa)        │
  │    • Estado fixo O(1) em T; zero crescimento linear de KV-cache      │
  │    • Distingue ordem não-comutativa (AB ≠ BA) em fluxo contínuo     │
  └───────────────┬─────────────────────────────────┬───────────────────┘
                  │ Consulta h_t (N ≤ d)            │ Estado contextual
                  ▼                                 ▼
  ┌───────────────────────────────┐   ┌─────────────────────────────────┐
  │ 2. MEMÓRIA ALGÉBRICA —        │   │ 3. COMPILADOR DE LEIS —         │
  │    Hadamard-Syndrome          │   │    Typed-EGraph-MDL             │
  │    • WHT (O(N log N), 0 mult) │   │    • Wake: Levin truncado π_θ   │
  │    • Min-Sum BP (L1/regs)     │   │      emite 1 macro → N tokens   │
  │    • Certificado H·ĉ = 0      │   │      exatos em AST / JSON / SI  │
  │      (0% alucinação → ABSTAIN)│   │    • Sleep: Saturação E-Graph   │
  │    • SDM-RAM pinned (0 VRAM)  │   │      + promoção ΔMDL < −τ       │
  │    • Escrita O(1) sem retreino│   │      (L_t → L_{t+1} sem BP!)    │
  └───────────────┬───────────────┘   └─────────────────┬───────────────┘
                  │ Payload verificado v_m              │ AST expandida / verificada
                  └──────────────────► (+) ◄────────────┘
                                        │
                                        ▼
                       Saída Verificada / Estado Atualizado
```

### 4.1 Como Opera a Máquina Unificada em Fluxo Contínuo

1. **Transporte Contextual em $O(T)$ sem KV-Cache Explosivo (`SU2-Chunk`):** Durante a leitura de contextos longos, o núcleo recorrente mantém todas as matrizes de estado $S_{t,h}$ confinadas em SRAM/L2 (`0` crescimento quadrático de memória), transportando relações causais e composições hierárquicas não-comutativas via $\Lambda(q_t) \in SO(4)$ e descartando distratores via $\gamma_t \in (0,1]$. As poucas camadas/cabeças globais esparsas atuam apenas como correção de longo alcance estilo `Onda 8 H4`.
2. **Memória Episódica e Factual Gravável a $\sim 20\text{ W}$ (`Hadamard-Syndrome` + `SDM-RAM`):** A rede neural deixa de desperdiçar bilhões de parâmetros `FP16`/`INT8` em DRAM para memorizar fatos discretos, APIs ou correções do usuário. Quando precisa de um fato, projeta $h_t$ em dimensão $N \le d$, aplica WHT em registradores e decodifica a palavra-código $\hat{c}$ pelo grafo esparso em L1:
   - Se $H\hat{c} \equiv \mathbf{0} \pmod 2$, o payload $v_m$ é lido em $O(1)$ da RAM *pinned* (`0 MiB` VRAM).
   - Se $H\hat{c} \neq \mathbf{0}$, o módulo **recusa alucinar (`ABSTAIN`)** e sinaliza explicitamente à política que o conhecimento não consta na memória.
   - Corrigir um erro ou aprender um documento novo no dia seguinte exige apenas gravar `(bytes(c_new), v_new)` na tabela — **zero gradientes globais**.
3. **Ciclo *Wake-Sleep* de Leis Executáveis (`Typed-EGraph-MDL`):** Sempre que a tarefa admite verificação formal (código, matemática, restrições de schema/unidades), o controlador aciona a política $\pi_\theta$ guiada pelo estado `SU2-Chunk` para emitir chamadas a macros de $\mathcal{L}_t$ em $O(1)$ passos neurais, expandidas deterministicamente fora da GPU. Entre sessões (*sleep*), derivações bem-sucedidas são saturadas em um *e-graph* na CPU e somente novas abstrações que provam redução estrita de bits ($\Delta\text{MDL} < -\tau$) são promovidas para $\mathcal{L}_{t+1}$ — substituindo peso estatístico por compressão algorítmica real.

### 4.2 Limitações Honestas Remanescentes (Sem Exageros)

Mesmo combinando as três invenções, permanecem **duas fronteiras duras** que nenhum truque de software atual resolve sozinho:

1. **Linguagem Natural Aberta, Pragmática e Percepção sem Oráculo Formal:** O `Typed-EGraph-MDL` só comprime e verifica o que possui semântica equacional ou verificador executável; prosa ambígua, nuances estilísticas e sinais sensoriais visuais/acústicos contínuos continuam exigindo um *backbone* estatístico denso (onde a lição dos `100M+` tokens da Onda 7B e do `Lumina 2/3` segue soberana). Da mesma forma, `SU2-Chunk` não viola o limite de Shannon por byte para memorização aleatória sem estrutura — essa carga é delegada ao `Hadamard-Syndrome`, mas depende de mapeamento confiável de pistas contínuas para $N$ canais.
2. **Co-Design de Silício Futuro (Além da GPU CMOS de 2026):** Em GPUs `T4`/`L4`/`A100`, a comunicação entre núcleo recorrente, barramento PCIe/NVLink até `SDM-RAM` e motor *e-graph* em CPU ainda paga latência de despacho e sincronização. A máquina de 2030 atinge seu teto físico pleno apenas com **memória acoplada de baixíssima latência** (SRAM distribuída próxima às unidades vetoriais para WHT/Min-Sum nativo sem tráfego de HBM) ou, em escala de eficiência energética extrema, substratos que substituam o chaveamento CMOS irreversível por lógica adiabática ou unidades especializadas de código/memória associativa. Até lá, toda afirmação sobre escala `1B–9B` permanece condicionada aos *kill-switches* de GPU definidos na Seção 3.
