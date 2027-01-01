# Dossiê Moonshot 2027 — Rodada 2: Agente Polímata (Newton / Tesla / Gödel)

> **Papel:** Gerador de hipóteses radicais de primeiros princípios para a **Rodada 2 do Moonshot 2027**, atacando exclusivamente as **3 Fronteiras Duras** não resolvidas na Rodada 1.  
> **Base de Leitura Obrigatória Auditada:** `PRINCIPIA_IMPOSSIBLE.md`, `debate_round1_polimata.md`, `debate_round2_cetico.md`, `VALIDATION.md` (Cemitério Científico Ondas 1–8) e `docs/PRINCIPIA_LUMINA_THEORIES.md`.  
> **Blindagem e Leis Invioláveis:**  
> - **Proibido repetir:** `H-P1`..`H-P10` (`SRF-Fold`, `Lohe-SU(2)`/`SU2-Chunk`, `Sheaf-Hodge`, `Trop-Compile`, `AG-Syndrome`/`Hadamard-Syndrome`, `CRN-Toehold`, `MERA-RG`, `Levin-EGraph`/`Typed-EGraph-MDL`, `Lax-Soliton`, `ZX-Rewrite-Net`).  
> - **Proibido repetir do Cemitério:** `MPOLinear` (`T8`), `ABSC` (`Butterfly`), `Haar-FFN` (`T34b`), `K-FFT` (`T37`), `Morpho-Cheby` (`T7`), `BPMQ` (`H3`), `Denoise-CoT` (`T24`), `<think>` Quenching / `Watt-Maxwell` (`T51`), `VOI-Tree` (`T22`), `T42 CTAL` (não-SPD), `T6 SlowAstrocyticMLP`, explosão de norma tipo `Titans`, *backpropagation* global ou EqProp descontínuo/adiabático impossível em CMOS.  
> - **Restrições físicas de silício (`sm_75`/`sm_80`/`sm_89`):** Parede de `~12 μs/kernel` (`Onda 8 H1`), assimetria Tensor Core (`65–312 TFLOP/s`) vs. SIMT ALU (`8–19 TOP/s`) e SFU, custo de DRAM (`5–20 pJ/bit`) vs. FMA (`0,2 pJ`), e Teorema No-Go Causal-Ortogonal (`u_s ∈ O(2d) ∩ Causal ⇒ diag(A,D)`).

---

## Matriz Sumária das 9 Hipóteses da Rodada 2 (`H2-1` a `H2-9`)

| ID | Nome | Fronteira Atacada | Origem Interdisciplinar | Mecanismo-Chave |
|---|---|---|---|---|
| **H2-1** | `Clifford-Cayley DNA` | **F1:** Pesos na SRAM | Álgebra Geométrica $Cl_{4,0}$ + Grupos $\text{Spin}$ | Síntese *in-SRAM* de blocos $16\times 16$ a partir de 16 coeficientes multivetoriais via Cayley truncado |
| **H2-2** | `IFS-TensorCore` | **F1:** Pesos na SRAM | Fractais / Sistemas de Funções Iteradas (IFS) | Colagem bilinear não-linear multiescala ($16\times 16$) executada implicitamente em 1 kernel SRAM |
| **H2-3** | `SIREN-Tile` | **F1:** Pesos na SRAM | Campos Neurais Implícitos (INRs) & Fourier | Micro-INR modulada por contexto gera tiles $64\times 64$ em Shared Memory sob demanda |
| **H2-4** | `SB-Latent` | **F2:** Pensamento Aberto | Pontes de Schrödinger & Transporte Ótimo | Fluxo contínuo sobre bloco de $M$ conceitos em paralelo (amortiza DRAM $M\times$, zero oráculo formal) |
| **H2-5** | `Galerkin-Think` | **F2:** Pensamento Aberto | Métodos Espectrais de Galerkin-Legendre | Trajetória contínua expandida em $M$ modos ortogonais resolvida por quadratura paralela em 1–2 passadas |
| **H2-6** | `IB-Jacobi-CoT` | **F2:** Pensamento Aberto | Gargalo Informacional (Shannon) & Jacobi | Rascunho contínuo bidirecional em bloco $B$ refinado em paralelo + portão calibrado por JSD |
| **H2-7** | `Stiefel-Oja-Skill` | **F3:** Plasticidade ~20W | Variedade de Stiefel $\text{St}(r,d)$ + 3º Fator | Atualização tangente com retração ortogonal no complemento nulo de habilidades antigas |
| **H2-8** | `Lyapunov-TargetProp` | **F3:** Plasticidade ~20W | Controle SPD de Lyapunov + TargetProp + Kaczmarz | Alvos locais 1-passo com métrica $P\succ 0$, normalização Kaczmarz e rigidez diagonal local |
| **H2-9** | `Dendritic-QR-Modular` | **F3:** Plasticidade ~20W | Compartimentos Dendríticos + Oja/Kaczmarz | Ramos de baixo posto isolados aprendendo o resíduo algorítmico via Oja + Kaczmarz local fechado |

---

## Fronteira 1 — Pesos como Programas / "DNA Neural" na SRAM

> **Problema Físico:** Em `batch=1`, a intensidade aritmética de `y = W x` é $\sim 1\text{ FLOP/byte}$, deixando $>98\%$ dos Tensor Cores ociosos esperando bytes virem da DRAM (`~160–640 pJ` por 32 bits vs `~0,2 pJ` por FMA). O desafio é sintetizar transformações ricas dentro de **1 único kernel em L2/SRAM** usando poucos MBs de "DNA" sem cair na parede de `~12 μs/kernel` nem degradar em `100M+` tokens.

---

### `H2-1` — `Clifford-Cayley DNA`: Síntese Procedural em Álgebra Geométrica $Cl_{4,0}$ para Tiles Tensor-Core

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `Clifford-Cayley DNA` (*In-SRAM Procedural Multivector Synthesis on Tensor-Core Tiles*).
   - **Fronteira Atacada:** Fronteira 1 — Pesos como Programas / "DNA Neural" na SRAM.
   - **Origem:** Álgebra Geométrica de Clifford ($Cl_{4,0}$, cuja base possui exatamente $2^4 = 16$ elementos), grupos de Spin ($\text{Spin}(4)$), transformada de Cayley racional e arquitetura de tiles MMA `16×16` em GPU.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Observação Estrutural ($2^4 = 16$):** Um multivetor $g \in Cl_{4,0}$ tem exatamente $16$ escalares. A representação matricial esquerda $L(g) \in \mathbb{R}^{16\times 16}$ do produto geométrico em $Cl_{4,0}$ satisfaz $(L(g) u) \leftrightarrow (g \cdot u)$ usando apenas sinais constantes $\{\pm 1\}$ da tabela de multiplicação de Clifford $\mathcal{T}_{a,b,c} \in \{0, +1, -1\}$:
     $$L(g)_{a,b} = \sum_{c=0}^{15} \mathcal{T}_{a,b,c}\, g_c \in \mathbb{R}^{16\times 16}$$
     Ou seja, **$16$ coeficientes em registradores geram uma matriz estruturada $16\times 16$ ($256$ pesos — fator $16\times$ de amplificação)** com zero leitura adicional de DRAM!
   - **Composição Não-Linear / Não-Ortogonal Procedural em SRAM:** Para evitar que $W$ fique preso a uma subálgebra linear simples de Clifford, cada bloco de camada $l$ de dimensão $d = 16 G$ mantém apenas um "DNA" compacto residente em L2/SRAM composto por $S$ programas de multivetores $\{g_{l,s}^{(1)}, g_{l,s}^{(2)} \in \mathbb{R}^{16}\}_{s=1}^S$ ($S \in \{2,4\}$) e uma matriz leve de acoplamento de grupos $A_l \in \mathbb{R}^{G \times G \times S}$. Dentro de **1 único kernel fundido** em Shared Memory:
     1. Reconstrói os tiles $16\times 16$ na SRAM via **aproximação polinomial racional/Cayley de grau 2 sem inversão matricial** (usando a parte bivetorial $B = \Pi_{\text{biv}}(g)$ antissimétrica mais o termo escalar/escalonamento diagonal $\lambda$):
        $$K_{l,s}^{(m)} = \lambda_{l,s}^{(m)} I_{16} + L\big(g_{l,s}^{(m)}\big) + \frac{1}{2}\, L\big(g_{l,s}^{(m)}\big)^2 \in \mathbb{R}^{16\times 16}$$
        O termo quadrático $L(g)^2$ acopla produtos de 2 e 4 vetores de base e é calculado com `mma` diretamente em Shared Memory.
     2. Para um vetor de entrada $x \in \mathbb{R}^{16G}$ dobrado em matriz $X \in \mathbb{R}^{16 \times G}$ (ex.: $d=512 \implies 16 \times 32$), ou sobre micro-blocos $(i,j) \in \{1,\dots,G\}^2$:
        $$Y_{\text{blk}, i} = \sum_{s=1}^{S} K_{l,s}^{(1)}(i) \, \sigma_{\text{tile}}\!\left(\sum_{j=1}^{G} A_{l,i,j,s}\, K_{l,s}^{(2)}(j)\, X_{\text{blk}, j}\right)$$
        onde $\sigma_{\text{tile}}$ injeta não-linearidade intra-operador antes da soma final.
   - **Dimensões, Complexidade, Tráfego DRAM/SRAM e Compatibilidade Hardware:**
     - **Parâmetros DRAM por camada ($d=512, G=32, S=4$):** $2 \cdot S \cdot G \cdot 16 + S \cdot G^2 = 4.096 + 4.096 = 8.192$ floats (**`16 KiB` em `FP16`** vs. `512 KiB` de um bloco denso $512\times 512$: **`32×` menor**!). Uma rede inteira de $24$ camadas ocupa **`< 1 MiB`** de DNA de projeção, cabendo integralmente na L2 da `T4` (`4 MiB`) e folgado na `L4`/`A100` (`48 MiB`).
     - **Tráfego & Kernels:** **1 único kernel fundido por bloco FFN/projeção** (não viola `12 μs/kernel`). Toda a multiplicação $16\times 16$ usa Tensor Cores (`mma.sync`), enquanto a tabela $\mathcal{T}_{a,b,c}$ é resolvida por permutação fixa de registradores e XOR de sinal (custo nulo de SFU).
     - **Complexidade:** $O(S \cdot G^2 \cdot 16 + S \cdot G \cdot 16^2)$ FLOPs executados em SRAM.

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `MPOLinear` (`T8`, `6,38×` lento) & `ABSC` (`Butterfly`, `5,15×` lento):** `T8` e `ABSC` lançavam uma cadeia sequencial de pequenos kernels na DRAM sem reuso em SRAM e impunham fatoração linear rígida. `Clifford-Cayley DNA` funde a síntese e a aplicação em **1 único kernel em Shared Memory** sobre tiles exatamente `16×16`.
   - **Vs. `Haar-FFN` (`T34b`, perdeu em `100M` tok) & `K-FFT` (`T37`, `109×` lento):** `Haar-FFN` usava um filtro 2-tap estático sem parâmetros expressivos entre canais; `K-FFT` fazia permutações globais incompatíveis com Tensor Cores. Aqui os geradores de Clifford $Cl_{4,0}$ são aprendidos e combinados com acoplamento não-linear entre blocos $G\times G$.
   - **Vs. `ZX-Rewrite-Net` (`H-P10`) & `MERA-RG` (`H-P7`):** Não usa reescrita simbólica de grafos nem isometria causal no eixo do tempo $T$ (logo o Teorema No-Go Causal-Ortogonal não se aplica — atua exclusivamente no espaço de canais!).

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Gargalo `M=1` do `batch=1` em MMA:** Dobrar $x \in \mathbb{R}^{512}$ em $X \in \mathbb{R}^{16\times 32}$ cria uma matriz $16\times 32$, mas o produto esquerdo $K(i) \cdot X$ mistura apenas dentro de cada fatia de 16 canais, enquanto a mistura global depende de $A_{l,i,j,s}$ de posto $S$; se $S$ for pequeno, o **teto informacional de Shannon** (`16 KiB` de DNA) pode perder para matrizes densas em memorização lexical após `~20M–100M` tokens (armadilha `<10M` tokens de `T34b`).
   - **Pressão de Registradores:** Manter múltiplos acumuladores $16\times 16$ + matriz $K^2$ por warp pode causar *register spilling* se o bloco de thread não for cuidadosamente particionado.

---

### `H2-2` — `IFS-TensorCore`: Sistemas de Funções Iteradas Diferenciáveis / Colagem Bilinear Fractal em SRAM

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `IFS-TensorCore` (*Differentiable Bilinear Iterated Function System on SRAM*).
   - **Fronteira Atacada:** Fronteira 1 — Pesos como Programas / "DNA Neural" na SRAM.
   - **Origem:** Teoria de **Sistemas de Funções Iteradas (IFS)** e Teorema da Colagem de Barnsley (onde poucos mapas contrativos afins codificam atratores de complexidade estrutural arbitrária), cruzados com decomposição tensorial *não-linear* alinhada a blocos `16×16`.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Ideia Central (Operador de Colagem Implícito Sem Materializar $W$):** Um peso grande $W \in \mathbb{R}^{d\times d}$ ($d = p q$, ex. $d = 512 = 16 \times 32$ ou $d = 1024 = 32 \times 32$) é definido como o ponto fixo de $R$ iterações (fixadas em $R=2$ ou $3$ para manter latência estritamente limitada) de um operador de colagem fractal sobre uma semente pequena $W^{(0)} \in \mathbb{R}^{p\times q}$:
     $$W^{(r+1)} = \mathcal{F}_{\theta}\big(W^{(r)}\big) = \sum_{a=1}^{A} \mathcal{L}_{r,a} \cdot \phi_{\text{act}}\!\big(W^{(r)}\big) \cdot \mathcal{R}_{r,a}^\top + \beta_r W^{(0)}$$
     Em vez de expandir $W^{(R)}$ em DRAM (que anularia a economia de banda!), aplicamos o operador implícito **diretamente à entrada dobrada** $X \in \mathbb{R}^{p \times q}$ dentro de **1 único kernel em Shared Memory**:
     - Na escala fina ($q \times q$): $H^{(1)}_b = L_{1,b} \, X \, R_{1,b}^\top \in \mathbb{R}^{p \times q}$ para $b = 1,\dots,B$.
     - **Acoplamento Não-Linear Fractal Intra-Operador:** Aplicamos uma ativação leve ponto-a-ponto `ReLU²` / `SiLU` **entre as escalas da colagem** (tornando o operador estritamente não-linear em $X$, impossível de representar por Kronecker/MPO linear!):
       $$Z = \sum_{b=1}^{B} \gamma_b \, \phi_{\text{act}}\!\big(H^{(1)}_b\big) \in \mathbb{R}^{p \times q}$$
     - Na escala grossa:
       $$Y = \sum_{a=1}^{A} L_{2,a} \, Z \, R_{2,a}^\top + s \odot X \in \mathbb{R}^{p \times q}$$
       com restrição contrativa espectral suave $\|L_{r,a}\|_2, \|R_{r,a}\|_2 \le 1$ (via normalização simples por norma de Frobenius escalada em L2) garantindo estabilidade de atrator para qualquer $R$.
   - **Dimensões, Complexidade, Tráfego DRAM/SRAM e Compatibilidade Hardware:**
     - Para $d = 1024$ ($p = q = 32$) e $A = B = 4$: os blocos geradores ocupam apenas $(A+B)\cdot (32^2 + 32^2) + d = 16.384 + 1.024 = 17.408$ floats (**`34 KiB` em `FP16`** vs. `2.048 KiB` para $1024\times 1024$ denso — **compressão de `60×`**!).
     - Os produtos matriciais são exatamente GEMMs $32\times 32$ ($2\times 2$ tiles de `mma.m16n8k16`!), rodando **100% dentro de Shared Memory** em **1 único kernel por camada** (sem `12 μs/kernel` entre iterações!).
     - **FLOPs:** $2(A+B) \cdot 32^3 \approx 524\text{K}$ FLOPs vs. $2 \cdot 1024^2 \approx 2{,}1\text{M}$ FLOPs do GEMV denso (**`4×` menos FLOPs** E **`60×` menos bytes de DRAM**!).

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `MPOLinear` (`T8`) & `ABSC` (`Butterfly`):** Ambos são operadores **lineares** em $x$ ($y = W_{\text{factorized}} x$) que precisam de vários kernels sequenciais em `batch=1`. `IFS-TensorCore` injeta $\phi_{\text{act}}$ **entre** as contrações $32\times 32$ dentro da mesma passagem de SRAM, alcançando expressividade não-linear com 1 kernel.
   - **Vs. `Morpho-Cheby` (`T7`, `2,46×` lento no Lab 1):** `Morpho-Cheby` somava $K$ bases ainda de tamanho cheio $d\times h$ em `K` matmuls separados pela DRAM. `IFS-TensorCore` mantém as bases em $32\times 32$ inteiramente na SRAM.
   - **Vs. `MERA-RG` (`H-P7`):** Não tenta construir árvore causal diádica no eixo de tokens $T$, evitando completamente o Teorema No-Go Causal-Ortogonal e o problema *brick-wall*.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Assimetria `batch=1` e Sub-ocupação de Tensor Core vs. CUDA Cores:** Embora $X \in \mathbb{R}^{32\times 32}$ seja uma matriz $32\times 32$, em `batch=1` há apenas **1 matriz $32\times 32$ por camada** (apenas $4$ tiles `16×16`!), o que ocupa apenas **1 a 4 warps** de 1 único SM da GPU, deixando os outros ~40–108 SMs ociosos a menos que $A, B$ sejam paralelizados entre SMs ou através de múltiplos cabeçotes/canais!
   - **Parede de Expressividade em `100M+` Tokens:** Mesmo com $\phi_{\text{act}}$ intra-peso, `34 KiB` por camada em uma FFN tem capacidade estrita de Shannon muito abaixo de uma FFN densa de `6 MiB`; em tarefas ricas de conhecimento factual/lexical (`FineWeb-Edu`), pode sofrer o mesmo destino da **Onda 7B (`T34b Haar-FFN`)** se substituir *todas* as camadas densas sem memória externa auxiliar.

---

### `H2-3` — `SIREN-Tile`: Campos Neurais Implícitos Fatorados por Tile em SRAM

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `SIREN-Tile` (*Factorized Implicit Neural Coordinate-Tile Weight Synthesis in SRAM*).
   - **Fronteira Atacada:** Fronteira 1 — Pesos como Programas / "DNA Neural" na SRAM.
   - **Origem:** **Representações Neurais Implícitas (INRs / SIREN)** e *Fourier Feature Networks* combinadas com modulação condicional de hiper-redes em blocos de cache L2/Shared Memory.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Decomposição Espacial Contínua em Tiles $B_r \times B_c$ ($64 \times 64$):** Em vez de armazenar $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($d_{\text{out}} \cdot d_{\text{in}}$ pesos na DRAM), armazenamos um único **programa neural implícito compartilhado por bloco** $f_\phi$ em L2/SRAM junto com códigos latentes minúsculos por tile $(p_u \in \mathbb{R}^{r_{\text{coord}}}, q_v \in \mathbb{R}^{r_{\text{coord}}})$ e modulação condicional leve do token $z(x) \in \mathbb{R}^{r_z}$:
     - Coordenadas espectrais pré-fixadas por posição de bloco em Shared Memory:
       $$E_{\text{row}} = \big[\sin(\omega_k \tilde{i}), \cos(\omega_k \tilde{i})\big]_{k=1}^{r/2} \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad E_{\text{col}} = \big[\sin(\omega_k \tilde{j}), \cos(\omega_k \tilde{j})\big]_{k=1}^{r/2} \in \mathbb{R}^{d_{\text{in}} \times r}$$
     - Dentro de 1 kernel fundido por camada, cada bloco de thread sintetiza seu tile $W_{u,v} \in \mathbb{R}^{64\times 64}$ via **composição polinomial quadrática livre de `sin` no loop quente** (pré-computando $E_{\text{row}}, E_{\text{col}}$ apenas uma vez na inicialização ou por polinômio de Chebyshev-free quadrático $\sigma(t) = t + \alpha t^2$ sobre o produto de características):
       $$H_{u,v} = U_u \, \text{diag}\big(\gamma_l(x)\big) \, V_v^\top \in \mathbb{R}^{64\times 64}, \qquad W_{u,v} = H_{u,v} + \alpha \big(H_{u,v} \odot H_{u,v}\big)$$
       onde $U_u = \text{MLP}_\phi(E_{\text{row}}[u], p_u) \in \mathbb{R}^{64\times r}$ e $V_v = \text{MLP}_\psi(E_{\text{col}}[v], q_v) \in \mathbb{R}^{64\times r}$ ($r \in \{8, 16\}$) são produzidos uma única vez em Shared Memory (`64×16`) e expandidos em tiles `64×64` **com termo quadrático não-linear $H \odot H$** (o que torna o posto completo de $W_{u,v}$ até $r(r+1)/2$, superando o posto $r$ de LoRA/SVD linear!).
   - **Dimensões, Complexidade, Tráfego DRAM/SRAM e Compatibilidade Hardware:**
     - Para $W \in \mathbb{R}^{1024 \times 1024}$ com $r=16$: $U, V$ e códigos ocupam $(1024 \cdot 16 \cdot 2) + |\phi| \approx 40\text{K}$ floats (**`80 KiB` em `FP16`** vs. `2.048 KiB` denso — **`25,6×` menor**!).
     - Se materializado no formato $64\times 64$ em Shared Memory e imediatamente contraído contra $x_v \in \mathbb{R}^{64}$, nenhuma entrada de $W$ toca a DRAM.

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `Morpho-Cheby` (`T7`) & `Haar-FFN` (`T34b`):** Não lança $K$ passes separados nem impõe base fixa 2-tap. A base espectral contínua é modulada por uma hiper-rede de poucos KBs e elevada ao quadrado ponto-a-ponto ($H + \alpha H^{\odot 2}$), atingindo posto matricial $O(r^2)$ a partir de fatores $O(r)$.
   - **Vs. `BPMQ` (`H3`):** Nenhum *bit-unpacking* em ALU inteira (`uint8 -> bit-planes`); tudo é aritmética densa `FP16` em tiles `64×64`.
   - **Vs. `Trop-Compile` (`H-P4`):** Não substitui Tensor Core por `(max, +)` SIMT nem sofre explosão de células poliédricas.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Gargalo de Síntese Elementwise vs. Tensor Core em `batch=1`:** Calcular $H_{u,v} = U_u V_v^\top$ e depois $H_{u,v} \odot H_{u,v}$ materializa $64\times 64 = 4.096$ elementos por tile em registradores/SRAM apenas para multiplicá-los por **1 único vetor $x_v \in \mathbb{R}^{64}$** em `batch=1`! Note a armadilha física: em `batch=1`, é **matematicamente equivalente** a aplicar $(U \text{diag}(\gamma) (V^\top x))$ diretamente na parte linear, mas o termo não-linear $H \odot H$ *obriga* materializar $W_{u,v}$ completo em SRAM — pagando $O(d^2)$ FMAs em ALU escalar/SFU na síntese do tile por token, exatamente quando o Tensor Core só precisava de $O(d)$!
   - **Parede de Shannon para Fatos:** Assim como `H2-1` e `H2-2`, uma INR compacta comprime correlações suaves, não permutações aleatórias de dicionário de `V=50.257` tokens.

---

## Fronteira 2 — Pensamento Silencioso em Linguagem Aberta (Sem Oráculo Formal)

> **Problema Físico:** O `Typed-EGraph-MDL` (`H-P8`) da Rodada 1 só funciona quando há oráculo formal (ASTs, SymPy, JSON/SI). Em linguagem natural aberta, gerar `2.000` tokens de `<think>` custa `2.000` passadas completas de DRAM em `batch=1`. O desafio é raciocinar em espaço contínuo/comprimido e emitir múltiplos conceitos por passada de DRAM **sem** oráculo formal, **sem** o colapso de `-35 pp` de `<think>` Quenching (`T51`), e **sem** os erros de `Denoise-CoT` (`T24`) / `VOI-Tree` (`T22`).

---

### `H2-4` — `SB-Latent`: Ponte de Schrödinger Latente com Fluxo Amortizado em Batch-$M$

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `SB-Latent` (*Schrödinger-Bridge Latent Concept Planning & Parallel Multi-Concept Emission*).
   - **Fronteira Atacada:** Fronteira 2 — Pensamento Silencioso em Linguagem Aberta (Sem Oráculo Formal).
   - **Origem:** **Problema da Ponte de Schrödinger** (interpolação estocástica de entropia KL mínima entre duas distribuições marginais, Léonard; Chen, Georgiou & Pavon) e Transporte Ótimo Dinâmico de Benamou-Brenier.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Representação de Trajetória Latente em Bloco $M$:** Dada a representação do prompt $H_x \in \mathbb{R}^{T_x \times d}$, em vez de autorregredir $N_{\text{think}} \sim 1000$ tokens, o modelo instancia um bloco fixo de **$M$ nós conceituais contínuos** $Z^{(0)} = [z_1^{(0)}, \dots, z_M^{(0)}] \in \mathbb{R}^{M \times d}$ (ex. $M=16$, onde cada vetor $z_m$ comprime uma janela conceitual de $\sim 8\text{–}32$ tokens naturais).
   - **Refinamento por Ponte de Schrödinger em $K \le 3$ Passos (Transformando `batch=1` em `batch=M`!):**  
     Em cada passo $k \in \{0, \dots, K-1\}$ ($t_k = k/K$), os $M$ vetores latentes passam **simultaneamente em paralelo** pelo mesmo backbone (lendo os pesos $W$ da DRAM **1 única vez para todos os $M$ conceitos!**):
     $$v_\theta\big(Z^{(k)}, t_k \mid H_x\big) = \text{Backbone}\big(Z^{(k)} + e_{\text{time}}(t_k);\; \text{KV}_x,\; \text{BidirectionalSelfAttn}(Z^{(k)})\big)$$
     $$Z^{(k+1)} = Z^{(k)} + \frac{1}{K}\, v_\theta\big(Z^{(k)}, t_k \mid H_x\big) + \sqrt{\frac{2\sigma_k^2}{K}}\,\varepsilon_k \quad (\text{determinístico }\sigma_k=0\text{ no modo ODE da ponte})$$
     Crucialmente, durante o treino em **linguagem natural aberta (zero oráculo formal!)**, um codificador auxiliar congelado/EMA $E_{\psi}$ comprime blocos reais de texto/CoT humano $[y_{(m-1)w+1 : mw}]$ nos alvos contínuos $Z^* \in \mathbb{R}^{M\times d}$, e o campo $v_\theta$ é treinado pela soma de:
     1. **Perda de Ponte de Schrödinger (Flow Matching):** $\mathcal{L}_{\text{SB}} = \mathbb{E}_{t, Z_0, Z^*}\big[\|v_\theta(Z_t, t \mid H_x) - (Z^* - Z_0)\|_2^2\big]$.
     2. **Perda Preditiva Aberta (KL de Logits Reais):** Cada ponto $z_m^{(K)}$ condiciona em paralelo uma cabeça leve de emissão de $w$ tokens futuros $\hat{y}_{(m-1)w+1:mw}$ minimizando a entropia cruzada direta sobre o corpus de linguagem natural!
   - **Emissão Multi-Conceito por Passada DRAM:** Ao atingir $k=K$, todos os $M$ pontos conceituais estão prontos simultaneamente; o decodificador gera blocos em paralelo (`M` conceitos × `w` tokens por janela de DRAM amortizada).
   - **Dimensões, Complexidade e Tráfego DRAM/SRAM:**
     - **Leituras de Pesos DRAM:** $K \le 3$ leituras completas dos pesos para produzir $M = 16$ conceitos (equivalentes a $M\cdot w \approx 128\text{–}256$ tokens de raciocínio silencioso): redução teórica de tráfego de pesos de **$40\times\text{–}80\times$** em `batch=1`, elevando a intensidade aritmética dos Tensor Cores de `1` para **`M=16` FLOPs/byte** (preenchendo exatamente o tile `m16n8k16`!).

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `<think>` Quenching / `Watt-Maxwell` (`T51`, `-35 pp` em `MATH-500`):** `T51` cortava uma cadeia sequencial discreta pelo meio baseando-se na entropia superficial de um único token. Em `SB-Latent`, a trajetória inteira do início ao fim ($m=1\dots M$) é mantida e refinada bidirecionalmente desde $t=0$: o conceito final $z_M$ e os intermediários $z_2\dots z_{M-1}$ co-evoluem antes da emissão.
   - **Vs. `Denoise-CoT` (`T24`, `AUC 0,663`):** `T24` apenas tentava adivinhar se um CoT discreto já emitido estava errado sem capacidade de refinamento latente contínuo.
   - **Vs. `Typed-EGraph-MDL` (`H-P8`):** Não exige DSL formal, regras equacionais nem verificador executável; treina diretamente sobre entropia cruzada de linguagem aberta.
   - **Vs. `SRF-Fold` (`H-P1`):** Não usa aritmética modular $\bmod 2^b$ nem EqProp; usa fluxo contínuo diferencial padrão compatível com Tensor Core `BF16`/`FP16`.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Acumulação de Erro e Alucinação Latente Silenciosa:** Sem oráculo nem feedback discreto entre etapas $m$ e $m+1$ durante os $K$ passos, o conceito $z_M^{(K)}$ pode convergir para uma média modal ("borrão semântico") em raciocínios com bifurcações lógicas rígidas (onde $50\%$ das soluções tomam caminho A e $50\%$ caminho B, a média $0{,}5 A + 0{,}5 B$ é inválida!).
   - **Custo de KV-Cache & Ativações:** Processar `M=16` vetores simultaneamente com atenção cruzada sobre $T_x$ multiplica o tráfego de KV-cache e ativações em $M\times$, podendo saturar a banda de KV em contextos muito longos ($T_x \ge 32\text{K}$) se $M \cdot K$ for grande.

---

### `H2-5` — `Galerkin-Think`: Projeção Espectral de Galerkin-Legendre & Quadratura Paralela

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `Galerkin-Think` (*Continuous Legendre-Galerkin Trajectory Projection & Gauss Quadrature Decoding*).
   - **Fronteira Atacada:** Fronteira 2 — Pensamento Silencioso em Linguagem Aberta (Sem Oráculo Formal).
   - **Origem:** **Métodos Espectrais de Galerkin-Ritz** e **Quadratura de Gauss-Legendre** da análise numérica de PDEs/EDOs (onde uma trajetória temporal inteira $z(\tau)$ para $\tau \in [-1, 1]$ é resolvida globalmente no espaço de coeficientes modais em vez de integração passo-a-passo no tempo).

2. **Mecanismo Concreto & Formulação Matemática**
   - **Expansão Ortogonal da Trajetória de Raciocínio:** Seja $z(\tau) \in \mathbb{R}^d$ ($\tau \in [-1, 1]$) a trajetória contínua de pensamento implícito entre a leitura da pergunta ($\tau = -1$) e a síntese da resposta ($\tau = +1$). Em vez de discretizar $\tau$ em $2.000$ passos autorregressivos, expandimos $z(\tau)$ nos primeiros $M$ **polinômios ortogonais de Legendre** $P_0(\tau), \dots, P_{M-1}(\tau)$ ($M \in \{6, 8\}$):
     $$z(\tau) = \sum_{m=0}^{M-1} c_m \, P_m(\tau), \qquad C = [c_0, \dots, c_{M-1}] \in \mathbb{R}^{M \times d}$$
   - **Resolução Global via Resíduo Fraco de Galerkin em 1 Lote de Quadratura:**  
     Dada a condição inicial codificada pelo prompt $z(-1) = h_x$, queremos que a trajetória satisfaça a dinâmica semântica do modelo $\partial_\tau z(\tau) \approx f_\theta(z(\tau); \text{KV}_x)$. Usando os **$Q$ nós e pesos de Gauss-Legendre** $\{(\tau_q, w_q)\}_{q=1}^Q$ ($Q = 16$, que integram exatamente polinômios até grau $2Q-1 = 31$!):
     1. Avaliamos todos os $Q$ pontos da trajetória em paralelo como um **único mini-batch de tamanho $Q=16$** através do backbone (apenas **1 ou 2 leituras dos pesos $W$ da DRAM**!):
        $$F_q = f_\theta\big(z(\tau_q);\; \text{KV}_x\big) \in \mathbb{R}^d, \qquad q = 1, \dots, Q$$
     2. Projetamos o campo de força avaliado nos $M$ modos ortogonais de Legendre usando a matriz fixa de quadratura $G \in \mathbb{R}^{M \times Q}$ ($G_{m,q} = \frac{2m+1}{2} w_q P_m(\tau_q)$) e a matriz de integração espectral exata $J \in \mathbb{R}^{M \times M}$ (que integra $\int_{-1}^{\tau} P_m(s)\,ds$ diretamente nos coeficientes!):
        $$C^{\text{new}} = C_{\text{init}}(h_x) + J \cdot \big(G \, F\big) \in \mathbb{R}^{M \times d}$$
     3. **Emissão Multi-Conceito Direta:** Lendo a trajetória reconstruída nos pontos equidistantes $\{\tau^{(1)}, \dots, \tau^{(B)}\} \subset [0, 1]$, o decodificador lê $B$ conceitos latentes simultaneamente e emite blocos de tokens em linguagem natural sem oráculo formal!
   - **Dimensões, Complexidade e Tráfego DRAM/SRAM:**
     - **Apenas 1 a 2 passadas de DRAM** (`Q=16` pontos em paralelo $\to$ `mma.m16n8k16` completo!) contra $2.000$ passadas sequenciais.
     - $G \in \mathbb{R}^{8\times 16}$ e $J \in \mathbb{R}^{8\times 8}$ são constantes minúsculas ($< 1\text{ KiB}$) residentes em registradores; zero *backprop* em inferência e zero ODE *stiff*.

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `Lax-Soliton` (`H-P9`, morto por QR sequencial $O(T)$):** `Lax-Soliton` tinha caminho crítico sequencial de comprimento $T$ e conservava ruído eternamente. `Galerkin-Think` resolve toda a trajetória em **quadratura paralela de tamanho $Q=16$** e comprime o sinal relevante em $M \le 8$ modos suaves de baixa frequência semântica, filtrando ruído de alta frequência automaticamente!
   - **Vs. `Sheaf-Hodge` (`H-P3`, morto por `gather/scatter`):** Nenhuma topologia irregular nem `atomicAdd`; apenas GEMM denso com $Q=16$ pontos de quadratura.
   - **Vs. `VOI-Tree` (`T22`, `-10 pp`) & `<think>` Quenching (`T51`):** Nenhuma busca heurística ruidosa em árvore discreta nem truncamento prematuro de cadeia verbal.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Suavidade vs. Raciocínio Discreto Descontínuo:** Polinômios de Legendre de grau $M \le 8$ têm excelente convergência exponencial para trajetórias analíticas suaves, mas sofrem **fenômeno de Gibbs** em raciocínios com saltos lógicos abruptos (ex.: mudança repentina de hipótese após descobrir uma contradição ou desvio condicional `if/else`!).
   - **Custo de Aprendizado Não-Trivial:** Como $F_q$ depende de $C$, 1 único passo de Picard espectral ($C^{\text{new}} = C_0 + J G F(C^{(0)})$) pode não atingir o ponto fixo se a dinâmica $f_\theta$ tiver constante de Lipschitz grande; aumentar para $K > 3$ iterações de Picard multiplica o tráfego de DRAM e a latência.

---

### `H2-6` — `IB-Jacobi-CoT`: Gargalo Informacional em Bloco com Relaxação de Jacobi & Portão JSD

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `IB-Jacobi-CoT` (*Information-Bottleneck Concept-Block Jacobi Decoding with Jensen-Shannon Acceptance*).
   - **Fronteira Atacada:** Fronteira 2 — Pensamento Silencioso em Linguagem Aberta (Sem Oráculo Formal).
   - **Origem:** **Princípio do Gargalo Informacional de Tishby** (*Information Bottleneck*: $\min I(X; Z) - \beta I(Z; Y)$), métodos iterativos paralelos de **Jacobi** para sistemas não-lineares, e **Divergência de Jensen-Shannon (JSD)** simétrica/limitada como proxy de auto-consistência distribucional sem oráculo formal.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Compressão Contínua por Bloco + Decodificação Multi-Conceito:**  
     Em vez de 1 token/passo ou $2.000$ tokens de `<think>`, o modelo mantém um **buffer contínuo de $B$ slots conceituais** $Z = [z_1, \dots, z_B] \in \mathbb{R}^{B \times d}$ ($B \in \{8, 12\}$), onde cada slot $z_b$ representa uma proposição comprimida ou grupo de $L_c \approx 4\text{–}8$ tokens naturais.
     1. **Inicialização em 1 Passada DRAM:** Um projetor causal leve inicializa os $B$ slots a partir do último estado escondido $h_t$: $Z^{(0)} = \text{InitBlock}(h_t)$.
     2. **Relaxação Paralela de Jacobi ($K = 2$ passos sobre `batch=B`):** Todos os $B$ slots são atualizados **simultaneamente** (usando máscara causal sobre o histórico passado $\text{KV}_{\le t}$ e atenção bidirecional *somente* intra-bloco $[1\dots B]$):
        $$\big(Z^{(k+1)}, P_{\text{tok}}^{(k+1)}\big) = \text{Model}\big(Z^{(k)} \mid \text{KV}_{\le t}\big), \qquad k \in \{0, 1\}$$
        onde $P_{\text{tok}}^{(k+1)} \in \Delta^{B \times L_c \times V}$ são as distribuições de probabilidade dos $B \times L_c$ tokens futuros emitidos em bloco!
     3. **Treino via Gargalo Informacional (Sem Oráculo Formal):** Os slots são regularizados por um prior variacional $p(Z) = \mathcal{N}(0, I)$ no espaço comprimido $d_{\text{ib}} \ll d$ ($z_b = W_{\text{up}} \tilde{z}_b$, $\tilde{z}_b \in \mathbb{R}^{d_{\text{ib}}}$):
        $$\mathcal{L}_{\text{IB}} = \mathcal{L}_{\text{NLL}}\big(P_{\text{tok}}^{(K)},\; Y_{t+1:t+B L_c}\big) + \beta_{\text{ib}} \sum_{b=1}^{B} D_{\text{KL}}\big(q_\theta(\tilde{z}_b \mid x_{\le t}) \,\|\, \mathcal{N}(0, I)\big)$$
     4. **Portão de Aceitação em Linguagem Aberta por JSD Intra-Iteração:** Como não há oráculo formal, aceitamos o maior prefixo contíguo $1 \dots b^*$ de conceitos cuja mudança distribucional entre os passos $k=1$ e $k=2$ convergiu (ponto fixo local de Jacobi medido por **Divergência de Jensen-Shannon limitada**, $0 \le \text{JSD} \le \ln 2$):
        $$b^* = \max \left\{ b \in \{1,\dots,B\} \;\middle|\; \forall j \le b:\; \text{JSD}\!\left(P_{\text{tok}, j}^{(1)} \,\|\, P_{\text{tok}, j}^{(2)}\right) \le \tau_{\text{jsd}} \right\}$$
        Assim, trechos previsíveis de linguagem natural aceitam $4\text{–}8$ conceitos em **2 passadas DRAM**, enquanto pontos de alta incerteza recuam graciosamente para $b^*=1$ sem corromper a prosa!

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `MTP K=6` em `Q4_K_M` (`VALIDATION.md`, `-30,7%` decode por baixa aceitação):** `MTP` clássico fazia rascunho unidirecional raso ($1$ cabeça MLP sem refinar os tokens rascunhados entre si), colapsando a aceitação para `33,5%` em `K=6`. Aqui os $B$ slots rascunham no espaço contínuo $Z$ e se **refinam bidirecionalmente em $K=2$ passos completos** em lote (`batch=B`) antes de amostrar.
   - **Vs. `Denoise-CoT` (`T24`, `AUC 0,663`):** `T24` usava um único escalar ruidoso sobre texto já gerado; `IB-Jacobi-CoT` usa o resíduo direto de ponto fixo $\text{JSD}(P^{(1)} \| P^{(2)})$ no próprio espaço de logits do bloco contínuo.
   - **Vs. `T51` (`<think>` Quenching):** Nunca corta um raciocínio em andamento; apenas comprime múltiplos tokens/passos previsíveis quando há convergência comprovada entre iterações.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Custo do Cabeçote Vocabular $V = 50.257$ em Paralelo:** Projetar $B \times L_c$ slots de saída para o vocabulário inteiro $V = 50\text{K}$ (ex. $8 \times 4 = 32$ posições) em cada passo $k=1, 2$ gera **$32 \times 50\text{K}$ logits (`~3,2 MiB` por passo!)**, consumindo banda DRAM e computação significativa apenas no `lm_head` + cálculo de `JSD` sobre 50K classes!
   - **Taxa de Aceitação em Alta Entropia:** Em linguagem natural criativa/aberta (onde a escolha de palavras tem alta entropia condicional), a JSD entre $k=1$ e $k=2$ pode permanecer $> \tau_{\text{jsd}}$ mesmo em $b=2$, derrubando $b^* \to 1$ e fazendo o modelo pagar **$2\times$ passadas de DRAM (`K=2`) para emitir apenas `1` conceito** (regressão de `tok/s` análoga à do `MTP K=6`!).

---

## Fronteira 3 — Plasticidade de Habilidades a ~20W (Além de Memorizar Fatos)

> **Problema Físico:** O `Hadamard-Syndrome` (`H-P5`) da Rodada 1 armazena fatos discretos em $O(1)$ com $0\%$ de alucinação, mas não aprende novos circuitos/habilidades algorítmicas (como novas regras composicionais ou operadores). Em regime contínuo de $\sim 20\text{ W}$ (sem *backprop* global com fita de ativações $O(LTd)$ em DRAM), o desafio é criar uma **regra estritamente local** que adquira habilidades novas continuamente **sem** explodir norma (`Titans`), **sem** estagnar (`T42 CTAL` não-SPD), e **sem** esquecer habilidades antigas (`T6 SlowAstrocyticMLP` / interferência).

---

### `H2-7` — `Stiefel-Oja-Skill`: Plasticidade Local em Variedade de Stiefel com Projeção no Núcleo Nulo & 3º Fator

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `Stiefel-Oja-Skill` (*Null-Space Projected Three-Factor Plasticity on the Stiefel Manifold*).
   - **Fronteira Atacada:** Fronteira 3 — Plasticidade de Habilidades a ~20W (Além de Memorizar Fatos).
   - **Origem:** Geometria Riemanniana na **Variedade de Stiefel** $\text{St}(r, d) = \{U \in \mathbb{R}^{d\times r} : U^\top U = I_r\}$, **Plasticidade Sináptica de 3 Fatores** (regra Hebbiana-Oja modulada por sinal de erro/recompensa local, Frémaux & Gerstner), e **Projeção Ortogonal de Aprendizado Contínuo** (*Orthogonal Gradient / Null-Space Projection* sem fita de backprop).

2. **Mecanismo Concreto & Formulação Matemática**
   - **Arquitetura de Camada Dual (Tronco Congelado + Banco de Habilidades na Stiefel):**  
     Cada bloco de camada $l$ possui um tronco pré-treinado congelado $W_{\text{base}, l}$ e um adaptador de habilidade não-linear composto por uma base ortonormal $U_l \in \text{St}(r, d)$ e pesos de acoplamento de circuito $M_l \in \mathbb{R}^{r \times r}$ ($r \ll d$, ex. $r=16, d=128$ ou $512$):
     $$h_l = W_{\text{base}, l} x_l + U_l \, \phi_{\text{skill}}\big(M_l U_l^\top x_l\big), \qquad \text{com } U_l^\top U_l \equiv I_r$$
   - **Regra Estritamente Local de 3 Fatores (Zero Backprop Global, Zero Fita de Ativações):**  
     Durante uma sessão contínua a $\sim 20\text{ W}$, o modelo recebe o erro da saída final $e_{\text{out}} = \hat{y} - y^* \in \mathbb{R}^{d_{\text{out}}}$ (ou sinal de recompensa/erro preditivo do próximo token) e projeta diretamente em cada camada $l$ por uma matriz aleatória fixa *Direct Feedback Alignment* (DFA) residente em SRAM ($B_l \in \mathbb{R}^{d \times d_{\text{out}}}$ congelada, ou via $e_l = B_l e_{\text{out}}$):
     1. **Cálculo Local no Subespaço Livre (Anti-Esquecimento):** Seja $P_{\text{old}, l} \in \mathbb{R}^{d\times d}$ o projetor ortogonal sobre o subespaço já ocupado pelas habilidades consolidadas ($P_{\text{old}, l}^2 = P_{\text{old}, l} = P_{\text{old}, l}^\top$, atualizado por *Gram-Schmidt* apenas ao fechar cada tarefa!). Projetamos o sinal local no complemento ortogonal:
        $$e_{l, \perp} = (I_d - P_{\text{old}, l}) e_l, \qquad x_{l, \perp} = (I_d - P_{\text{old}, l}) x_l$$
     2. **Atualização na Variedade de Stiefel por Retração de Cayley (Zero Explosão de Norma):**  
        Definimos o gradiente euclidiano local de 3 fatores (usando apenas variáveis locais $x_l$, ativação do ramo $z_l = U_l^\top x_l$, e erro local $e_{l,\perp}$):
        $$G_U = e_{l, \perp} \, \phi_{\text{skill}}(M_l z_l)^\top + x_{l,\perp} \, \big(M_l^\top (\phi'_{\text{skill}}(M_l z_l) \odot (U_l^\top e_{l,\perp}))\big)^\top$$
        E aplicamos o fluxo tangente antissimétrico na Stiefel (generalização da regra de Oja para matrizes ortonormais):
        $$A_l = \text{clip}\!\big(G_U U_l^\top - U_l G_U^\top,\; -\alpha_{\max}, \alpha_{\max}\big), \qquad U_l^{+} = \left(I_d + \frac{\eta}{2} A_l\right)^{-1}\left(I_d - \frac{\eta}{2} A_l\right) U_l$$
        (Via identidade de Woodbury no posto $2r \ll d$, a inversão custa apenas uma matriz $2r \times 2r$ — ex. $32\times 32$ — inteiramente em registradores/SRAM, **nunca** $d\times d$!)
     3. **Atualização Limitada do Circuito Interno $M_l$:**
        $$M_l^{+} = \text{spectral\_clamp}\!\Big(M_l - \eta_M \, \big(\phi'_{\text{skill}}(M_l z_l) \odot (U_l^\top e_{l,\perp})\big) z_l^\top,\; \rho_{\max}\Big)$$
   - **Invariantes & Custos:** $\|U_l\|_2 \equiv 1$ exato por construção; $\|M_l\|_2 \le \rho_{\max}$; memória extra de ativação para treino é **$O(1)$ em profundidade $L$** (não armazena grafo de backprop!).

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. Explosão de Norma tipo `Titans`:** A retração de Cayley mantém $U_l^\top U_l = I_r$ exato e `spectral_clamp` limita $M_l$, impedindo qualquer crescimento exponencial ou ilimitado da norma espectral mesmo após $10^6$ atualizações.
   - **Vs. `T42 CTAL` (não-SPD estagnado):** A métrica tangente na variedade de Stiefel $\langle \Delta_1, \Delta_2\rangle = \text{Tr}(\Delta_1^\top (I - \frac{1}{2}U U^\top)\Delta_2)$ é **estritamente definida positiva** em todo ponto, e o passo de Cayley é uma descida geodésica garantida sobre a direção projetada.
   - **Vs. `T6 SlowAstrocyticMLP` & `Hadamard-Syndrome` (`H-P5`):** Diferente de `T6`, não aplica máscara pós-FFN densa; diferente de `H-P5`, aprende novos operadores composicionais não-lineares $U_l \phi(M_l U_l^\top x_l)$, não apenas armazenamento estático de chaves-valor.
   - **Vs. `SRF-Fold` (`H-P1`) & `ZX-Rewrite-Net` (`H-P10`):** Zero passos iterativos de relaxação por token (1 passo fechado por atualização).

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Desalinhamento do DFA em Redes Profundas Não-Lineares:** Se $e_l = B_l e_{\text{out}}$ usar matrizes $B_l$ fixas aleatórias em camadas intermediárias distantes da saída ($L \ge 4$), o sinal $B_l e_{\text{out}}$ pode ter produto escalar negativo ou nulo com o gradiente verdadeiro em tarefas algorítmicas multi-etapa (composição $f \circ g$), causando estagnação de aprendizagem em camadas fundas!
   - **Saturação Dimensional do Núcleo Nulo:** Cada habilidade consome $r$ dimensões de $d$; após $K \approx d/r$ tarefas (ex.: $d=128, r=16 \implies 8$ habilidades), $(I_d - P_{\text{old}})$ colapsa para zero e o sistema para de aprender novas habilidades a menos que faça consolidação/compressão periódica.

---

### `H2-8` — `Lyapunov-TargetProp`: Alvos Locais em 1 Passo com Métrica SPD & Regra de Kaczmarz

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `Lyapunov-TargetProp` (*One-Step Difference Target Propagation with SPD Lyapunov Preconditioning and Normalized Kaczmarz Plasticity*).
   - **Fronteira Atacada:** Fronteira 3 — Plasticidade de Habilidades a ~20W (Além de Memorizar Fatos).
   - **Origem:** Teoria de Controle de **Lyapunov** ($V(e) = \frac{1}{2} e^\top P e$ com $P \succ 0$), **Difference Target Propagation (DTP)** sem *backpropagation* (Lee et al., 2015), **Algoritmo de Kaczmarz Normalizado** (NLMS) e **Elastic Weight Consolidation (EWC) Local Diagonal**.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Computação de Alvos Locais em 1 Passo Fechado (Zero Relaxação Iterativa):**  
     Cada camada $l \in \{1,\dots,L\}$ possui o mapa direto $h_l = f_l(h_{l-1}) = \sigma(W_l h_{l-1} + b_l)$ e um micro-inverso local aprendido $g_l(h_l) = \sigma(V_l h_l + c_l)$. Ao receber o sinal de alvo no topo $\hat{h}_L = h_L - \eta_L \nabla_{h_L} \mathcal{L}(h_L, y^*)$, cada camada calcula seu alvo local descendo da camada $L$ até $1$ em **1 única passagem fechada** (não precisa guardar matrizes jacobianas nem grafo de autograd de $f_1 \dots f_L$!):
     $$\hat{h}_{l-1} = h_{l-1} - g_l(h_l) + g_l(\hat{h}_l)$$
     (Note que quando $g_l \approx f_l^{-1}$, $\hat{h}_{l-1} = f_l^{-1}(\hat{h}_l)$ exatamente até 1ª ordem!)
   - **Regra de Atualização Sináptica SPD-Lyapunov + Kaczmarz + Rigidez Local:**  
     Definimos o erro local da camada $e_l = \hat{h}_l - h_l$ e uma matriz métrica **estritamente simétrica definida positiva (SPD)** fatorada $P_l = R_l^\top R_l + \epsilon I \succ 0$ ($\epsilon > 0$). A função de Lyapunov local $V_l(e_l) = \frac{1}{2} e_l^\top P_l e_l$ garante decréscimo monotônico sob a atualização normalizada estilo Kaczmarz-NLMS ponderada pela rigidez local acumulada $\Omega_l \ge 0$ (informação de Fisher empírica local calculada apenas de $e_l$ e $h_{l-1}$ da própria camada!):
     $$\Delta W_l = -\eta_W \, \frac{\big(P_l (f_l(h_{l-1}) - \hat{h}_l) \odot \sigma'(a_l)\big) \, h_{l-1}^\top}{\epsilon_k + \|h_{l-1}\|_2^2} \oslash \big(\mathbf{1} + \lambda \Omega_l\big)$$
     E o inverso local $g_l$ se auto-calibra localmente sobre pares ruidosos $h_{l-1} + \xi$ dentro da própria camada sem ver outras camadas:
     $$\mathcal{L}_{\text{inv}, l} = \|g_l(f_l(h_{l-1} + \xi)) - (h_{l-1} + \xi)\|_2^2 \quad \text{(atualizado localmente por regra delta idêntica)}$$
   - **Invariantes & Custos:** Pelo denominador $\epsilon_k + \|h_{l-1}\|_2^2$ (Kaczmarz normalizado), o salto no estado $\|\Delta W_l h_{l-1}\|_2$ é estritamente limitado por $\eta_W \|P_l e_l\|_2$ (**impossível explodir norma tipo `Titans`**!). Como cada camada só acessa $(h_{l-1}, \hat{h}_l)$ durante a passagem reversa de alvos, não há grafo de backprop global.

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `T42 CTAL` (não-SPD estagnado em 600 iters):** `T42` falhou precisamente porque sua matriz de aprendizado local não era simétrica definida positiva (violando a condição de Lyapunov). Aqui $P_l = R_l^\top R_l + \epsilon I \succ 0$ é SPD por construção.
   - **Vs. `Titans` (explosão de norma):** O denominador normalizado de Kaczmarz + rigidez $\Omega_l$ impõe região de confiança automática na magnitude do passo.
   - **Vs. `SRF-Fold` (`H-P1`) & `ZX-Rewrite-Net` (`H-P10`):** Zero laços iterativos de relaxação por amostra (apenas 1 passada de alvo $L \to 1$), evitando a parede `12 μs/kernel`.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Dessincronização do Inverso Local $g_l$ sob Plasticidade Contínua:** Quando $W_l$ muda rapidamente para adquirir uma nova habilidade B, $g_l$ ainda aponta para o inverso da matriz $W_l$ antiga da habilidade A! Durante o período em que $g_l \neq f_l^{-1}$, o termo $\hat{h}_{l-1} = h_{l-1} - g_l(h_l) + g_l(\hat{h}_l)$ pode ficar quase ortogonal ao erro real ou amplificar ruído entre camadas, causando estagnação ou necessidade de dezenas de passos de re-calibração de $g_l$ por amostra (violando o orçamento de $\sim 20\text{ W}$!).
   - **Sobrecarga de Memória & Tráfego ($2\times$ matrizes):** Manter $g_l$ junto de $f_l$ dobra o tráfego de pesos em DRAM se usado durante a inferência ou na camada de atualização.

---

### `H2-9` — `Dendritic-QR-Modular`: Recrutamento Dendrítico Não-Destrutivo por Resíduo com Oja + Kaczmarz Local

1. **Nome, Fronteira e Origem Interdisciplinar**
   - **Nome:** `Dendritic-QR-Modular` (*Residual-Driven Dendritic Branch Recruitment with Local Oja + Normalized Kaczmarz Plasticity*).
   - **Fronteira Atacada:** Fronteira 3 — Plasticidade de Habilidades a ~20W (Além de Memorizar Fatos).
   - **Origem:** Neurobiologia de **Compartimentos Dendríticos Não-Lineares Independentes** (cada ramo dendrítico atua como uma unidade computacional local antes da integração somática, Poirazi et al.; London & Häusser), combinada com **Decomposição Residual Incremental (estilo QR / Boosting Funcional)** e regras locais **Oja + Kaczmarz**.

2. **Mecanismo Concreto & Formulação Matemática**
   - **Estrutura Somática-Dendrítica Modular em Camada:**  
     Cada camada de circuito $l$ consiste em um núcleo congelado $W_{0,l}$ somado a uma árvore de **$B$ ramos dendríticos leves** (micro-circuitos não-lineares de posto $r \ll d$, ex. $r=8$), cada um armazenando apenas um par compacto $(U_{l,b}, V_{l,b}) \in \mathbb{R}^{d \times r} \times \mathbb{R}^{d \times r}$ e um protótipo de entrada $k_{l,b} \in \mathbb{R}^{d}$ ($\|k_{l,b}\|_2 = 1$):
     $$y_l(x) = W_{0,l} x + \sum_{b \in \mathcal{A}(x)} \alpha_b(x) \, V_{l,b} \, \sigma_{\text{dend}}\!\big(U_{l,b}^\top x\big)$$
     onde apenas $k_{\text{act}} \le 2$ ramos são ativados por entrada via similaridade cosseno normalizada com temperatura nítida $\alpha_b(x)$ (ou recrutados sob demanda quando o erro residual excede $\tau_{\text{new}}$).
   - **Aquisição de Novas Habilidades sem Esquecimento nem Backprop Global:**  
     Quando uma nova habilidade/tarefa é apresentada e os ramos congelados existentes produzem erro residual não-nulo $e_{\text{task}} = y^* - y(x)$:
     1. **Isolamento Estrutural:** Todos os ramos anteriores já consolidados ($b \in \mathcal{B}_{\text{frozen}}$) têm **taxa de aprendizado estritamente zero** (seus pesos nunca são sobrescritos!). Um ramo livre $b^*$ é recrutado para modelar exclusivamente o **resíduo** não resolvido pelos ramos antigos (como ortogonalização funcional de Gram-Schmidt).
     2. **Aprendizado Não-Supervisionado Local do Seletor/Detector Dendrítico $U_{l,b^*}$ (Regra de Oja Matricial):**  
        O subespaço de entrada do ramo aprende as direções de maior energia da nova habilidade mantendo ortonormalidade exata de norma limitada sem *backprop*:
        $$\Delta U_{l,b^*} = \eta_U \Big(x z^\top - U_{l,b^*} \big(z z^\top\big)\Big), \qquad z = U_{l,b^*}^\top x \in \mathbb{R}^r$$
        (A regra de Oja garante convergência para os $r$ principais autovetores da covariância da tarefa com $\|U_{l,b^*}\|_2 \to 1$, **zero explosão de norma**!)
     3. **Aprendizado Local Fechado do Efetor Dendrítico $V_{l,b^*}$ (Regra de Kaczmarz com Sinal Local de Camada):**  
        Seja $\psi = \sigma_{\text{dend}}(U_{l,b^*}^\top x) \in \mathbb{R}^r$ a saída não-linear do ramo dendrítico e $e_l$ o erro local projetado diretamente para o bloco somático (via acoplamento direto da saída $e_l = B_l (y^* - \hat{y})$ ou alvo local residual de camada única):
        $$\Delta V_{l,b^*} = \eta_V \, \frac{e_l \, \psi^\top}{\epsilon + \|\psi\|_2^2}, \qquad V_{l,b^*} \leftarrow V_{l,b^*} \cdot \min\!\left(1, \frac{\rho_{\max}}{\|V_{l,b^*}\|_F + \epsilon}\right)$$
     4. **Consolidação instantânea:** Quando o erro residual cai abaixo de $\tau_{\text{done}}$, o protótipo $k_{l,b^*}$ (média móvel normalizada das ativações da habilidade) é travado e o ramo $b^*$ entra em $\mathcal{B}_{\text{frozen}}$.
   - **Complexidade e Tráfego DRAM/SRAM ($\sim 20\text{ W}$):**
     - Cada ramo ($d=256, r=8$) ocupa apenas $2 \cdot 256 \cdot 8 + 256 = 4.352$ floats (**`8,5 KiB` em `FP16`**!).
     - Durante a inferência e durante a plasticidade, **não há FFN densa mascarada depois**: apenas os $k_{\text{act}} \le 2$ ramos selecionados são lidos e executados; **zero ativação tape** em DRAM.

3. **Diagnóstico Explícito contra o Cemitério Científico**
   - **Vs. `T6 SlowAstrocyticMLP` (`+0,36 BPB`):** `T6` executava uma FFN densa inteira e mascarava depois (desperdício computacional e roteador sufocado). Aqui cada ramo é um micro-circuito esparso de baixo posto executado seletivamente sobre o tronco congelado, com recrutamento explícito por erro residual!
   - **Vs. `Hadamard-Syndrome` (`H-P5`):** `H-P5` só retorna vetores estáticos `(key -> value)`; `Dendritic-QR-Modular` aprende novas **funções não-lineares paramétricas** $V_b \sigma(U_b^\top x)$ capazes de generalizar em entradas nunca vistas da nova habilidade algorítmica!
   - **Vs. `Titans` & `T42 CTAL`:** Oja garante $\|U_b\|_2 \to 1$, Kaczmarz normalizado limita $\|\Delta V_b\|$, e o congelamento pós-consolidação elimina interferência destrutiva sobre habilidades antigas.

4. **Vulnerabilidade Física/Matemática Antecipada (Convite ao Físico Cético)**
   - **Interferência de Roteamento (*Routing Collision*):** Mesmo que os pesos de um ramo antigo $b_1 \in \mathcal{B}_{\text{frozen}}$ estejam congelados com $0\%$ de alteração, se novas entradas da Tarefa 2 tiverem alta similaridade cosseno com o protótipo $k_{l, b_1}$ (ou se entradas da Tarefa 1 dispararem o ramo novo $b_2$ por causa de $\alpha_{b_2}(x) > 0$), a saída somada sofre **esquecimento funcional por erro de roteamento**, exigindo margem estrita ou detecção OOD na ativação do ramo!
   - **Divergência SIMT em Lote Grande / Limite Multi-Camada:** Em `batch > 1` (treino offline), diferentes amostras selecionam diferentes $b$, causando divergência de warp; além disso, se $e_l = B_l (y^* - \hat{y})$ for usado através de muitas camadas profundas sem alinhamento, sofre a mesma limitação de DFA que `H2-7` (a menos que operado em arquitetura rasa de adaptação somática ou combinado com alinhamento de sinal local).

---

## Síntese para a Auditoria do Físico Cético (Rodada 2)

Submetemos as 9 hipóteses (`H2-1`..`H2-9`) à régua impiedosa de Feynman/Shannon/Silício:
1. Na **Fronteira 1** (`H2-1`, `H2-2`, `H2-3`), a tensão central está entre **eficiência real em Tensor Core / SRAM no regime `batch=1`** vs. **limite de Shannon por byte de DNA** quando confrontado com `100M+` tokens. Qual delas não cai na armadilha SFU (`H2-3`) nem na armadilha `M=1`?
2. Na **Fronteira 2** (`H2-4`, `H2-5`, `H2-6`), a tensão central está entre **amortização real de DRAM via paralelismo em lote ($M$ conceitos / $Q$ nós de quadratura)** vs. **custo do `lm_head` sobre $V=50\text{K}$ (`H2-6`)**, **fenômeno de Gibbs em raciocínio descontínuo (`H2-5`)** ou **colapso modal em fluxo contínuo sem oráculo (`H2-4`)**.
3. Na **Fronteira 3** (`H2-7`, `H2-8`, `H2-9`), a tensão central está entre **aprendizado contínuo de habilidades algorítmicas novas sem backprop global nem explosão de norma** vs. **dessincronização de inverso (`H2-8`)**, **desalinhamento DFA em profundidade (`H2-7`)** e **colisão de roteamento (`H2-9`)**.
