# Discussão Consolidada: Visão do `Lumina V1` Multimodal e Arquitetura do `Nano Lumina`

**Data:** 23/11/2026  
**Contexto:** Consolidação de toda a discussão estratégica sobre a transição do `LLM2-Lab` (`FractalDeltaMemory`) para uso real, acoplamento multimodal (**`Lumina V1`**) e construção de um gerador/editor de imagens e GIFs sem censura e otimizado (**`Nano Lumina`**), reaproveitando o stack de **`Imagem IA`** e **`Treinar Meu VLM Anima.ipynb` (`AnimaDirector-8B`)**.

> [!NOTE]
> Este documento registra decisões conceituais, arquitetura-alvo e plano de dados para etapas **futuras**. Não altera o escopo científico atual da etapa de texto do `LLM2-Lab` nem adiciona código experimental sem solicitação explícita.

---

## 1. Estado Atual e Quando o Modelo Pode Ser Usado "Como Modelo de Verdade"

### 1.1 Onde o `LLM2-Lab` está hoje
O modelo campeão validado nas campanhas recentes em Colab NVIDIA L4 (`24 GB`) é o **`fractal_pcc_mtp_muon_bpe`**:
- **Arquitetura:** *Prelude → Core → Coda* (`FractalDeltaMemory` com 6 níveis compartilhados, fase áurea $\phi$, resíduo de valor $v_0$, canal associativo multi-lag), Multi-Token Prediction (`MTP`), otimizador `MuonAdamW` e kernel Triton DPLR com acumulação `FP32`.
- **Escala e métricas validadas** ([IA2_CAMPAIGN_010_COLAB_L4_BPE.md](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/docs/results/IA2_CAMPAIGN_010_COLAB_L4_BPE.md), [IA2_CAMPAIGN_011_PHASE1_ENERGY_CURRICULUM.md](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/docs/results/IA2_CAMPAIGN_011_PHASE1_ENERGY_CURRICULUM.md), [IA2_CAMPAIGN_012_PHASE2_TRITON.md](file:///c:/Users/Lux/Documents/ChatGPT/LLM%202/docs/results/IA2_CAMPAIGN_012_PHASE2_TRITON.md)):
  - **`7,45M`** parâmetros em inferência (`10,59M` no treino com cabeças MTP) e BPE `vocab=4096` treinado em TinyStories (`16,8 MB`).
  - **`0,8993 BPB`** em `val@3219` com currículo `512 → 1024 → 2048` (superando o baseline Transformer de `15,74M` nesse domínio controlado).
  - **`99–100%`** de acurácia associativa em `Byte-Binding @8192`.
  - **Estado $O(1)$ fixo na VRAM (`844.808 B/seq`)**, decodificação rápida (`~1,66k tok/s` com self-speculative MTP) e `36.666 tok/s` no treino `2048×4` com Triton v2.

### 1.2 Por que ainda é protótipo e quais são os degraus de uso real
Hoje ele ainda não funciona como assistente diário porque `7,45M` parâmetros em `16,8 MB` de histórias infantis (`vocab=4096`) não possuem conhecimento geral de mundo, código ou português, além de operar apenas como *base model* (completa continuações, sem formato de chat/SFT nem CLI interativo de sampling).

| Degrau | Escala e Dados Necessários | O que já entrega na prática |
|---|---|---|
| **Degrau 1 — Tarefas fechadas / RAG** | `~50M–150M` params · `vocab=16k–32k` · `1B–5B` tokens reais + SFT | Resumo, extração, classificação e perguntas sobre documentos longos no contexto (explorando estado $O(1)$ e memória associativa). Já pede dezenas de horas em L4/A100 ou GPU alugada maior. |
| **Degrau 2 — Assistente geral diário** | `~350M–1,5B` params · `15B–100B+` tokens + SFT/DPO | Conversa geral, instruções multi-passo e conhecimento amplo no nível de modelos compactos modernos (ex.: `0.5B–1.5B`). |

**Pré-requisitos de engenharia antes do uso real (além da escala):**
1. Pipeline de *streaming* para corpora grandes (FineWeb-Edu, Cosmopedia, código) em vez de `.bin` pequeno em RAM.
2. Estágio de **SFT (Supervised Fine-Tuning)** mascarando a *loss* nos tokens do usuário.
3. CLI/loop interativo de chat com template de conversa e *sampling* (`temperature`, `top_p`, *stop tokens*).

---

## 2. Como Funcionam Modelos Multimodais e Geradores de Imagem/GIF (Google vs. Open-Weights)

1. **Cérebros multimodais (família Gemini):** recebem texto, visão e áudio no mesmo espaço para **entender, raciocinar e planejar**.
2. **Geradores/editores visuais (ex.: Nano Banana / Veo / NovelAI Diffusion):** não geram pixels `1024×1024` token por token numa LLM causal 1D. Eles dependem de um **decodificador visual bidirecional em espaço latente**:
   - **VAE 2D (ou 3D para vídeo/GIF):** comprime a imagem/clip para um espaço latente compacto e reconstrói os pixels no final.
   - **DiT / U-Net (Difusão ou Flow Matching):** remove ruído em passos iterativos guiado pelo texto/referência.
   - **Por que o Nano Banana é forte em edição e velocidade:** o cérebro multimodal passa representações ricas (e não só um prompt curto) para o gerador, é treinado em milhões/bilhões de pares `(antes, instrução, depois)` e passa por **destilação de passos** (`4–8` passos em vez de `30–50`).

**Por que não treinar um gerador de pixels do zero no `FractalDeltaMemory`:**  
O `FractalDeltaMemory` atual é **causal 1D** (olha apenas para trás), enquanto imagem/GIF é uma grade **2D/3D espacial bidirecional**. Além disso, aprender anatomia, iluminação e física visual do zero exige dezenas de milhões de imagens e clusters multi-GPU — totalmente inviável em 1× L4/A100.

---

## 3. O Que Já Temos nos Projetos Paralelos e O Que Transfere

| Ativo existente | Como funciona hoje | Como entra no **`Lumina V1` + `Nano Lumina`** |
|---|---|---|
| **`LLM2-Lab` (`fractal_golden`)** | `FractalDeltaMemory` (`Prelude → Core → Coda`, DPLR + fase áurea $\phi$ + associativo multi-lag). | Vira o cérebro **`Lumina V1`** após escalar texto (`100M+`) e acoplar visão. |
| **`Treinar Meu VLM Anima.ipynb` (`AnimaDirector-8B`)** | QLoRA sobre `Qwen3-VL-8B-Instruct`, destilado do `Qwen 3.8 27B` uncensored em `1.080` fotos (`30 × 36` artistas) com validação `validate_anima_two_block`, exportado para `GGUF Q8_0` (`~8,1 GB`) + `mmproj-f16`. | **Os pesos do `Qwen3-VL-8B` não misturam** com o `FractalDeltaMemory`, mas **100% do pipeline de validação, o dataset sem censura e o próprio `AnimaDirector-8B` como professor/rotulador** transferem direto. |
| **`Imagem IA` (ComfyUI)** | `Anima DiT (2B / 2.9B)` + `Qwen3-0.6B` + `qwen_image_vae` (`16ch`) + `SnapRef` / `AnimaRoleRefKV` / `ControlNet` / `36` LoRAs. | Serve como **motor visual base** (VAE + DiT + injeção de referência) do **`Nano Lumina`**, otimizado por conector direto + destilação de passos. |

---

## 4. Arquitetura-Alvo da Visão no `Lumina V1` (Foco Multimodal)

### 4.1 Acoplamento Transformer + `FractalDeltaMemory`
Não há conflito entre usar um encoder Transformer na visão e o `FractalDeltaMemory` na linguagem, desde que operem como módulos conectados:

```text
Imagem(ns) / Frames ──▶ [Vision Encoder Transformer congelado: SigLIP 2]
                               │
                               ▼
                   [Projetor MLP + compressão espacial (mmproj)]
                               │  (vetores em d_model)
                               ▼
Texto + Tokens Visuais ──▶ [Prelude → Core (FractalDeltaMemory) → Coda] (Lumina V1)
```

* **Por que essa combinação favorece o `Lumina V1`:**
  - **Resolução maior sem explodir VRAM:** subir um `SigLIP 2` de `224px` (`49` tokens após compressão `4×`) para `384px–512px` (`196–256` tokens por imagem) melhora muito a leitura de detalhes finos (dedos, pupilas, acessórios, textos pequenos). Num Transformer tradicional, centenas de tokens visuais multiplicados por múltiplas imagens de referência ou frames incham o KV cache; no `FractalDeltaMemory`, o prefill é linear e o estado em VRAM permanece **$O(1)$ fixo**.

### 4.2 Receita de treino em estágios e alerta crítico sobre `dataset_anima_vlm.jsonl`
Analisando as tarefas gravadas pelo [build_custom_vlm_notebook.py](file:///C:/Users/Lux/.gemini/antigravity/brain/b98a4072-d1c0-4da3-99f3-f2b821026585/scratch/build_custom_vlm_notebook.py#L406-L555), nem todo registro serve para a mesma fase do `Lumina V1`:

1. **Estágio 1 e 2 (Alinhamento `mmproj` + `Prelude`):**
   - **USAR:** `caption_1img` e `pose_breakdown` (descrevem fielmente os pixels da imagem vinculada, entregando alinhamento espacial cirúrgico — `SUBJECTS`, `POSE/LIMBS`, `EXPRESSION`, `FRAMING`, `SEXUAL ACT` — sem censura), combinados com um dataset aberto de grande volume (ex.: `curated-danbooru-2026` em streaming para dar cobertura visual geral).
   - **FILTRAR FORA nesta etapa:** `anima_fusion` e `anima_free_scene`. Neles, o campo `"image"` aponta apenas para `char_img`, enquanto o texto descreve **outra pose/roupa/cenário** (de outro post ou inventado). Se entrarem no treino inicial do projetor, quebram a correspondência entre pixels e texto.
2. **Estágio 3 (SFT de Instrução / Direção de Cena):**
   - Aí sim entram `anima_fusion` e `anima_free_scene`, quando o `Lumina V1` já sabe enxergar e precisa aprender a manter identidade de personagem transferindo para novas cenas.

---

## 5. Arquitetura-Alvo do `Nano Lumina` (Foco Principal: Imagens + GIFs Otimizados e Sem Censura)

### 5.1 Correções arquiteturais importantes (o que NÃO fazer vs. como fazer certo)

1. **Não usar apenas um token âncora `<img_end>` (nem o antigo `GRM`):**
   - O `GRM` foi superado no projeto; a arquitetura vigente é `Prelude → Core (FractalDeltaMemory) → Coda`.
   - Comprimir uma instrução visual complexa através de **um único token `<img_end>`** cria gargalo e apaga informação espacial (onde está cada membro, objeto ou região a editar).
   - **Solução correta:** o conector visual do `Nano Lumina` deve consumir a **sequência completa de estados ocultos de saída do `Coda`** (tokens da imagem de entrada + tokens da instrução de edição).

2. **Como acoplar o `Lumina V1` ao `Anima 2.9B` e `qwen_image_vae`:**
   - O `Anima 2.9B` espera condicionamento no formato do `Qwen3-0.6B` e latentes 16 canais do `qwen_image_vae.safetensors`.
   - **Solução viável:** treinar um **conector leve (MLP / Cross-Attention)** que mapeia a sequência de saída do `Coda` do `Lumina V1` para o espaço de condicionamento esperado pelo `Anima 2.9B` (inicialmente congelado, depois refinado com LoRA em pares de edição).
   - Para edição (`imagem A → imagem B`), os latentes da imagem A entram pelo `qwen_image_vae` + mecanismos de referência que já existem no `Imagem IA` (**`SnapRef` / `AnimaRoleRefKV`**), enquanto o `Lumina V1` direciona o que muda e o que fica.

3. **Como gerar GIFs sem cair na armadilha de "bloco temporal com `_p0 → _p1`":**
   - Sequências `_p0, _p1, _p2` do Pixiv são **saltos discretos** entre quadros/variações, não são vídeo contínuo a `12–24 fps`. Tentar treinar um bloco temporal de vídeo do zero numa L4 usando `_p0 → _p1` geraria *morphing* e borrão.
   - **Solução correta em 2 etapas:**
     1. O `Nano Lumina` usa os pares `_p0 → _p1` para gerar **Keyframes consistentes** (Frame Inicial e Frame Final mantendo personagem, fundo e estilo enquanto muda pose/ação/expressão).
     2. Um modelo **I2V *First-Last-Frame* com VAE 3D já pré-treinado e destilado** (ex.: Wan I2V ou LTX-Video em FP8/GGUF a `4–8` passos) preenche os frames intermediários fluidos e exporta em `.gif`/`.webp`.

### 5.2 Onde está a otimização real (menos consumo e mais velocidade que o fluxo atual)

| Gargalo atual | Otimização no `Nano Lumina` | Impacto esperado |
|---|---|---|
| **20–30 passos × 2 (CFG)** = `40–60` passagens no DiT | **Destilação de passos** (DMD2 / Consistency / MeanFlow) para **`4–8` passos sem CFG** | Maior ganho real: **`5×–8×`** mais rápido por imagem. |
| **Precisão FP16/BF16 pesada no decoder** | Quantização **`FP8` / `INT4` / `GGUF`** + `torch.compile` | Redução forte de VRAM para caber confortável em 1 GPU (`16–24 GB`). |
| **Dois cérebros separados (`27B`/`8B` + `0.6B`)** | **Cérebro único (`Lumina V1`)** via conector direto + estado $O(1)$ | Elimina troca de modelos na VRAM e preserva contexto visual multi-referência. |
| **Pesquisa avançada futura (longo prazo)** | *Linearization* / destilação arquitetural trocando a Self-Attention $O(N^2)$ de um DiT pré-treinado por blocos bidirecionais/2D do `FractalDeltaMemory` | Custa `~1–5%` do treino do zero (ainda exige GPU dedicada forte, fora da L4 gratuita). |

---

## 6. Estratégia de Dados e Curadoria para o `Nano Lumina`

### 6.1 Situação atual no disco e separação de lotes
Conforme [contagem_artistas.txt](file:///c:/Users/Lux/Downloads/chibi/contagem_artistas.txt):
- **Lote do `AnimaDirector-8B` (`vlm_30_pronto`):** **`1.080` imagens** (`30` por artista × `36` artistas). **Não mexer.** Já é o tamanho ideal para treinar o QLoRA sobre o `Qwen3-VL-8B` com o `Qwen 3.8 27B`.
- **Backup bruto atual:** **`5.575` imagens** em `36` pastas (`11` pastas grandes de `230–417` imagens somam `3.343` fotos = `60%`; `25` pastas médias/menores de `40–190` somam `2.232` fotos = `40%`).

### 6.2 Por que expandir o backup bruto de `5.575` para `8.000–10.000` imagens
Nem toda foto do backup gera um par de edição válido (`_p0 → _p1`): há posts de imagem única, variações quase idênticas (só texto/marca d'água) e compilados desconexos.
- `5.575` fotos brutas rendem cerca de **`1.500–2.500` pares limpos**.
- **`8.000–10.000` fotos brutas** rendem cerca de **`3.500–4.500` pares limpos de edição**, faixa bem mais sólida para o `Nano Lumina` generalizar sem viciar em poucos traços.

### 6.3 Regras práticas de expansão e anotação barata
1. **Meta de expansão:** adicionar **`+15 a +25` artistas novos** (chegando a **`50–60` pastas**), com **teto de `100–250` imagens por artista** (e completando pastas atuais com `40–70` fotos até `~120–150` se houver bons posts).
2. **Prioridade de coleta:** posts do Pixiv com **sequências de `2 a 6` páginas (`_p0 → _p1 → _p2`)** do mesmo personagem/enquadramento mudando expressão, roupa, pose ou etapa da cena, variando tons de pele, biotipos, ângulos e cenas de `2+` personagens.
3. **Pré-filtro automático em Python (zero custo de GPU):** antes de chamar o VLM, agrupar por `post_id` e comparar pares adjacentes:
   - Quase idênticas (`>98%`): descartar (variação só de texto/censura mínima).
   - Totalmente diferentes (outra cena/personagem): manter só como imagem única para o `Lumina V1`, fora do treino de edição.
   - Mudança real sobre a mesma base: enviar o par `(_p0, _p1)` para rotulagem.
4. **Rotulagem em lote com o `AnimaDirector-8B` (`Q8_0`):** depois de treinado nas `1.080` fotos, **ele mesmo** (em vez do `27B`, ~`3×` mais rápido e em 1 GPU) gera:
   - `caption_1img` / `pose_breakdown` para as imagens individuais;
   - **Instruções de edição** para os pares `(_p0, _p1)` (*"mantenha personagem e cenário, mude expressão/roupa/pose de X para Y"*).
5. **Equilíbrio no treino (*anti-viés*):** aplicar teto de pares por artista (*cap*) e *artist-balanced sampling* para que as pastas maiores não dominem os gradientes.

---

## 7. Roteiro Consolidado (Ordem de Execução)

1. **Agora — Base de Texto + VLM Professor:**
   - Concluir o treino do `AnimaDirector-8B` com as `1.080` fotos do `vlm_30_pronto` (respeitando o limite atual de cota no Colab).
   - Avançar a escala e corpus real do `LLM2-Lab` (`fractal_golden`) rumo à faixa útil (`50M–150M+`, BPE maior, SFT).
2. **Em paralelo (sem gastar GPU) — Dataset `8k–10k`:**
   - Expandir o backup bruto de `5.575` para `8.000–10.000` imagens (`50–60` artistas, foco em sequências de `2–6` páginas).
3. **Quando o `AnimaDirector-8B` estiver pronto — Destilação de Dados:**
   - Rodar o pré-filtro de pares `(_p0, _p1)` + rotulagem automática de legendas e instruções de edição usando o `AnimaDirector-8B`.
4. **Visão no `Lumina V1`:**
   - Acoplar `SigLIP 2` (preferencialmente `384px+` aproveitando o estado $O(1)$) + `mmproj` na entrada do `Prelude`.
   - Treinar Estágio 1/2 apenas com `caption_1img` + `pose_breakdown` + corpus visual aberto; aplicar `anima_fusion` e `anima_free_scene` só no SFT final.
5. **Construção do `Nano Lumina`:**
   - Treinar o conector `Coda → espaço Qwen3-0.6B` acoplado ao `Anima 2.9B` + `qwen_image_vae` + `SnapRef` com os pares `(_p0, _p1)`.
   - Aplicar destilação de passos (`4–8` steps) + quantização (`FP8`/`INT4`) e acoplar I2V *First-Last-Frame* para GIFs.
