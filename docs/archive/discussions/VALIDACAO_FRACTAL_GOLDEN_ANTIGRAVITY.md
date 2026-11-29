# Validação do `fractal_golden` — roteiro para o Antigravity

Data: **15/11/2026**. Referência experimental: **IA2 001–006**, em especial a revisão `dd6797d62083fdac801557149315c2270b54cb8f` da campanha 006.

**Finalidade:** transformar os resultados promissores em evidências reproduzíveis, esclarecer as limitações e decidir com critérios explícitos se o `fractal_golden` merece continuar como candidato principal. Este documento especifica trabalho futuro; seus checklists não representam testes já executados.

**Orientação ao Antigravity:** conduzir as etapas abaixo em ordem, reaproveitando evidências válidas e registrando resultados negativos. Manter o desenvolvimento focado no Golden, mas preservar controles fixos. Não é necessário reabrir todas as famílias históricas nem implementar simultaneamente todas as tecnologias do roadmap.

## 1. Objetivo, escopo e riscos

“Validar o Golden” precisa resultar em conclusões separadas:

| Dimensão | Pergunta a responder |
|---|---|
| Correção | A implementação é causal, numericamente estável e reproduzível? |
| Qualidade | A melhora de linguagem reaparece em sementes novas e dados reservados? |
| Mecanismo | O ganho vem da fase, do residual de valor, do canal associativo ou de outra diferença? |
| Memória | O modelo recupera associações novas, resiste a interferência e usa contexto distante? |
| Integração | Um único checkpoint combina linguagem e recuperação? |
| Custo | Qual vantagem existe em parâmetros, tempo, energia, estado e VRAM total? |
| Escala | Essas propriedades persistem após aumentar capacidade, corpus ou mudar precisão/tokenização? |

Nenhum experimento isolado valida todas essas dimensões. O resultado final pode ser, por exemplo, “boa opção para geração incremental com estado compacto, mas com maior custo de treino”. Isso é uma conclusão útil.

Riscos principais: seleção repetida sobre a mesma validação; uma única semente; baseline que não aprendeu a tarefa; comparação entre otimizações diferentes; atribuição causal sem ablação; mudança simultânea de vários fatores; perda de checkpoints/proveniência; expansão da matriz além do orçamento.

Antes de mudanças substanciais, registrar plano, riscos e critérios de aceitação. Seguir o `AGENTS.md`, incluindo isolamento dos experimentos fractais em `experiment/fractal-lrm`, preservação do Transformer causal e proibição de sobrescrever datasets, checkpoints ou execuções. Na auditoria o checkout estava em `llm-ideas`: resolver o isolamento sem mover ou perder alterações locais de outros trabalhos. Não adicionar famílias arquiteturais fora da etapa solicitada.

## 2. Evidência disponível e o que ela ainda não demonstra

Fontes internas, com caminhos relativos à raiz do repositório:

- `docs/results/IA2_CAMPAIGNS_001_006.md`.
- `llm2-ia2-campaign-001-results.zip` até `llm2-ia2-campaign-006-results.zip`.
- `VALIDATION.md` e `docs/RESEARCH_ROADMAP.md`.
- Executor: `src/llm2/research/ia2_benchmark.py`.
- Modelo e kernels: `src/llm2/architectures/fractal_delta.py`, `src/llm2/architectures/state_kernels.py`.
- Dados e avaliação: `src/llm2/research/stories_data.py`, `stories_worker.py`, `binding_data.py`, `binding_worker.py`.
- Geração: `src/llm2/research/decode_cache.py`, `decode_optimization.py`.

Na análise que originou este roteiro, foram conferidos os resumos e metadados dos seis ZIPs e trechos relevantes do código. Os hashes dos cinco arquivos centrais verificados contra a revisão Git da 006 coincidiram com sua proveniência. Diferenças de finais de linha no checkout Windows não devem ser confundidas com mudanças de implementação.

Foi executado localmente `python -m pytest -q tests/test_fractal_delta.py`: **24 passed**. Isso é evidência de correção nesse ambiente e nesse conjunto de testes. As campanhas e medições CUDA não foram repetidas nessa análise. Os demais testes relatados em `VALIDATION.md` pertencem às execuções históricas indicadas ali.

### 2.1 Achados que devem orientar a validação

| Achado conferido | Consequência |
|---|---|
| Todas as campanhas usam semente 341 para linguagem e 311 para binding | Seis campanhas não equivalem a seis replicações independentes |
| O dataset de linguagem tem o mesmo fingerprint nas seis campanhas | A validação foi reutilizada na seleção das variantes |
| `golden` supera `pure` em linguagem nas escalas med e big | Há sinal favorável que merece confirmação entre sementes |
| Na 006, linguagem e binding usam treinamentos inicializados separadamente | Ainda não foi demonstrada a combinação das capacidades em um único checkpoint |
| `transformer_big` acerta 3,125% no binding original já em 256 bytes | Sua falha em 8K não isola perda de retenção distante |
| Binding v2 usa 64 chaves possíveis, 64 valores possíveis, alfabetos separados e registros estruturados | O teste é uma prova específica de recuperação, não uma medida geral de memória textual |
| Validação TinyStories: 630 histórias, mediana 769 bytes, máximo 3.219 | `@3219` é uma média em histórias de tamanhos variados |
| Cerca de 38,82% dos bytes de validação estão após a posição 512 e 0,884% após 2.048 | A média global não caracteriza sozinha o comportamento nas posições mais distantes |
| `pure_big` já obtém 0,7359 NLL longa; `golden_big`, 0,7282 | A extrapolação não pode ser atribuída integralmente à fase áurea |
| O benchmark usa CUDAGraph para Golden e não para Transformer | O ganho de velocidade mistura arquitetura e implementação |
| O decode do Transformer usa KV local de 256 posições, enquanto a NLL longa é calculada antes da troca para esse adaptador | A qualidade e o custo mostrados não correspondem necessariamente à mesma política de atenção |

### 2.2 Referência quantitativa da campanha 006

| Medida | Golden big | Transformer big |
|---|---:|---:|
| Parâmetros únicos | 864.869 | 1.091.328 |
| NLL @256 | 0,770673 | 0,767964 |
| NLL @512 | 0,743670 | 0,739996 |
| NLL com janela até 3.219 | 0,728179 | 1,425595 |
| Tempo registrado de treino de linguagem | 1.095,35 s | 306,46 s |
| Pico alocado no treino | 2.467.917.312 B | 555.701.248 B |
| Estado do decode por sequência | 422.916 B | 1.572.872 B, KV local 256 |
| Decode incremental, após prefixo de 7.936 bytes | 1.861,59 B/s | 231,70 B/s |
| Tempo até o primeiro byte, no benchmark aquecido | 0,2843 s | 0,0571 s |
| Prefixo + geração de 256 bytes, compilação prévia excluída | 0,4212 s | 1,1576 s |

Esses valores correspondem a aproximadamente **20,75% menos parâmetros**, **3,57× mais tempo de treino**, **4,44× mais VRAM de treino**, **8,03× mais throughput incremental** e **2,75× de vantagem no tempo total dessa geração** para Golden. O primeiro byte levou aproximadamente 4,98× mais tempo. São observações do protocolo atual, não constantes universais.

O `fractal_delta_big` permanece um controle útil: gera aproximadamente 33% mais rápido que Golden, custa menos para treinar e perde em NLL. A decisão deve considerar essa troca.

## 3. Prioridades e condições de avanço

| Prioridade | Trabalho | Condição de encerramento |
|---|---|---|
| P0 | Proveniência, integridade, protocolo congelado e correção | Resultados auditáveis e nenhuma falha conhecida que invalide a comparação |
| P1 | Replicação entre sementes, controles qualificados e custo justo | Conclusão limitada ao regime atual: vantagem, não inferioridade, ausência de vantagem ou inconclusivo |
| P2 | Mecanismos, memória difícil, contexto e capacidades no mesmo checkpoint | Identificação do que generaliza e de qual componente contribui |
| P3 | BF16, BPE, aumento de escala e compartilhamento parcial | Cada novo regime recebe validação própria antes de alegações sobre ele |

P0/P1 são necessários para confirmar a seleção atual. P2 é necessário para alegações sobre mecanismo e memória geral. P3 é necessário para alegações de suporte e escala futura. Não é preciso implementar P3 inteiro para concluir P1.

## 4. P0 — Auditoria, reprodução e correção

### V01 — Congelar o experimento e preservar os artefatos

- [ ] Criar identificador de protocolo e revisão imutável de código para a confirmação.
- [ ] Registrar configurações resolvidas por braço, sementes, GPU física, versões, precisão e backends realmente usados.
- [ ] Verificar integridade dos ZIPs, manifests, hashes e correspondência entre cada resumo e seus registros por execução.
- [ ] Localizar os pesos reais e estados de treino finais. A presença de `metadata.json` em um ZIP não prova que `model.safetensors` e o estado retomável estejam disponíveis nele.
- [ ] Conferir SHA-256 dos pesos localizados e preservar o vínculo tarefa → execução → checkpoint → avaliação.
- [ ] Se os pesos antigos não estiverem disponíveis, registrar a limitação; uma reprodução nova deve receber novo identificador.
- [ ] Conservar exemplos e resultados por documento/sequência, além de agregados. A compactação atual remove detalhes úteis do binding.
- [ ] Reexecução não pode sobrescrever diretórios existentes. Reutilização de calibração deve validar dados, código, configuração, tarefa e ambiente, e não apenas a existência de `selection.json`.

**Aceitação:** uma execução pode ser reconstruída a partir de seus artefatos e não depende de arquivos não identificados ou de configuração implícita.

### V02 — Fixar hipóteses, métricas e análise antes das novas rodadas

- [ ] Definir contraste primário: `golden_big` versus `pure_big`, NLL por byte em validação com janela 512.
- [ ] Definir antecipadamente contrastes secundários: Transformer, contexto longo, binding e custo.
- [ ] Reservar a semente histórica para reprodução; escolher sementes novas para confirmação.
- [ ] Fixar número de sementes, orçamento por tarefa, política de falhas e método de intervalo de confiança.
- [ ] Registrar como serão tratadas múltiplas comparações e análises exploratórias.
- [ ] Definir os critérios da seção 10 antes de observar novos resultados; alterações posteriores geram nova versão do protocolo.
- [ ] Manter um teste final intocado. Verificar se a partição historicamente chamada `test` foi realmente preservada; se foi consultada para seleção, criar outro conjunto reservado.

**Aceitação:** um resultado ruim não pode mudar retroativamente a métrica principal, o baseline, a semente ou o orçamento.

### V03 — Confirmar os invariantes de implementação

Reaproveitar os testes existentes e estendê-los onde houver lacunas, especialmente nas opções exatas do Golden big.

- [ ] Causalidade: mudar o futuro não altera logits anteriores; executar também sondas de gradientes causais.
- [ ] Equivalência de forward e backward entre referência sequencial e execução por blocos.
- [ ] Paridade entre sequência completa e streaming com cortes irregulares, incluindo 1, 63, 64, 65, fronteiras repetidas e início em offset não zero.
- [ ] Paridade de logits entre eager, compilado e CUDAGraph, com tolerâncias registradas antes do teste e justificadas por precisão/backend.
- [ ] Conferir estados finais, posição de fase, buffers de convolução e memória associativa, além dos logits.
- [ ] Repetir com pesos treinados, batch maior que 1 nos caminhos que o suportam e sequências heterogêneas com padding.
- [ ] Rejeitar explicitamente shapes/dtypes/estados incompatíveis e configurações fora do suporte declarado.
- [ ] Verificar loss FP32, RMSNorm com acumulação FP32, RoPE/fase em FP32 e dropout zero em avaliação.
- [ ] Verificar perdas/gradientes finitos e memorização de lote pequeno.
- [ ] Contar parâmetros únicos por enumeração e fórmula; preservar embedding/head compartilhados.
- [ ] Verificar a fórmula de bytes de estado contra o armazenamento real, distinguindo aliases de buffers independentes.
- [ ] Demonstrar ausência de contaminação entre sequências quando o estado é reiniciado e continuidade correta quando é preservado.

Para testes estritos de retomada: CPU FP32, SDPA math, mesmo código/ambiente, dropout ativo e acumulação de gradientes ativa. Comparar a próxima atualização retomada com a ininterrupta, incluindo parâmetros, objetivo, otimizador, scheduler, RNGs, sampler e contadores. Checkpoints somente após optimizer-step completo, scheduler e `zero_grad`.

Testar salvamento/carregamento do compartilhamento de pesos. Tratar transferência de pesos entre configurações como outro experimento; não enfraquecer verificações de compatibilidade para permitir retomada.

**Aceitação:** todos os invariantes obrigatórios passam nos caminhos declarados. Teste CUDA pulado não equivale a suporte CUDA verificado. Divergência deve ser investigada antes de produzir rankings científicos.

### V04 — Conferir dados, máscaras e contagem das avaliações

- [ ] Confirmar deduplicação exata e separação por documento antes de treino/calibração/validação/teste.
- [ ] Investigar duplicatas próximas entre partições; registrar método e limitações, sem declarar ausência de contaminação apenas porque hashes exatos diferem.
- [ ] Garantir que calibração de LR utiliza apenas a partição de calibração derivada do treino.
- [ ] Conferir que cada byte válido é pontuado uma vez, com tails incluídos e BOS/padding excluídos dos alvos.
- [ ] Testar um exemplo mínimo de cada formato de dados contra uma implementação simples e independente de sua loss.
- [ ] Distinguir bytes de entrada, alvos de treino, tokens processados com repetição, bytes únicos de corpus e validação.
- [ ] Verificar convenções de BOS/EOS em treino, avaliação e geração. Não favorecer um braço por uma convenção diferente.
- [ ] No binding, demonstrar que a resposta não está disponível na posição consultada e que nenhum parser de avaliação alimenta o estado do modelo.
- [ ] Preservar exemplos contrafactuais completos para inspeção e testes de invariância.

**Aceitação:** métricas reproduzíveis a partir dos logits/alvos e cobertura documentada, sem vazamento conhecido nem denominadores ambíguos.

## 5. P1 — Confirmar a seleção e qualificar os controles

### V05 — Replicação com sementes novas

Matriz inicial recomendada, na escala big da 006 e ainda em byte-level/FP32:

| Braço | Papel |
|---|---|
| `fractal_golden_big` | Candidato principal |
| `fractal_pure_big` | Controle direto da fase |
| `transformer_big` | Referência externa de linguagem e custo |
| `fractal_delta_big` | Controle de quatro níveis e alternativa de menor custo |

- [ ] Fazer piloto operacional com poucas execuções, sem tratá-lo como confirmação.
- [ ] Planejar **cinco sementes novas pareadas** para o contraste primário. Três podem servir como triagem, com conclusão explicitamente preliminar.
- [ ] Manter dados, contagem de alvos, scheduler, dropout e horizonte iguais entre braços no contraste com dados igualados.
- [ ] Compartilhar o fluxo de exemplos entre braços de um par; registrar separadamente sementes de inicialização, sampler, dropout e avaliação.
- [ ] Para `golden`/`pure`, conferir igualdade dos pesos comuns na inicialização quando o objetivo for isolar a fase. Mesma semente sozinha não garante isso se a construção consumir RNG de forma diferente.
- [ ] Balancear ordem das execuções e GPUs físicas; evitar que um braço fique sempre na mesma placa ou no mesmo momento da sessão.
- [ ] Relatar cada semente, diferença pareada, média, dispersão, intervalo e todas as execuções planejadas, incluindo falhas.
- [ ] Se o efeito não se repetir, investigar e classificar como não confirmado; não selecionar apenas sementes favoráveis.

Cinco sementes reduzem uma lacuna importante, mas não garantem poder estatístico. Se o intervalo continuar amplo, a conclusão é inconclusiva. Qualquer ampliação da amostra deve seguir uma política registrada, sem repetir até obter significância.

### V06 — Qualificar o Transformer e a calibração de hiperparâmetros

- [ ] Conferir forward/backward, causalidade, máscaras, posição, loss e convergência do Transformer na tarefa curta.
- [ ] Calibrar LR e, se necessário, currículo do binding com orçamento explícito para todos os braços. Atualmente o LR escolhido em linguagem é reaproveitado no binding.
- [ ] Considerar que a taxa vencedora de linguagem foi o limite superior da grade histórica (`0,003`); a grade pode não localizar o ótimo. Ampliar somente na calibração, igualmente para os candidatos comparados.
- [ ] Separar busca de hiperparâmetros do treino confirmatório; publicar custo e tentativas da busca.
- [ ] Demonstrar aprendizado fora da amostra no binding @256 antes de interpretar a curva de retenção do Transformer.
- [ ] Usar um controle positivo da tarefa que a resolva e um controle negativo que não tenha acesso à escrita relevante. Um oráculo de avaliação não pode ser usado para escrever o estado do candidato.
- [ ] Se o Transformer continuar sem aprender, relatar “baseline não qualificado para o contraste de retenção”; seu resultado ainda pode ser descrito como comportamento da configuração testada.

**Critério operacional proposto para qualificação do binding curto:** pelo menos 95% de acurácia pareada em mapas novos @256/32 escritas nas sementes de qualificação. É um limiar de trabalho a congelar previamente, não um padrão universal. Se não for alcançado, diagnosticar antes de concluir inferioridade de retenção.

### V07 — Comparar com orçamento justo

Executar contrastes distintos; não tentar impor simultaneamente igualdade de parâmetros, dados, tempo e FLOPs.

| Contraste | Igualar | Medir |
|---|---|---|
| Dados iguais | Corpus, alvos processados, contexto e política de avaliação | Qualidade final, tempo e memória |
| Parâmetros próximos | Parâmetros únicos totais e separação embedding/backbone | Qualidade e custo; compartilhamento não elimina computação repetida |
| Tempo de GPU igual | GPU/precisão e orçamento medido comparável | Qualidade atingida e alvos processados |
| Qualidade alvo | NLL alvo definida antes da rodada | Tempo, alvos, VRAM e energia, se disponível, até atingir o alvo |
| FLOPs estimados | Convenção e operações cobertas pelo estimador | Qualidade e divergência entre estimativa e custo medido |

- [ ] Publicar curvas qualidade × alvos e qualidade × tempo, não apenas o último ponto.
- [ ] Separar tempo de atualizações, validação/checkpoint, compilação, preparação e custo completo da campanha.
- [ ] Registrar explicitamente quando um braço não atinge a qualidade alvo dentro do orçamento; não descartar essa execução.
- [ ] Identificar FLOPs como estimativas, com fórmulas, backward, recorrência repetida e exclusões. Não derivar aceleração real apenas dessa conta.
- [ ] Comparar também qualidade × memória de estado e qualidade × custo de geração.

**Aceitação:** qualquer alegação de eficiência identifica o recurso economizado e a qualidade preservada. Uma vantagem em parâmetros pode coexistir com maior custo de treino.

### V08 — Avaliação final reservada e generalização de corpus

- [ ] Após congelar arquitetura e hiperparâmetros, executar a bateria final nos checkpoints pré-especificados, sem escolher a melhor semente a posteriori.
- [ ] Avaliar a partição reservada uma vez para essa decisão; se passar a orientar desenvolvimento, ela vira validação e será necessário outro teste.
- [ ] Escolher previamente pelo menos um corpus de características diferentes de TinyStories, com revisão, licença, hashes e separação documentada.
- [ ] Distinguir avaliação fora de domínio sem atualização de pesos de um novo treino completo no segundo corpus; os dois respondem perguntas diferentes.
- [ ] Para extrapolação textual, selecionar documentos realmente longos em quantidade suficiente. Não concatenar histórias independentes e apresentar isso como coerência de um documento longo.

**Aceitação:** relatar onde a vantagem se mantém, desaparece ou se inverte. Bom resultado apenas em TinyStories sustenta uma conclusão restrita a esse regime.

## 6. P2 — Explicar o ganho e testar memória/contexto

### V09 — Isolar a contribuição da fase e da escolha de φ

Executar ablações treinadas; desligar um componente após o treino é diagnóstico complementar e pode causar mudança de distribuição.

Controles úteis, mantendo orçamento de ajuste comparável:

- [ ] Sem fase (`pure`).
- [ ] Golden com as frequências atuais e escalas aprendidas.
- [ ] Mesmas frequências Golden com escalas fixas, isolando a adaptação por cabeça/nível.
- [ ] Uma família alternativa de frequências geométricas, com faixa selecionada na calibração e comparação sob orçamento equivalente.
- [ ] Frequências aleatórias fixas, com magnitude/faixa controladas e sementes próprias registradas.
- [ ] Frequências aprendidas, se incluídas, com contagem e custo adicionais explícitos.

**Detalhe matemático importante:** a implementação atual usa, para `n` pares rotacionados,

```text
omega_i = pi / phi^(1 + 12*i/n)
        = (pi/phi) * (phi^12)^(-i/n)

pi/phi ≈ 1,941611
phi^12 ≈ 321,996894
```

Portanto, essa grade também pode ser descrita como espaçamento geométrico com escala inicial e base específicas. Trocar apenas a parametrização e manter exatamente as mesmas frequências não cria uma ablação. Duas grades geométricas com os mesmos extremos e o mesmo número de pontos podem ser idênticas; verificar os tensores efetivos.

É possível demonstrar que determinada faixa de frequências funciona melhor sem demonstrar uma propriedade exclusiva de φ. Testar autocorrelação/semelhança das codificações por distância, quase colisões e estabilidade numérica pode ajudar, mas não transforma um teste finito em prova de ausência de colisões.

**Aceitação:** atribuir o ganho à rotação, à faixa de frequências ou às escalas aprendidas conforme o contraste que o sustenta. Reservar alegações específicas sobre φ para evidência que distinga essas explicações.

### V10 — Isolar residual de valor, canal associativo e compartilhamento

- [ ] Treinar Golden com/sem residual de valor, com demais escolhas fixas.
- [ ] Treinar com/sem canal associativo, preservando um contraste direto; acrescentar controle de parâmetros equivalentes se a diferença de capacidade for relevante.
- [ ] Medir o canal associativo nas duas tarefas. Binding resolvido por esse canal não demonstra sozinho que a recorrência profunda aprendeu recuperação distante.
- [ ] Comparar quatro e seis níveis sob dados iguais e, separadamente, sob custo igual.
- [ ] Se investigar compartilhamento, distinguir pesos compartilhados de estados recorrentes: na arquitetura atual, níveis mantêm estados próprios.
- [ ] Avaliar compartilhado versus independente/grupos apenas na etapa correspondente, com contagem e orçamento explícitos.
- [ ] Registrar normas, gates e influência das intervenções como diagnóstico, sem usar essas curvas isoladamente como prova causal.

**Aceitação:** identificar quais componentes são necessários para cada capacidade. Se uma versão mais simples atingir qualidade equivalente com menor custo, preservá-la como alternativa.

### V11 — Medir uso efetivo de contexto longo

- [ ] Publicar NLL por faixas de posição: 1–256, 257–512, 513–1.024, 1.025–2.048 e acima de 2.048, com contagem de documentos/alvos em cada faixa.
- [ ] Em corpus apropriado, estender faixas até 4K/8K e depois 16K/32K, condicionando ao suporte e orçamento; bytes e tokens devem estar explícitos.
- [ ] Avaliar os mesmos alvos com contexto completo e truncado/reiniciado em 256/512/1.024. Pontuar uma região-alvo comum para evitar mudar a composição da métrica.
- [ ] Fazer intervenções controladas no prefixo distante: informação correta, informação alterada, ordem embaralhada e prefixo removido.
- [ ] Usar tarefas nas quais a resposta realmente depende da informação distante, além da NLL média de texto.
- [ ] Comparar extrapolação sem novo treino com extensão de contexto por currículo em experimentos separados.
- [ ] Para Transformer, separar atenção global, atenção local e eventuais adaptações posicionais, informando se foram treinadas ou aplicadas apenas na inferência.

**Aceitação:** evidência de dependência útil do prefixo distante, além de estabilidade da perda. Não degradar fora da janela é diferente de aproveitar informação distante.

### V12 — Medir capacidade e interferência da memória

Preservar Byte-Binding v2 como regressão e criar uma nova versão para alterações de semântica. O gerador v2 aceita no máximo 64 chaves/escritas distintas; simplesmente aumentar `writes` acima disso não define um teste válido.

- [ ] Separar distância de recuperação, número de associações, número de consultas e quantidade/tipo de distratores.
- [ ] Variar escritas: 4, 8, 16, 32 e 64 no v2; 128/256 e além somente em um gerador com universo de chaves/valores ampliado e especificação própria.
- [ ] Usar chaves e valores compostos por múltiplos bytes/tokens, com combinações nunca vistas no treino.
- [ ] Acrescentar distratores que compartilhem o alfabeto das chaves/valores e se pareçam com registros relevantes.
- [ ] Testar mesma chave com novo valor, definindo explicitamente qual versão deve ser recuperada, por exemplo a última escrita.
- [ ] Testar valores repetidos entre chaves, ordem variável e interleaving de escrita/consulta.
- [ ] Variar alinhamento dos registros e fronteiras dos chunks; incluir prefixos de comprimento irregular.
- [ ] Realizar intervenções tanto na chave consultada quanto no valor escrito, exigindo a alteração correta da resposta.
- [ ] Remover a escrita relevante e verificar que o resultado não continua artificialmente perfeito.
- [ ] Testar concatenação de episódios, reinicialização e eventual esquecimento entre episódios com semântica explícita.
- [ ] Publicar curvas de saturação, falhas por distância e exemplos completos de erro.

Usar mapas novos, sementes de avaliação reservadas e quantidade pré-especificada de sequências. No protocolo atual há 64 sequências e 16 consultas por sequência, totalizando 1.024 consultas por condição; essas consultas não são 1.024 amostras independentes. Intervalos devem respeitar o agrupamento por sequência e a variação entre treinos.

**Aceitação:** demonstrar alcance e limites. “100% na amostra avaliada” não significa garantia de memória exata ilimitada. Estado O(1) em relação ao comprimento não implica capacidade informacional infinita.

### V13 — Demonstrar capacidades no mesmo checkpoint

- [ ] Partir do checkpoint treinado em linguagem e medir recuperação antes de qualquer adaptação, sem presumir que ele compreende o formato sintético.
- [ ] Projetar uma avaliação de recuperação compatível com a interface aprendida pelo modelo; distinguir falha de compreensão do formato de falha de armazenamento.
- [ ] Se necessário, treinar uma mistura explícita de linguagem e recuperação, com proporções, orçamento e loss congelados.
- [ ] Comparar todos os modelos sob o mesmo protocolo de mistura ou adaptação.
- [ ] Medir linguagem e recuperação no mesmo arquivo de pesos, identificado por hash, sem trocar checkpoints entre tarefas.
- [ ] Quantificar a degradação de linguagem e eventual esquecimento após a adaptação.
- [ ] Incluir recuperação em texto natural com fatos novos e respostas verificáveis; variar nomes, valores e posições para reduzir atalhos.

**Aceitação:** cumprir conjuntamente metas de linguagem e recuperação previamente definidas. Dois especialistas treinados separadamente não satisfazem este item.

### V14 — Avaliar geração além de dois exemplos curtos

- [ ] Congelar um conjunto de prompts variados e as sementes de amostragem.
- [ ] Comparar greedy e uma política de amostragem comum, com temperatura/top-k/top-p documentados.
- [ ] Gerar textos suficientemente longos para medir repetição, coerência e manutenção de fatos; contabilizar bytes e tokens.
- [ ] Publicar todas as gerações do conjunto, sem escolher apenas exemplos favoráveis.
- [ ] Medir repetição, erros de UTF-8 quando aplicável, encerramento e respostas verificáveis às tarefas propostas.
- [ ] Avaliação humana deve ser cega quanto ao modelo e com ordem aleatória. Se houver juiz automático, registrar identidade/versão, prompt, critérios e limitações.
- [ ] Verificar se amostras reproduzem extensamente documentos de treino, registrando o método de detecção.

**Aceitação:** geração sustenta uma conclusão delimitada sobre qualidade de texto. NLL menor e dois exemplos greedy de 96 bytes não bastam para afirmar coerência superior em textos longos.

## 7. P1/P2 — Geração, memória e estabilidade operacional

### V15 — Refazer o benchmark de inferência com referências comparáveis

- [ ] Comparar eager com eager, compilado com compilado e, quando tecnicamente viável, CUDAGraph com CUDAGraph.
- [ ] Se um caminho não suportar determinada otimização, registrar motivo, fallback e efeito; não ocultar essa diferença.
- [ ] Avaliar Transformer com KV global e KV local; medir qualidade de cada política junto ao seu custo.
- [ ] Usar janelas locais 256 e 512 como condições distintas na escala treinada em 512; não presumir equivalência entre elas.
- [ ] Evitar que o adaptador local, que modifica o kernel do modelo, contamine avaliações posteriores. Usar instâncias isoladas ou restauração testada.
- [ ] Verificar paridade de cada decoder contra sua própria referência causal/global/local correta; não confundir paridade local com equivalência ao modelo global original.
- [ ] Medir prefixos curtos e longos, por exemplo 32, 256, 512, 2.048 e 7.936 bytes, e continuações de 32, 256 e 1.024 bytes quando suportadas.
- [ ] Respeitar o limite de posição para prefixo + continuação; declarar extensões além dele como novas condições.
- [ ] Separar custo frio de compilação/captura, prefill, primeiro byte/token, passos incrementais e tempo total.
- [ ] Usar aquecimento fixado e repetições sincronizadas; como ponto de partida, pelo menos 30 medições aquecidas por condição. Publicar amostras, mediana e p95.
- [ ] Evitar inferência concorrente na mesma GPU durante o perfil; registrar GPU, clocks/temperatura quando acessíveis e ordem balanceada dos braços.
- [ ] Usar tanto continuação forçada comum, para comparar o cálculo, quanto geração livre, para medir o fluxo de uso.
- [ ] Medir batch 1 e, somente após suporte real, batches maiores; o adaptador compilado atual restringe batch a 1.

**Aceitação:** declarar precisamente em quais combinações de hardware, precisão, batch, contexto e política de atenção existe ganho. Um número de uma condição não vira “8× mais rápido” sem qualificação.

### V16 — Separar estado compacto de memória total e verificar estabilidade

- [ ] Medir separadamente pesos, estado por sequência, buffers de trabalho, buffers da captura, pico alocado e pico reservado.
- [ ] Comparar memória em processo isolado ou com metodologia que remova o efeito de objetos/allocations de fases anteriores.
- [ ] Variar comprimento do prefixo mantendo arquitetura/batch fixos; verificar que o estado persistente não cresce com T.
- [ ] Variar batch e largura/profundidade para mostrar de que dimensões esse estado depende.
- [ ] Executar muitas chamadas incrementais e reinícios para detectar crescimento persistente, buffers retidos e recompilações inesperadas.
- [ ] Monitorar normas do estado, logits, gates e erros numéricos ao longo de contextos muito maiores que os de treino.
- [ ] Verificar posições elevadas da fase e explicitar o limite suportado. O contador atual é FP32; acima de 2^24, incrementos unitários deixam de ser representados de forma geral. Isso exige limite ou estratégia validada para fluxos tão longos, não uma alegação de contexto ilimitado.
- [ ] Distinguir estabilidade do caminho de referência de estabilidade da captura/compilação.

**Aceitação:** estado persistente constante no regime declarado, nenhum crescimento inexplicado e nenhuma divergência não tratada. A complexidade O(1) do estado não é uma promessa de VRAM total constante no prefill ou no treino.

## 8. P3 — Validar cada transição do roadmap

### V17 — BF16 e otimização de treino

- [ ] Partir de uma referência FP32 congelada no mesmo hardware para isolar precisão de troca de GPU.
- [ ] Inspecionar dtypes reais de projeções, estado DPLR, acumulações, normalização e loss; não inferir suporte apenas de uma flag `precision`.
- [ ] Manter acumuladores/estado críticos em FP32 conforme o projeto; documentar qualquer exceção experimental.
- [ ] Comparar forward/backward, finitude, curvas de treino, linguagem e binding com tolerâncias específicas para BF16.
- [ ] Executar o teste na GPU real declarada, registrando hardware e backend; teste CPU ou emulação não verifica empiricamente L4/A100.
- [ ] Medir ganho real de tempo e memória, incluindo casts e recompilações. Não prometer redução proporcional à quantidade de bits.
- [ ] Revalidar checkpoint e retomada no regime novo; igualdade bit a bit entre FP32 e BF16 não é o critério apropriado.

**Aceitação:** benefício medido sem ultrapassar a tolerância de qualidade definida antes da rodada e sem falhas de correção. Caso contrário, manter FP32 para a comparação confirmatória.

### V18 — BPE e novo orçamento de parâmetros

- [ ] Separar documentos e deduplicar antes de treinar o tokenizador; usar somente treino para BPE.
- [ ] Congelar tokenizer, vocabulário, normalização, tokens especiais, hashes e política de bytes não vistos.
- [ ] Usar o mesmo tokenizador para os braços comparados no regime BPE.
- [ ] Recontar parâmetros totais e de backbone. `8192 × 256 = 2.097.152` pesos apenas no embedding compartilhado; isso já excede o Golden big atual inteiro.
- [ ] Não comparar diretamente NLL por token byte-level e BPE. Calcular também soma de NLL dividida pelos bytes originais efetivamente cobertos, convertida para bits por byte; documentar BOS/EOS e normalização.
- [ ] Distinguir a métrica de probabilidade da tokenização canônica de uma alegação sobre todas as tokenizações possíveis do mesmo texto.
- [ ] Reportar tokens/s, bytes/s, tempo total e contexto em ambas as unidades.
- [ ] Revalidar o canal associativo com chaves e valores multi-token; a correspondência lag-1 de bytes não se transfere automaticamente.
- [ ] Preservar a bancada byte-level original como regressão; alterar apenas o tokenizador não preserva a mesma tarefa sintética.

**Aceitação:** comparação limpa dentro do regime BPE e transição explicada por métricas comuns, sem atribuir todo ganho à arquitetura.

### V19 — Aumento de escala e compartilhamento parcial

- [ ] Aumentar inicialmente uma dimensão de cada vez: largura, profundidade, número de células independentes ou dados.
- [ ] Usar escalas intermediárias compatíveis com orçamento, por exemplo alguns milhões antes de dezenas de milhões; publicar a configuração exata de cada ponto.
- [ ] Manter controles relevantes nas escalas confirmatórias; escala maior não substitui replicação.
- [ ] Medir parâmetros únicos, aplicações da célula, FLOPs estimados e memória de estado separadamente.
- [ ] Para grupos, testar o mapeamento nível → célula, compartilhamento de gradientes e isolamento dos estados de cada nível.
- [ ] Garantir que testes de `fractal_recursive` não sejam tratados como cobertura automática de `FractalDeltaMemory`: são implementações distintas.
- [ ] Revalidar retomada, serialização, streaming e contagem a cada novo padrão de compartilhamento.
- [ ] Avaliar pelo menos um ponto com mais dados, para não confundir saturação do corpus pequeno com limite da arquitetura.

**Aceitação:** tendência medida de qualidade/custo em vários pontos, sem extrapolar uma curva de escala a partir de duas configurações que também mudaram contexto e outros fatores.

### V20 — Currículo, MTP e profundidade adaptativa

Esses itens são condicionais e não são necessários para confirmar o Golden atual.

- [ ] Só introduzir currículo após estabelecer a referência com contexto fixo; igualar orçamento e preservar estado do currículo no checkpoint.
- [ ] Para MTP, manter causalidade, objetivos separados, contagem explícita de alvos principais/auxiliares e comparação com LM causal puro.
- [ ] Validar o caminho de `FractalDeltaMemory` na infraestrutura existente; uma interface genérica não demonstra compatibilidade funcional.
- [ ] Antes de ACT/PonderNet, testar se profundidade variável produz ganho de qualidade por custo em comparação com profundidade fixa.
- [ ] Não pressupor que executar níveis extras no modelo atual seja válido apenas porque os pesos são compartilhados: adaptadores, estados e distribuição de treino também dependem da profundidade.
- [ ] Quantização, distilação e outras extensões devem ter protocolos próprios após identificar um gargalo real.

**Aceitação:** benefício isolado e reproduzível. Não combinar BF16, BPE, nova profundidade, MTP e currículo numa única rodada e atribuir o resultado ao Golden original.

## 9. Roteiro de execução para controlar custo e escopo

Os nomes abaixo identificam etapas deste plano, não campanhas já existentes nem opções implementadas no CLI.

| Etapa | Trabalho | Entrega e decisão |
|---|---|---|
| A — Auditoria | V01–V04; localizar pesos; corrigir lacunas de instrumentação | Manifesto, protocolo congelado e testes de correção |
| B — Confirmação | V05–V07; controles nas condições da 006 | Resultado entre sementes e curvas qualidade/custo |
| C — Inferência | V15–V16 sobre checkpoints disponíveis | Ganhos por condição, paridade, estado e VRAM total |
| D — Mecanismos | V09–V10, primeiro com matriz pequena | Ablações informativas; repetir contrastes selecionados em sementes novas |
| E — Contexto e memória | V11–V13; bateria sintética versionada e corpus longo | Limites de capacidade e uso de contexto no mesmo checkpoint |
| F — Qualidade final | V08 e V14, depois de congelar a seleção | Teste reservado e gerações completas |
| G — Escala | V17–V20, uma transição por vez | Novo regime qualificado com controles preservados |

Antes de cada etapa, estimar tempo de preparação, compilação, treino, avaliação e exportação. Registrar orçamento por sessão e campanha. Executar preflight curto antes da matriz longa. Se o prazo não permitir terminar a matriz, exportar resultados e marcar os braços restantes como pendentes; nunca classificar uma campanha parcial como confirmação completa.

Reutilizar checkpoints válidos para avaliações sem atualização de pesos. Não repetir treinamento apenas para recalcular uma métrica que possa ser obtida dos artefatos preservados.

## 10. Critérios propostos de decisão

Os limites numéricos abaixo são **propostas operacionais para congelar antes da campanha**, não resultados demonstrados nem padrões universais. Se houver outra necessidade de produto, justificar e fixar limites diferentes antes de olhar os resultados confirmatórios.

### 10.1 Ganho de linguagem sobre `pure`

Definir por semente `Delta = NLL_golden - NLL_pure`, em nats por byte, na condição primária @512.

- Relatar todos os Deltas e intervalo de 95% para a média pareada, com método e pressupostos documentados.
- Uma proposta de efeito prático mínimo é redução de **0,003 nats/byte**. Para evidência forte desse efeito, o limite superior do intervalo de Delta deve ficar abaixo de `-0,003`.
- Intervalo inteiramente abaixo de zero, mas sem sustentar esse tamanho mínimo: vantagem estatística observada, utilidade prática ainda limitada/incerta.
- Intervalo cruzando zero: inconclusivo quanto à superioridade. Ausência de significância não prova equivalência.

Com poucas sementes, intervalos dependem bastante de pressupostos. Bootstrap sobre bytes individuais não resolve essa limitação. Mostrar resultados por semente; usar reamostragem por documento/sequência para incerteza da avaliação e tratá-la separadamente da variabilidade de treinamento.

### 10.2 Qualidade próxima do Transformer

Uma proposta de margem de não inferioridade é **0,01 nats/byte** na janela de treino, aproximadamente 1% de diferença relativa em perplexidade por byte. Declarar não inferioridade apenas se o limite superior do intervalo para `NLL_golden - NLL_transformer` ficar abaixo da margem, sob protocolo e controle de comparações pré-especificados.

Mesmo que isso passe com menos parâmetros, uma alegação de eficiência computacional ainda depende de V07/V15. Não inferioridade em qualidade e compactação em parâmetros não provam menor custo de treino.

### 10.3 Memória e contexto

- Confirmar primeiro a regressão v2, em sementes novas, com intervalos e contagens por condição.
- Para o regime v2/32 escritas, uma meta de trabalho pode ser acurácia pareada média de pelo menos 99%, com limite inferior de intervalo previamente especificado; fixar também critérios por comprimento para não esconder um comprimento ruim na média.
- Para variantes difíceis, definir metas antes do treino, conforme sua dificuldade. Não exigir perfeição universal nem mudar metas após ver os erros.
- Capacidade combinada exige o mesmo hash de checkpoint cumprindo a meta de linguagem e a de recuperação.
- Alegação de contexto útil exige ganho na região-alvo comum com a informação distante correta, acompanhado de degradação coerente quando essa informação é removida/alterada.

### 10.4 Velocidade, memória e estabilidade

- Ganho de velocidade: razão de tempos com repetições e intervalo, sob qualidade/política de atenção comparáveis. Relatar incremental e ponta a ponta separadamente.
- Estado compacto: tamanho medido constante em T, com arquitetura e batch fixos; informar também memória total.
- Estabilidade: nenhuma falha de correção ou NaN/Inf não explicada nas condições declaradas; publicar falhas em vez de excluir sementes silenciosamente.
- Generalização: concluir somente para corpus, escala, hardware e precisão efetivamente avaliados.

### 10.5 Decisão final possível

| Resultado | Decisão apropriada |
|---|---|
| Ganho reaparece e atende à prioridade de custo/qualidade | Manter Golden como principal e escalar em etapas |
| Golden empata com Pure dentro de margens adequadamente testadas | Considerar Pure pela simplicidade; preservar a conclusão como resultado válido |
| Delta atende à qualidade exigida e é mais barato | Mantê-lo como alternativa de uso, mesmo que Golden tenha a melhor NLL |
| Transformer vence sob orçamento igualado | Restringir a proposta do Golden aos regimes em que ainda apresenta vantagem |
| Falha de integridade, causalidade ou protocolo | Suspender conclusões afetadas e corrigir antes da confirmação |
| Dados insuficientes ou intervalos amplos | Marcar inconclusivo e indicar exatamente qual evidência falta |

## 11. Instrumentação e testes que o Antigravity deve verificar

O executor atual é suficiente para triagem, mas a nova confirmação exige conferir ou acrescentar:

- [ ] Seleção explícita de sementes e identificação por braço/tarefa/semente. O CLI inspecionado de `ia2_benchmark.py` não expõe `--seed`/`--seeds`; não inventar comandos que pressuponham essas opções.
- [ ] Calibração específica por tarefa e cache invalidado por proveniência/configuração.
- [ ] Avaliação por documento, faixa de posição e sequência, preservada fora do resumo compacto.
- [ ] Benchmark repetido com amostras individuais, isolamento de modelos e política de atenção explícita.
- [ ] Matriz planejada versus executada, orçamento, `failed`, `skipped`, OOM e execução incompleta.
- [ ] Separação clara entre validação de desenvolvimento e comando controlado para teste reservado. A avaliação atual de histórias rejeita o split `test`; preservar essa proteção no fluxo comum.
- [ ] Novos geradores e protocolos com identificadores/versionamento próprios.
- [ ] Configurações resolvidas, logs, hashes e scripts de análise incluídos no pacote exportado.

Comandos existentes para verificações relevantes, usando o mesmo Python local que recebeu as dependências:

```powershell
python -m pytest -q tests/test_fractal_delta.py tests/test_state_recurrent.py tests/test_decode_optimization.py
python -m pytest -q tests/test_stories_data.py tests/test_binding_models.py tests/test_training.py
python -m pytest -q
python -m pytest -q -m cuda
```

Escolher os testes relevantes em cada etapa. Executar os comandos CUDA somente em hardware CUDA real para evidência de GPU. Registrar ambiente, saída e código de saída; não tratar deselected/skipped como passed. Não criar venv por padrão. Não instalar dependências ou iniciar a matriz de treinos apenas para preparar este documento.

Os testes acima cobrem contratos existentes, mas não substituem as novas avaliações científicas. Testes de sanidade não demonstram superioridade entre arquiteturas.

## 12. Entregáveis esperados

Para cada campanha de validação, exportar, sem sobrescrever rodadas anteriores:

1. Protocolo congelado, revisão de código, riscos, hipóteses e critérios de aceitação.
2. Matriz de execuções planejadas e efetivas, com status e causa das falhas/omissões.
3. Configurações resolvidas, ambientes, GPU física, seeds e hashes de dados/tokenizador/código.
4. Pesos e estados de treino confiáveis, ou localização verificável com hashes e instruções de recuperação.
5. Curvas de treino e avaliações por semente/documento/sequência, incluindo métricas de custo.
6. Amostras individuais dos benchmarks, tempos frios/aquecidos, memória e decisões reais de backend.
7. Gerações completas, exemplos contrafactuais e casos de erro relevantes.
8. Script determinístico que gere tabelas/gráficos a partir dos artefatos brutos, sem números copiados manualmente.
9. Relatório com resultado por verificação V01–V20, conclusões permitidas e limitações.
10. Atualização de `VALIDATION.md` com resultados reais, comandos, ambiente e limitações. Atualizar o roadmap somente quando a evidência justificar.

Esquema mínimo sugerido para um registro de avaliação, a adaptar sem perder a distinção entre tarefas:

```json
{
  "protocol_id": "identificador-imutavel",
  "run_id": "identificador-unico",
  "arm": "fractal_golden_big",
  "task": "stories",
  "training_seed": 0,
  "evaluation_seed": null,
  "checkpoint_sha256": "hash-real",
  "dataset_sha256": "hash-real",
  "code_revision": "commit-real",
  "split": "val",
  "context_length": 512,
  "context_unit": "bytes",
  "precision": "fp32",
  "attention_policy": "recurrent",
  "metric_name": "nll_per_byte",
  "metric_value": null,
  "scored_targets": null,
  "status": "pending"
}
```

Campos numéricos desconhecidos ficam `null`; não usar zero para simular medição ausente. Em CPU, VRAM e tempo de GPU também ficam `null`. Seeds e hashes do exemplo são placeholders, não valores para copiar numa execução real.

## 13. Checklist de fechamento

- [ ] O contraste primário e os limites foram fixados antes dos novos resultados.
- [ ] Correção, proveniência, dados e checkpoints estão auditados.
- [ ] Há replicação entre sementes novas, com incerteza e falhas publicadas.
- [ ] Cada baseline está qualificado para a conclusão que depende dele.
- [ ] Qualidade, capacidade e custo foram comparados sob condições explícitas.
- [ ] NLL longa inclui distribuição de comprimentos, posições e uso efetivo de contexto.
- [ ] Conclusões sobre φ e outros componentes correspondem às ablações executadas.
- [ ] Qualquer alegação de capacidades combinadas usa o mesmo checkpoint.
- [ ] Velocidade informa compilação, CUDAGraph, prefill, batch e atenção local/global.
- [ ] Estado compacto está separado de VRAM total e capacidade de memória.
- [ ] Mudanças de BF16/BPE/escala têm validação própria ou permanecem pendentes.
- [ ] O relatório final distingue confirmado, não confirmado, inconclusivo e não executado.

**Formulação defensável enquanto essa confirmação estiver pendente:** “O `fractal_golden` é o candidato principal da triagem IA2, com resultados favoráveis de linguagem em duas escalas, recuperação associativa em treinamento específico e estado incremental compacto. A robustez entre sementes, os mecanismos do ganho, a combinação das capacidades e as vantagens sob custo comparável ainda precisam ser confirmados.”

Referências externas de contexto, sem substituir os experimentos locais: [DeltaNet — Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/abs/2406.06484) e [TinyStories — How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759).
