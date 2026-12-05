# Dinâmica do aprendizado PPO V4 — Parte 3

## Decisão

**Prioridade para o próximo contraste controlado** — aumentar moderadamente o peso das decisões a partir de 300 s na loss do ator. As regressões continuam quando as mesmas partidas recebem a recompensa de treino. A assimetria mais bem medida está na exposição. Só **4,85%** das decisões de treino começaram a partir de 300 s, e só **3,07%** a partir de 315 s. O efeito causal dessa assimetria segue em aberto. A análise temporal decisão a decisão cobre a abertura de um único rollout de treino, comum a A1 e B1.

A referência continua sendo V4 com clipping global. **B2 final** continua candidato experimental no checkpoint `step-15892992`. B2 lidera o painel principal determinístico pelos dois retornos, com sobrevivência de 259,30 s e P10 de 150,40 s. No estocástico do mesmo painel, o retorno pela recompensa de treino ficou 5,70 pontos abaixo da origem.

## Cobertura e integridade

Foram lidas **2.097.152 transições agregadas em 1.024 rollouts**, 480 avaliações novas e 400 avaliações reaproveitadas. As provas dos quatro prefixos de 41 rollouts são válidas. O cálculo usou as 880 partidas distintas, com 20 seeds por modo, painel e checkpoint disponível. A origem aparece uma vez por seed e modo em cada painel. A Parte 3 exclui as seeds finais 3001–3010. A verificação de SHA-256 abrangeu as fontes lidas, o vínculo das oito seleções novas com manifestos e modelos e o compromisso do log de atualizações publicado em cada braço. [Plano arquivado](../../runs/ppo-experiments/v4-progressive-clipping-256/plan.json) · [Consolidação anterior](../../runs/ppo-experiments/v4-progressive-clipping-256/evaluation/REPORT.md) · [Resultados e hashes](learning-dynamics-v4/results.json)

| Fonte | Granularidade verificada | Cobertura |
| --- | --- | --- |
| `updates.jsonl` | Por minibatch, contagens marginais de onda, DR, dano, XP e abate, normas do ator e crítico. Por rollout, KL, entropia, losses, variância explicada, mudanças nos pesos | 32 minibatches por rollout, 32.768 no total |
| Manifestos e janelas de coleta | Contagens de transições, segundos expostos e histogramas de HP e XP acumulado por onda e domínio. Inícios, conclusões e somas por domínio. Estoque ativo nos checkpoints | Quatro braços, marcos 0/41/128/256 |
| Avaliações | Tempo, XP bruto, abates, dano total, motivo de término e componentes de recompensa | 880 partidas. HP e dano por onda em 680. Bloqueios em 680 |
| Duas fitas `rollout.npz` do piloto anterior | Decisões ordenadas por worker, valores, termos da recompensa, GAE e índices de minibatches no log auxiliar | 2.048 decisões por fita. A fita `15368704` é a única com equivalência comprovada a uma coleta da Parte 3 |
| Histórico `g5-obstacles-v4-7m` | 1.811 episódios de treino concluídos, 429 amostras de atualização, 38 avaliações de desenvolvimento e 75 checkpoints avaliados no painel independente | Referência separada, fora das 880 partidas |

Nas avaliações antigas, o painel principal tem HP e dano por onda e o complementar tem bloqueios. Os episódios novos têm ambos. As estatísticas reportam cobertura zero para campos ausentes. O JSON dos contrastes separa HP incondicional, com HP zero após a morte, de HP dos sobreviventes. O delta pareado condicionado exige sobrevivência sob ambos os checkpoints. A taxa de dano por onda usa dano dividido pela exposição observada. Ela pode ser instável quando a onda termina logo após a chegada. Os IC95% reamostram 10.000 vezes as seeds pareadas. As comparações exploratórias usam ICs pontuais. Os dois streams são as repetições de treino. [Métricas por onda e contrastes](learning-dynamics-v4/results.json)

## Recompensa e regressões

| Componente | Treino | Avaliação |
| --- | ---: | ---: |
| Sobrevivência por segundo simulado | +0,10 | +0,10 |
| XP bruto por unidade | +0,20 | +0,10 |
| Morte | 0 | −2 |
| Potencial de HP | `0,9998 φ(s′) − φ(s)` | `0,9998 φ(s′) − φ(s)` |

**Confirmado.** O código soma os quatro termos. O potencial terminal é zero na morte e usa o HP final no truncamento. A soma episódica **sem desconto** do potencial foi preservada no recálculo. O XP por nível está desativado. Abates, movimento, bloqueios e densidade entram como métricas, sem bônus ou penalidade próprios. Um XP equivale a 2 s de sobrevivência no treino e 1 s na avaliação, antes de desconto e potencial. Das 880 partidas, 878 terminaram por morte e duas por truncamento em 487 s. Para cada partida, a diferença exata entre as duas regras é `R_treino − R_avaliação = 0,10 × XP + 2 × I(morte)`. [Termos de recompensa](../../src/vs_sim/research/episode.py) · [880 recálculos](learning-dynamics-v4/episode-returns.json)

| Painel e modo | Pearson por episódio | Spearman das médias | Pares de médias invertidos |
| --- | ---: | ---: | ---: |
| Principal determinístico | 0,9985 | 0,9945 | 1/78 |
| Principal estocástico | 0,9982 | 0,9890 | 2/78 |
| Complementar determinístico | 0,9983 | 1,0000 | 0/36 |
| Complementar estocástico | 0,9978 | 0,9833 | 1/36 |

**Contrariada pelas evidências.** A hipótese de que a divergência de pesos da avaliação explica as principais regressões falha neste painel. Mudaram 4 de 228 ordens entre médias e nenhum líder de painel e modo. A1 continua deteriorando no painel principal, A2 continua caindo e recuperando, B1 mantém a queda estocástica tardia e B2 mantém a recuperação determinística. **Nenhum braço passa no critério original de refinamento** quando se troca apenas o retorno pela versão de treino. O contraste histórico `15368704 → 15452672` também cai com os dois pesos. No determinístico, cai de 50,77 para 35,61 na avaliação e de 80,82 para 57,39 no recálculo. Os líderes históricos das 75 avaliações por modo também permaneceram os mesmos. Reponderar as trajetórias testa a leitura do desempenho, com as políticas e as ações fixadas. O efeito de mudar os incentivos durante a aprendizagem é uma questão separada. [Curvas das duas recompensas](learning-dynamics-v4/reward-alignment.png)

O **retorno efetivamente obtido no treino** foi pouco informativo sobre as médias independentes. Em 12 comparações de médias de episódios encerrados por braço e intervalo contra o checkpoint ao fim desse intervalo, Pearson foi 0,001 no determinístico e −0,187 no estocástico. Usar a recompensa de treino nas partidas independentes mudou esses valores para 0,048 e −0,161. As médias do treino misturam políticas em evolução, domínios físicos e duração dos episódios. No histórico, a média de desenvolvimento com a recompensa de treino correlacionou 0,54 e 0,27 com o retorno independente determinístico e estocástico em 38 checkpoints comuns.

**Confirmado.** Existem trocas locais entre XP e sobrevivência. Nos 800 contrastes adjacentes por seed, houve 22 casos em que mais XP compensou menor sobrevivência na avaliação e 30 no recálculo de treino, com 18 trocas de sinal entre as regras. A1 final na seed 2106, principal determinística, perdeu 67,17 s e ganhou 41 XP frente à origem. O retorno caiu 2,43 na avaliação e subiu 1,67 no recálculo. Houve 49 casos com mais tempo e menos XP total e 72 com mais tempo e queda tanto de XP/min quanto de abates/min. Esses contrastes reutilizam seeds e checkpoints. São contagens descritivas. XP total tem correlação forte com tempo (Pearson 0,91–0,94) e abates (0,94–0,97). XP/min e abates/min continuam associados (0,68–0,83). A associação de XP/min com dano/min foi negativa (−0,52 a −0,47). Em duas células o dano total foi constante, e a taxa usa o tempo também usado no denominador de XP/min. A associação deixa em aberto o custo causal de uma decisão de combate.

## Distribuição da coleta e Domain Randomization

**Confirmado.** A exposição total foi de 139.709,60 s simulados. As ondas de 0–60 e 60–120 s receberam 23,67% e 22,44% das decisões, ou **46,11%** juntas. Em uma partida inteira, esses 120 s seriam 24,64% do horizonte. 46,11% é uma medida de cobertura, influenciada por mortes e resets. A partir de 315 s, houve amostras em **316 de 1.024 rollouts**. O trecho de 480–487 s recebeu 0,030% das decisões. As janelas atribuem a decisão pela onda inicial e repartem segundos de exposição nas fronteiras. As quatro épocas concordaram nas contagens. A tabela usa uma passagem do buffer para contar cada decisão uma vez. [Mapa de exposição por onda](learning-dynamics-v4/training-exposure.png)

| Braço | 0–120 s, % nas três etapas | ≥315 s, % nas três etapas | DR, % nas três etapas |
| --- | ---: | ---: | ---: |
| A1 | 50,58 → 46,20 → 46,15 | 3,15 → 2,52 → 3,36 | 55,98 → 51,56 → 44,45 |
| A2 | 59,83 → 41,30 → 44,32 | 1,76 → 2,79 → 4,11 | 58,31 → 48,83 → 47,69 |
| B1 | 54,24 → 40,83 → 46,28 | 2,29 → 5,42 → 3,20 | 62,77 → 53,44 → 48,72 |
| B2 | 50,11 → 44,64 → 45,76 | 1,44 → 3,72 → 1,29 | 61,23 → 53,23 → 40,98 |

As etapas são 1–41, 42–128 e 129–256. Houve **556 episódios com pelo menos uma decisão**, 524 conclusões (518 mortes e 6 truncamentos) e 32 episódios ainda ativos, oito por braço no último checkpoint. A duração e o XP de cada conclusão incluem trechos de etapas anteriores quando a partida cruza uma fronteira. Contagens de episódios vistos numa onda são incidências por janela. Uma partida na mesma onda em duas janelas pode aparecer duas vezes. O JSON preserva essas contagens no campo `episodes_reaching_wave`.

As decisões que terminaram com HP abaixo de 40 variaram entre 14,4% e 24,5% por célula da tabela. As com perda efetiva de HP variaram de 0,70% a 1,00%, com coleta de XP de 4,05% a 4,48% e com abate de 5,17% a 5,62%. Os histogramas de XP medem o acumulado no episódio ao fim da decisão. As contagens de dano, XP e abate são marginais de minibatch. Para associá-las a uma onda específica ou a DR, seria preciso ter a classificação conjunta por decisão. Os 1.024 rollouts também carecem de registro de bloqueio, densidade, estado do Whip e valores individuais por decisão. Na fita exata do primeiro rollout de A1/B1, a mediana foi 21 inimigos no raio de detalhe. O Whip estava no nível 1 em 1.983 de 2.048 estados e no 2 nos demais. A observação registrou clearance inferior a 0,25 u em alguma direção para `PlayerWall` em 24 decisões e para `Walls` em zero. Clearance é uma condição observada, enquanto bloqueio exige medir a ação executada.

### Nominal e randomizado

| Domínio | Iniciados / concluídos | Transições | Exposição (s) | Sobrev. / XP nas conclusões | XP/min agregado | % decisões ≥315 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 284 / 261 | 1.051.470 (50,14%) | 70.047,65 | 258,53 s / 250,62 | 58,16 | 1,75% |
| Randomizado | 272 / 263 | 1.045.682 (49,86%) | 69.661,95 | 261,89 s / 250,26 | 57,34 | 4,40% |

**Confirmado.** O sorteio nominal de 50% por reset ficou próximo de 50% no conjunto, com deslocamentos relevantes no tempo. A proporção de episódios variados iniciados foi 48,92%, distinta dos 49,86% de transições. Em B2 final, a cota variada caiu para 40,98% das decisões. Em B1, a exposição nominal ≥315 s caiu de 1,94% para 0,34% da coleta nominal entre as duas últimas etapas, frente a 8,45% → 6,21% na coleta variada. As duas condições de DR nunca garantem igualdade de exposição tardia.

**Inconclusiva.** A interpretação de que DR causou as regressões. Os domínios da Parte 3 têm sobrevivência e XP/min próximos nas conclusões e cobertura tardia maior no randomizado. O histórico de 1.811 episódios também mostra sobrevivência parecida (256,71 e 257,19 s) e 33,21 e 33,90 HP/min, respectivamente. A fita inicial de A1/B1 permite medir vantagem bruta média de −0,037 nominal e +0,035 variada e RMSE contra o alvo GAE de 0,139 e 0,146, com quatro workers de cada lado. Parâmetros físicos e seeds diferem por episódio. Os logs agregados têm gradientes por minibatch misto e cobrem pouco do pareamento necessário para separar gradientes ou erros de valor por domínio. O efeito de DR pode interagir com a distribuição tardia. A comparação presente sustenta mantê-lo no próximo teste.

## Atribuição temporal e crítico

A decisão simula até quatro ticks de 1/60 s e pode terminar antes em transições com melhoria, morte ou truncamento. Com lotes completos, 15 decisões equivalem a 1 s e 256 a 17,07 s por worker. O buffer agrega oito trajetórias, totalizando 2.048 decisões. A normalização ocorre em cada minibatch de 256 amostras, com desvio-padrão amostral e ε. Os índices mudam a cada uma das quatro épocas. [Atualização validada contra SB3](UPDATE_EQUIVALENCE.md) · [Curva dos pesos por atraso](learning-dynamics-v4/temporal-credit.png)

| Fator | Meia-vida teórica | Tempo até peso e⁻¹ | Peso a 10 s | Peso a 17 s |
| --- | ---: | ---: | ---: | ---: |
| `γ = 0,9998` | 231,03 s | 333,30 s | 0,97044 | 0,95027 |
| `γλ = 0,94981` | 0,897 s | 1,295 s | 0,000442 | 0,00000198 |

`δ_t = r_t + γV(s_t+1) − V(s_t)` em transições contínuas. A GAE soma os resíduos futuros ponderados por `(γλ)^k` até a fronteira ou o terminal. Na morte, o valor futuro zera. No truncamento, o SB3 incorpora `γ V(s_final)` à recompensa do buffer e interrompe a recorrência no reset. Na fronteira ordinária do rollout, a última transição usa o valor do próximo estado. Cerca de 95% da massa do núcleo infinito de resíduos TD está nos primeiros 3,88 s. Para a primeira decisão de um rollout sem terminal, 0,000188% dessa massa teórica cai além das 256 decisões. Quando se dá o mesmo peso a todas as posições de um rollout sem terminal, são 7,39%. Esses números descrevem a parcela de resíduos explícitos e não medem a qualidade do bootstrap nem a duração do mérito aprendido. O valor do crítico pode propagar informação sobre horizontes maiores entre atualizações.

### O que se pôde recuperar decisão a decisão

**Confirmado.** Os oito hashes da fita `15368704` coincidem com a primeira coleta de A1 e B1. Cada worker recebeu cerca de 17,0 s da primeira onda. A fita `08464896` fornece uma referência anterior em condições de início semelhantes. As duas fitas totalizam 4.096 decisões, sem morte ou truncamento nelas. A normalização dos 32 minibatches de cada fita reproduziu exatamente os hashes arquivados. A maior diferença de recomputação da GAE em float64 para o rollout pareado foi 0,000050. [Arquivos da equivalência](UPDATE_EQUIVALENCE.md) · [Diagnóstico das fitas](learning-dynamics-v4/results.json)

| Fita | Vantagem bruta média ± DP | % vantagem bruta positiva | Mudança de sinal após normalização | RMSE contra alvo GAE |
| --- | ---: | ---: | ---: | ---: |
| `08464896` | −0,00718 ± 0,09826 | 36,8% | 5,80% das visitas | 0,0985 |
| `15368704` | −0,00110 ± 0,14268 | 43,4% | 2,42% das visitas | 0,1427 |

A média das vantagens após normalização ficou próxima de zero nas duas fitas, com DP populacional de 0,9980 nas visitas das quatro épocas. Em `15368704`, os resíduos TD médios foram +0,1056 nas 25 decisões com XP e −0,4006 nas sete com queda observável de HP. As vantagens médias foram +0,1920 e −0,1972. O HP é lido antes e depois da decisão, portanto a queda mede variação líquida observável. Decompondo a GAE por linearidade, as médias das parcelas da fita pareada foram +0,1229 de sobrevivência, +0,0486 de XP, −0,0021 do potencial e −0,1706 do termo de valor. Morte e bootstrap terminal tiveram cobertura zero nessa fita. O RMSE contra GAE é a norma RMS da vantagem bruta, uma medida de ajuste ao alvo local, dependente das próprias previsões do crítico.

O retorno **descontado** completo tem cobertura zero nas 880 avaliações. Totais de XP e HP por onda não informam quando cada recompensa aconteceu. Nas oito janelas da fita pareada, a média por worker do trecho observado foi 2,3024 sem desconto e 2,2375 descontado com a recompensa de treino. Reponderada para avaliação, foi 1,9899 e 1,9364, respectivamente. O bootstrap de fronteira com o valor de treino adicionou em média 42,0148 ao retorno de treino. Essa parcela é uma previsão de continuação, separada do retorno observado. O estudo anterior de calibração já contém retornos descontados completos pela recompensa de treino em 256 continuações, todas terminadas em morte. Ele encontrou erros locais e incerteza suficiente para deixar inconclusiva a mudança média de calibração no par regredido. A amostra não representa as trajetórias da Parte 3. [Calibração anterior](CONFIRMATION_AND_CRITIC.md#calibração-do-crítico)

**Indicativa.** Na fita pareada, as ações com vantagem bruta positiva antecederam mais XP em janelas de 15, 45 e 150 decisões. Com 150 decisões futuras observadas, houve mais quedas líquidas de HP no grupo positivo (29,1% de 237 contra 15,4% de 611). Na fita anterior a relação se inverteu (41,6% contra 53,5%). Em horizontes mais curtos, a fita pareada também mostrou menor frequência de queda de HP no grupo positivo. As janelas sobrepõem observações, cobrem apenas o começo da primeira onda e a própria definição de GAE contém recompensas futuras do mesmo trecho. O conjunto sustenta medir trocas temporais em outros estados. Atribuir um padrão de comportamento a λ permanece **inconclusivo**.

**Inconclusiva.** Uma falha do crítico ou da fronteira como explicação geral. Nos quatro braços e três etapas, a mediana de variância explicada variou entre 0,9941 e 0,9979, e a da value loss entre 0,255 e 0,432. Entre as duas últimas etapas de treino de B1, a value loss subiu de 0,286 para 0,366 e a variância explicada foi de 0,9966 para 0,9961. As 429 amostras históricas têm mediana de 0,9954 e value loss mediana de 0,323. Nos cinco rollouts amostrados entre `15368704` e o regredido histórico `15452672`, as medianas foram 0,9974 e 0,234. Variância explicada alta pode coexistir com erro de nível, de calibração ou em eventos raros. Na fita `15368704`, o RMSE das últimas 15 decisões foi 0,098 contra 0,145 antes delas. Na fita `08464896`, foi 0,166 contra 0,093. Terminais, ondas avançadas e vantagens por domínio e evento no restante do treino ficam sem série temporal para este contraste.

## Onde o desempenho mudou

A tabela usa o painel principal e a média das diferenças pareadas. O retorno da última coluna é o das mesmas partidas sob a recompensa do treino.

| Contraste | Modo | Δ sobrevivência (s) | Δ XP/min | Δ abates/min | Δ retorno de treino [IC95%] |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 origem → 256 | Determinístico | −27,90 | −5,86 | +1,16 | −10,90 [−32,12, +13,17] |
| A1 origem → 256 | Estocástico | −19,73 | −6,13 | +1,03 | −11,81 [−24,75, +2,35] |
| A2 origem → 128 | Determinístico | −96,14 | −11,50 | −4,85 | −35,13 [−58,40, −10,71] |
| A2 128 → 256 | Determinístico | +73,36 | +1,44 | −4,72 | +20,44 [+1,04, +38,23] |
| B1 128 → 256 | Estocástico | −43,04 | −8,99 | −11,99 | −17,37 [−34,21, −0,02] |
| B2 128 → 256 | Determinístico | +50,54 | +6,54 | +10,87 | +19,87 [−5,74, +44,40] |
| B2 128 → 256 | Estocástico | +7,91 | +2,88 | +13,87 | +4,47 [−8,78, +17,35] |

- **A1.** Os retornos caem da origem até o final nos dois modos. No determinístico, o número de partidas que alcançaram 60 s caiu de 20 para 17 e o HP incondicional a 240 s, de 43,25 para 20,90. Entre as sete seeds que sobreviveram até 240 s sob os dois checkpoints, o delta de HP foi −34,57. No estocástico, 300 s caiu de 9 partidas na origem e 11 no 41 para 5 no 256, embora o final tenha preservado 20/20 até 120 s. A fraqueza aparece em ondas e modos distintos.
- **A2.** No determinístico, o marco 128 perdeu seis partidas antes de 60 s e 40,20 HP incondicional aos 60 s em relação à origem. O dano da primeira onda passou de 34,20 para 82,05 HP/min exposto. No final ele voltou a 40,86, e o HP a 60 s passou de 45,60 para 79,40. Os 19/20 episódios até 60 s e 15/20 até 180 s no 256 contrastam com 14/20 e 7/20 no 128. XP total retornou de 152,25 a 218,35, ainda abaixo dos 280,50 da origem. Houve recuperação defensiva inicial com recuperação incompleta do rendimento.
- **B1.** No principal estocástico, de 128 a 256 todos continuaram chegando aos 60 s, mas a chegada aos 120 s caiu de 19 para 14 e o P10 perdeu 34,85 s. O dano na segunda onda subiu de 6,50 para 29,96 HP/min exposto. A queda de HP incondicional aos 120 s foi −29,75. Nas 13 seeds sobreviventes sob ambos, o delta foi −5,46, com IC95% que inclui zero. A taxa de dano de quem entra nessa onda e a menor frequência de sobrevivência localizam a mudança melhor do que o HP dos sobreviventes sozinho. O XP/min e os abates/min caíram com ICs pareados inteiramente negativos. A variante determinística do B1 entre esses marcos ganhou 6,67 s e perdeu 3,68 XP/min e 1,41 abates/min em média.
- **B2.** No principal determinístico, de 128 a 256 as chegadas aos 180 e 240 s passaram de 11/9 para 17/17. O HP incondicional a 180 s subiu 14,50, mas nas nove seeds que sobreviveram em ambos o delta foi −4,33, com IC95% que inclui zero. A melhora de cobertura até 240 s e o ganho de abates/min (IC95% +4,01 a +17,98) são evidências distintas. Aos 300 s, apenas 7/20 partidas do 256 chegaram, ante 10/20 da origem. No complementar estocástico, do 41 ao 256, a sobrevivência caiu 48,15 s [−88,19, −7,02], 300 s caiu de 13/20 para 5/20, XP/min ficou semelhante e abates/min subiu 5,64 [+0,58, +10,72]. O candidato preservou maior ritmo ofensivo nesses episódios e perdeu parte do benefício de sobreviver mais tempo. Ainda reteve +3,53 de retorno de avaliação frente à origem nesse painel, cerca de 27% do ganho observado no marco 41.

**Confirmado no painel**, com os respectivos recortes e ICs, que duração, rendimento ofensivo e HP por onda variaram em sentidos diferentes. **Inconclusivo** se essas mudanças representam esquecimento de uma competência em estados idênticos. As partidas tiveram exposição diferente. Os cortes por comando de movimento são comparáveis nos marcos novos, mas faltam nos históricos principais e variam conforme a rota. Na primeira onda, só A1 e A2 determinísticos tiveram quedas pronunciadas de alcance no pior marco. No B1 estocástico a separação maior surgiu na segunda onda. Isso enfraquece atribuir as regressões a um único gargalo tardio.

## Hipóteses e próximo teste

| Ordem | Hipótese | Classificação e alcance |
| --- | --- | --- |
| 1 | A concentração da coleta reduz as oportunidades de aperfeiçoar as decisões no fim da partida | **Confirmada** a concentração. **Indicativa** sua relevância para competência tardia. **Inconclusiva** a contribuição causal para a perda de desempenho nas ondas iniciais |
| 2 | A política troca desempenho tardio por benefícios imediatos, ou o crítico distribui o mérito de modo inadequado | **Inconclusiva.** Sinais mistos em duas fitas do início e erros localizados na calibração anterior. Falta parear decisões de ondas e terminais diferentes |
| 3 | Os pesos diferentes de treino e avaliação fabricam as regressões | **Contrariada** pela reponderação das 880 partidas. O efeito de mudar a recompensa durante o treino permanece inconclusivo |
| 4 | O domínio randomizado domina o conjunto de experiências, ou explica por si só as regressões | **Contrariada** a dominância agregada (49,86%). **Inconclusiva** a atribuição causal e **confirmada** a variação da mistura ao longo do treino |

**Intervenção prioritária proposta.** Comparar PPO global original com um braço no qual a loss substituta do ator dá peso 2 às transições que começam a partir de 300 s e peso 1 às demais, normalizado para média 1 no rollout. Nos dados observados, 4,85% passariam a representar cerca de 9,24% da soma desses pesos. É uma mudança na ênfase do objetivo do ator para o mesmo volume de experiências on-policy. Valor, entropia, recompensa, γ, λ, configuração de DR e resets ficam fixos. A norma global continua 0,5, com a composição do gradiente registrada porque a intervenção pode mudá-la. O tempo já existe na observação compatível com V4. A inferência usada pelo JEV independe do ponderador de treino.

Protocolo proposto com o mesmo checkpoint `15368704` e Adam, streams 7123 e 7124 e o mesmo orçamento de 256 rollouts nos pares. Os arquivos de A1/A2 servem como controles se a equivalência do protocolo e do prefixo for verificada. Medir no painel principal ganho sustentado no alcance de 300/315/360 s e XP/min, com sobrevivência média, P10, HP a 60/120 s e mortes antes de 120 s como guardas. Exigir concordância da direção dos efeitos nos dois streams e conservar o painel complementar como verificação. Reportar também taxa de rollouts com amostras elegíveis e peso efetivo. O custo adicional esperado é uma vetorização escalar simples por lote. O risco é trocar competência inicial por melhorias raras ou reforçar poucas trajetórias correlacionadas quando a exposição avançada for baixa. O resultado testaria reponderação por fase, em vez de simular início de episódios em fases diferentes.

**Coleta diagnóstica mínima futura.** Usar dois checkpoints com estado íntegro de continuidade, escolhidos pelas janelas já arquivadas para cobrir uma fronteira com episódios precoces e outra com algum worker a partir de 300 s. Capturar dois rollouts consecutivos por checkpoint com a política congelada sob os locks e a proteção térmica existentes, até 8.192 decisões, para observar um trecho de até 34,13 s e distinguir a fronteira de um reset. Por decisão, bastam ID do episódio, worker, passo, tempo/onda, DR efetivo, ação, perda de HP, XP, abates, máscara de bloqueio, contagem de ameaças e nível do Whip. Registrar também termos da recompensa, `V(s)`, `V(s′)`, valor da observação terminal quando truncada, máscara de terminal/truncamento, resíduo TD, vantagem bruta e índices e estatísticas de normalização do minibatch. Índices e estatísticas podem ser calculados em cópia offline com o mesmo RNG. A coleta pode medir associações temporais e o peso de decisões raras, com cobertura declarada para estratos sem terminais. Por decisão são suficientes alguns escalares, com custo de armazenamento muito menor que salvar tensores V4. As duas fitas do início deixam em aberto a viabilidade e os efeitos do peso proposto. A intervenção e essa coleta ficaram para uma etapa futura.

## Reprodução e verificação

O comando lê os JSONs, repondera retornos, confere as fitas NPZ e gera os três gráficos em CPU. Use um destino novo para preservar a execução publicada.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$Saida = 'reports/ppo-policy-diagnostics/learning-dynamics-v4-repro'
& $Py -B -X utf8 -m scripts.diagnose_ppo_learning_dynamics --output $Saida
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_learning_dynamics.py
```

A análise final de referência levou 14,1 s, com pico medido de 58,8 °C no HWiNFO. O processo abriu as fontes apenas para leitura, com destino exclusivo e verificação de hashes. Foram aprovados 12 testes dirigidos em 5,59 s, oito novos e quatro reaproveitados, com 14 fora da seleção. Os testes usam arrays e registros sintéticos de reponderação, deduplicação das épocas, janelas parciais, GAE, bootstrap, censura e pareamento. A execução real conferiu 640 hashes, 880 partidas e 1.024 rollouts já publicados. [Análise offline](../../scripts/diagnose_ppo_learning_dynamics.py) · [Testes](../../tests/test_ppo_learning_dynamics.py) · [Resultados](learning-dynamics-v4/results.json) · [Retornos por partida](learning-dynamics-v4/episode-returns.json)
