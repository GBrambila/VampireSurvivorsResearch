# Parte 2 — Representações internas e uso das entradas V4

## Protocolo

Reapresentamos os 512 tensores V4 de 6.232 entradas do painel congelado a quatro checkpoints históricos e aos dois intermediários de clipping. O painel vem de quatro trajetórias de `15368704` e `15452672`, nas seeds 2106 e 2114, com física nominal Fidelity V2. Os 64 estados completos mantêm os 32 casos do piloto anterior e acrescentam oito por trajetória, com critérios de exposição, dano, densidade, cota, parede e onda. A amostra é diagnóstica e inclui estados enriquecidos por risco. [Auditoria](AUDIT.md) · [Painel e trajetórias](frozen-policy-comparison-20261203/panel.json) · [Seleção dos 64 estados](representation-v4-20261204-verified/branch-plan.json)

Os checkpoints `12847616` e `10502656` são as referências históricas de retorno médio e mínimo. Em `15368704 → 15452672`, as médias arquivadas de sobrevivência passaram de 255,24 para 185,50 s no modo determinístico e de 263,53 para 218,80 s no estocástico. As seis políticas compartilham cenário, contrato, arquitetura e mapa de ações. O estudo apresenta as duas políticas de clipping como comparações de inferência. O clipping global permanece como referência. [Avaliações e comparação neural anteriores](POLICY_COMPARISON.md)

## 1. Ordem, seleção e redundância

**Confirmado.** Permutar comuns, prioritários e gemas separadamente ou em conjunto preservou os 512 argmax nos seis modelos. Cada linha viajou com valores, máscaras e presença, inclusive padding. O maior desvio entre saídas foi de 7,63 × 10⁻⁶ nos testes das quatro permutações por checkpoint. A invariância abrange a ordem interna dos conjuntos fixados. A escolha de quais entidades entram nesses conjuntos e a identidade das células regionais seguem regras próprias. [Resultados de permutação](representation-v4-20261204/frozen-inference.json) · [Extrator](../../src/vs_sim/research/deep_sets.py)

**Confirmado.** O censo precede a cota. Dos 33.525 registros repetidos de inimigos por estado, 14.390 (42,9%) aparecem também em detalhe. Das 24.432 gemas, 6.085 (24,9%) aparecem nos dois caminhos. A cota de 32 comuns ocultou pelo menos um candidato em 292/512 estados. A cota de 16 prioritários nunca foi atingida no painel. Os comuns disputam slots pelo raio de detalhe e distância mundial, enquanto prioritários podem entrar de fora do raio. O censo retém contagens, extremos e momentos por célula, inclusive das entidades sem slot. O maior efeito ao ocultar simultaneamente os dois caminhos é compatível com sobreposição e complementaridade entre eles. [Cobertura e ablações](representation-v4-20261204/frozen-inference.json) · [Censo](../../src/vs_sim/research/spatial_observation.py)

**Confirmado no piloto.** Atravessamos quatro tipos de fronteira, com oito casos por tipo. Cada caso usa dois deslocamentos de 0,0002 u em cópias da mesma origem, um dentro do intervalo e outro cruzando o limite. Movemos um inimigo em até 0,10 u em relação ao estado real, sem introduzir contato com o jogador nem aprofundar interseções existentes. No terceiro contraste, a física permanece idêntica e só muda a decisão representacional de cota, detalhe ou célula. Os três estados físicos foram testados com as nove ações. Nenhum cruzamento alterou o conjunto sem dano, contatos, XP, abates, acertos, bloqueios ou duração das ações nessa janela. Apenas o setor produziu mudança de folga, de até 4,08 × 10⁻⁵ u. [Casos, rótulos e comparação a física fixa](representation-v4-20261204-verified/spatial-boundaries.json)

| Fronteira | TV mediana 15368704 / 15452672 | Trocas de argmax 15368704 / 15452672 | Maior TV nos seis modelos |
| --- | ---: | ---: | ---: |
| Substituição na cota | 0,0016 / 0,0015 | 0/8 / 0/8 | 0,0103 |
| Entrada ou saída do raio de detalhe | 0,0723 / 0,0804 | 2/8 / 1/8 | 0,2403 |
| Setor | 0,0406 / 0,0328 | 2/8 / 1/8 | 0,5792 |
| Anel interno ou médio | 0,0024 / 0,0028 | 0/8 / 1/8 | 0,3775 |

O controle de igual deslocamento dentro do intervalo teve TV máxima de 4,31 × 10⁻⁶ e nenhuma troca de argmax. Trocar a atribuição discreta com física fixa reproduziu a contagem de trocas observada no cruzamento. Nos oito casos de detalhe, um pin saiu e o censo mudou do terceiro para o quarto anel, além de mudar os contadores globais relacionados. Os testes que isolam anel e setor atribuem parte dessa sensibilidade ao censo. Os oito setores desta amostra vêm da onda 1. A frequência dessas mudanças em partidas e sua influência na regressão tardia permanecem inconclusivas. [Resultados e identidades por fronteira](representation-v4-20261204-verified/spatial-boundaries.json)

## 2. Utilização das entradas e das representações

A tabela mostra a TV mediana das nove probabilidades e o número de argmax alterados em 512 estados. Ocultar campos zera seus valores e máscaras. Para comuns e prioritários, preservamos a presença dos slots e o censo. A intervenção sobre gemas oculta pins, dados regionais e globais de gemas e conserva a ocupação por inimigos. As atenuações multiplicam as saídas aprendidas dos encoders. Para comuns e prioritários, contagem e menor distância continuam disponíveis. Para regiões, a atenuação também reduz a representação aprendida das estatísticas regionais. [Resultados por onda, densidade e situação](representation-v4-20261204/frozen-inference.json)

| Grupo ocultado | 12847616 | 15368704 | 15452672 | 10502656 | Interm. 7123 | Interm. 7124 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comuns | 0,073 / 64 | 0,087 / 103 | 0,081 / 91 | 0,060 / 59 | 0,088 / 91 | 0,097 / 101 |
| Prioritários | 0,023 / 38 | 0,038 / 47 | 0,034 / 45 | 0,025 / 29 | 0,034 / 51 | 0,026 / 25 |
| Regiões | 0,419 / 323 | 0,425 / 349 | 0,414 / 345 | 0,433 / 370 | 0,417 / 307 | 0,430 / 317 |
| Gemas | 0,221 / 187 | 0,183 / 192 | 0,182 / 187 | 0,179 / 197 | 0,167 / 184 | 0,174 / 173 |
| Geometria defensiva | 0,081 / 69 | 0,101 / 85 | 0,099 / 79 | 0,062 / 64 | 0,097 / 84 | 0,094 / 82 |
| Jogador | 0,168 / 163 | 0,197 / 181 | 0,207 / 188 | 0,137 / 137 | 0,198 / 177 | 0,208 / 186 |
| Whip | 0,076 / 74 | 0,049 / 54 | 0,050 / 40 | 0,050 / 46 | 0,048 / 50 | 0,048 / 33 |
| Walls | 0,004 / 3 | 0,006 / 6 | 0,007 / 6 | 0,006 / 10 | 0,005 / 11 | 0,007 / 3 |
| PlayerWall | 0,005 / 5 | 0,006 / 8 | 0,007 / 4 | 0,006 / 10 | 0,005 / 12 | 0,007 / 4 |

**Confirmado.** Os agregados regionais têm a maior influência medida no ator. Com regiões ×0,5, a TV mediana foi 0,101–0,117, frente a 0,040–0,044 em comuns ×0,5. Nos 342 estados elegíveis, ocultar prioritários produziu TV mediana de 0,075 e 0,072 na referência e na regressão. Ocultar apenas inimigos das regiões, mantendo gemas, deu TV de 0,512 e 0,510. Ocultar também os pins elevou esses valores a 0,697 e 0,666. A não linearidade e a ocultação fora da distribuição limitam interpretações sobre redundância útil. [Ablações e elegibilidade](representation-v4-20261204/frozen-inference.json)

**Confirmado.** Na referência e na regressão, ocultar geometria alterou em 42,9% e 41,0% a norma L2 relativa dos embeddings contextualizados dos comuns. A alteração relativa caiu para 19,0% e 18,5% na saída do extrator do ator. A magnitude da resposta atravessa o pooling nos dois checkpoints. A mediana da margem entre as duas ações mais prováveis foi 0,241 e 0,233. A mediana da entropia foi 1,144 e 1,203 nats, e a de `V(s)` passou de 34,80 para 31,36. As distribuições, os logits, as margens e os deltas de valor das intervenções foram gravados. [Ativações e medidas](representation-v4-20261204/frozen-inference.json) · [Saídas em NPZ](representation-v4-20261204/frozen-outputs.npz)

**Indicativo.** As duas categorias de parede têm pouca influência mediana nas ações deste painel. Há leitura válida em todas as oito direções, mas 3.825/4.096 direções de Walls e 3.656/4.096 de PlayerWall atingem o alcance de 1,936 u. Ocultar PlayerWall mudou `V(s)` em mediana absoluta de 6,93 na referência e 11,14 na regressão. Essa intervenção também oculta a validade de um campo normalmente presente. A diferença de valor por si só é insuficiente para inferir a qualidade da estimativa em colisões reais. [Medidas por grupo e por situação](representation-v4-20261204/frozen-inference.json) · [Sonda de obstáculos](../../src/vs_sim/research/obstacle_observation.py)

**Indicativo.** Em estados com comuns, 50,3% dos slots na referência e 49,9% na regressão forneceram pelo menos um máximo exclusivo no ator, em média. O slot de menor distância forneceu um máximo exclusivo em 73,8% e 74,4%. Os demais slots ainda contribuem pela média. Na primeira camada Tanh da cabeça do ator, 46,7% e 46,8% das ativações têm módulo ≥0,99. A proximidade da saturação e a ausência de relações explícitas entre pares de inimigos são limitações possíveis. Os dois checkpoints têm números semelhantes. Estes resultados deixam em aberto se a capacidade da rede limita o refinamento. [Cobertura do pooling e ativações](representation-v4-20261204/frozen-inference.json)

## 3. Segurança imediata

Reproduzimos as ações e os tensores dos quatro replays. Cada cópia passou pela prova de estado, transcrição e RNG até 10 s ou a terminação. Cada ação original também reproduziu a primeira testemunha com os medidores de contato e parede ativos. As 576 ações alternativas duraram até quatro ticks físicos, com encerramento antecipado por morte ou upgrade. A folga é medida no teste de contato do motor antes de separar os corpos. Registros de dano, XP, acertos e resolução de paredes vêm do simulador. [Resultados brutos e provas](representation-v4-20261204-verified/physical-outcomes.json) · [Medidas de segurança](representation-v4-20261204-verified/defensive-inference.json)

Das 576 ações, 59 perderam HP, 77 tiveram contatos, 27 sofreram bloqueio total ou parcial, 42 coletaram XP e 38 produziram acertos. Os causadores do dano estavam em detalhe nas 59 ações com perda de HP, contando repetições de uma mesma entidade em ramos diferentes. Os estados cobrem as ondas 1–8. Cinquenta e três tinham nove ações seguras, oito eram mistos e três não tinham ação sem perda de HP. Este denominador limita comparações por onda. [Desfechos por ação e IDs dos causadores](representation-v4-20261204-verified/physical-outcomes.json)

| Política | Massa segura nos 8 mistos | Argmax seguro | HP perdido pelo argmax nos 64 estados |
| --- | ---: | ---: | ---: |
| 12847616 | 66,21% | 5/8 | 20 |
| 15368704 | 64,33% | 5/8 | 20 |
| 15452672 | 63,07% | 5/8 | 20 |
| 10502656 | 63,77% | 5/8 | 20 |
| Intermediário 7123 | 66,64% | 6/8 | 16 |
| Intermediário 7124 | 65,26% | 5/8 | 20 |

**Contrariada no recorte a hipótese de perda ampla de defesa imediata.** Referência e regressão acertaram os mesmos cinco estados mistos e perderam a mesma quantidade de HP no painel. A maior diferença de massa segura ocorreu em um estado da onda 1 aos 18,80 s, de 19,33% para 9,72%. Retirar a geometria explícita alterou a massa segura média em −0,17 e +0,45 ponto percentual, respectivamente, sem trocar o resultado seguro de nenhum argmax. Na troca de cabeças em memória, o extrator da regressão com a cabeça anterior atingiu 63,99% de massa segura e 5/8 argmax seguros. A troca recíproca atingiu 63,10% e 5/8. A informação geométrica continua afetando as representações. A evidência é inconclusiva quanto à perda de informação recuperável pelo extrator ou à causa da regressão ao longo do episódio. [Comparações e híbridos locais](representation-v4-20261204-verified/defensive-inference.json) · [Híbridos em partidas completas anteriores](CONFIRMATION_AND_CRITIC.md)

**Indicativo de uso insuficiente de uma informação disponível.** Em nove estados com alternativas de movimento bloqueadas e livres, a massa atribuída a movimentos com bloqueio foi 61,25% e 61,22%, condicionada a mover-se. Aos 80,12 s da seed 2114, o V4 sinaliza zero de folga para noroeste em PlayerWall com máscara válida. Ambos escolhem noroeste e ficam bloqueados nos quatro ticks. Aos 81,45 s há três ticks bloqueados antes da morte, em um estado no qual todas as ações perdem HP. Um bloqueio parcial pode ainda permitir deslizamento, como no caso de Walls aos 151 s. Esses casos confirmam que a leitura de parede pode antecipar uma restrição local. Os dados deixam em aberto quanto evitá-la melhoraria sobrevivência ou progresso. [Estados 509, 511 e 253](representation-v4-20261204-verified/physical-outcomes.json)

## 4. Decisão arquitetural

O resultado mais claro é uma descontinuidade na representação espacial partilhada por modelos de desempenhos diferentes. A ordenação em si passou no teste de invariância. A resposta à geometria, a cobertura do pooling e a defesa imediata mudaram pouco entre a referência e a regressão. Os dados atuais sustentam sondagens focadas da representação e ainda são insuficientes para adotar uma nova arquitetura. A análise supervisionada anterior encontrou sinal defensivo recuperável após pooling e benefício de Attention por ação quando combinada com geometria explícita, em outra distribuição de estados. [Diagnóstico histórico V1/V2](../../../../../reports/rl-representation-diagnostics/REPORT.md)

| Prioridade | Intervenção a testar posteriormente | Evidência, custo e compatibilidade |
| --- | --- | --- |
| 1 | Combinar localmente células adjacentes em um caminho residual regional | Visa reduzir o efeito medido das fronteiras de setor e anel. Usa as 32 células V4, com operações locais e pequeno custo. Um teste de bancada deve medir estabilidade nas bordas e retenção de informação direcional. Suavizar a atribuição das entidades no censo exigiria coordenação com o JEV. |
| 2 | Acrescentar pooling local condicionado à folga e à aproximação | Preserva a granularidade de um pequeno conjunto de ameaças que pode ter peso baixo na média ou ficar fora do máximo. Pode usar posições e máscaras V4 com custo linear nos slots e sem novos campos externos. A vantagem sobre média/máximo permanece em aberto. |
| 3 | Atenção por ação sobre os slots geométricos | O piloto supervisionado histórico mediu +9,2 pontos percentuais de escolhas seguras sobre Deep Sets com geometria. Atenção sem geometria teve resultado próximo ao controle. Nove consultas elevam o custo de inferência. O mecanismo cabe no tensor V4 e precisaria de validação de latência e paridade no bridge antes de adoção. |

O piloto deixa aberta a distinção entre perda de relações espaciais no pooling e leitura subótima das relações disponíveis. Também deixa em aberto a influência das travessias de fronteira durante uma sequência de decisões. Uma comparação futura precisa incluir danos mistos suficientes, casos de paredes e estados de ondas posteriores, mantendo os danos evitáveis em quatro ticks separados dos desfechos estratégicos. [Limitações da observação e da comparação por troca de componentes](AUDIT.md) · [Contrafactuais anteriores de 1, 3 e 10 s](BEHAVIORAL_PILOT.md)

## Adendo — as 160 avaliações complementares da Parte 1

Quatro arquivos oficiais conferidos pelos hashes do checkpoint e do manifesto. São 20 seeds 2101–2120 × dois modos × dois streams de treino × dois regimes. O contraste é intermediário menos global. O pareamento mantém a mesma seed de ambiente e de amostragem. O bootstrap usa 10.000 reamostragens pareadas de seeds de avaliação e agrega os streams com o mesmo peso. A inferência é condicional aos checkpoints obtidos nos dois streams. [Resultados por seed e ICs](representation-v4-20261204-verified/clipping-addendum.json) · [Piloto histórico](INTERMEDIATE_CLIPPING.md)

| Modo / stream | Δ retorno | Δ sobrevivência | Δ P10 de sobrevivência | Δ XP/min |
| --- | ---: | ---: | ---: | ---: |
| Determinístico / 7123 | −6,72 | −28,30 s | −105,30 s | −6,72 |
| Determinístico / 7124 | +5,21 | +3,16 s | −47,21 s | +12,38 |
| Estocástico / 7123 | −2,89 | −22,95 s | −13,98 s | +3,88 |
| Estocástico / 7124 | −6,42 | −32,86 s | −6,49 s | +0,91 |
| Determinístico / agregado | −0,76 | −12,57 s | −76,26 s | +2,83 |
| Estocástico / agregado | −4,65 | −27,90 s | −10,24 s | +2,40 |

**Contrariada neste painel a expectativa de superioridade comportamental consistente.** O P10 foi inferior nos quatro contrastes. Os IC95% agregados de sobrevivência foram [−59,37; +35,86] s no determinístico e [−71,95; +17,99] s no estocástico. Os de XP/min foram [−3,02; +8,61] e [−3,11; +7,88]. O primeiro painel, com seeds 42001–42020, continua preservado e mede o mesmo conjunto de modelos em outras partidas. [Avaliações complementares originais](independent-clipping-confirmation/)

## Integridade e reprodução

- A bancada de inferência congelada levou 30,81 s. A execução validada reaproveitou seus dois artefatos com conferência de hashes e concluiu em 162,93 s. A restauração e a defesa levaram 152,25 s. Os 32 testes de fronteira, com 864 ramos físicos curtos, levaram 7,55 s. A CPU registrou 52,9 °C no início e 63,8 °C de pico na execução validada.
- Os 32 casos do piloto coincidiram com as transcrições, os registros de defesa e os RNGs arquivados. O SHA sobre o grafo de objetos serializado por pickle divergiu entre execuções. A comparação entre o estado restaurado e a continuação original dentro da nova execução exigiu igualdade integral, incluindo esse hash. O replay também conferiu os 512 hashes dos tensores, todas as ações e os resultados arquivados.
- A primeira execução publicou a análise congelada antes de falhar na conversão de `EpisodeSettings`. A comparação com o grafo serializado arquivado foi investigada separadamente. Uma execução posterior publicou todos os desfechos e detectou que `predict()` do SB3 troca o modo do objeto carregado para avaliação. A execução final inicializou os modelos locais em `eval` e comprovou a integridade em memória do ator, do crítico, do Adam e dos RNGs de treino. As cinco saídas JSON da análise física e do adendo foram idênticas às produzidas na execução anterior que atingiu essas etapas.
- As 31 fontes e os dois artefatos reaproveitados passaram na conferência final de SHA-256. Foram usados o lock compartilhado, o lock da run e HWiNFO com leitura obrigatória. As seeds 3001–3010 ficam reservadas. Os scripts executam inferência e replays diagnósticos. [Manifesto, hashes, tempos e temperatura](representation-v4-20261204-verified/results.json)
- A suíte inicial teve 822 aprovados e três skips em 191,48 s. Os testes dirigidos passaram 42/42 em 8,25 s. A suíte final teve **834 aprovados e três skips em 194,01 s**, com pico de 64,4 °C. Há cobertura para permutação, máscaras, censo, contato, quatro fronteiras, configuração de replay, reutilização por hash e rejeição de divergência em RNG ou protocolo.

No worktree `runs/.worktrees/ppo-experiments-v1`, com os locks livres e o HWiNFO atualizando o CSV, executar em PowerShell.

```powershell
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/representation-v4-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.diagnose_ppo_representation `
  --project ../../.. --require-thermal --output $destino
```

Para reaproveitar a inferência arquivada, acrescentar `--reuse-frozen 'reports/ppo-policy-diagnostics/representation-v4-20261204'` e escolher um novo destino. A validação verifica o painel, o encoder, o runtime e os hashes antes de reaproveitar logits e ablações.

```powershell
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m pytest -p no:cacheprovider `
  tests/test_ppo_representation.py tests/test_ppo_behavior.py tests/test_ppo_policy_comparison.py `
  tests/test_representation_diagnostics.py tests/test_obstacle_observation.py
```
