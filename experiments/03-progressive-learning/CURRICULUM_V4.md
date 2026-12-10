# Parte 3.4 — Currículo PPO V4 com estados autênticos

A análise da ponderação temporal 2× está encerrada. O piloto testa se a exposição direta a fases intermediárias e avançadas melhora as partidas iniciadas em 0 s, preservando a defesa inicial e a eficiência ofensiva. A referência é o PPO V4 com clipping global. [Análise anterior](../../reports/ppo-policy-diagnostics/LATE_WEIGHTING_ANALYSIS_V4.md)

## Banco congelado

O inventário aprovado no commit `69cc1d8` forneceu 885 candidatos a partir de 120 s, dos quais 859 têm assinaturas distintas de seed, tempo, física, tensor V4 e RNG da física e dos upgrades. A seleção percorreu primeiro as faixas mais escassas. Em cada faixa, equilibrou os domínios e favoreceu a cobertura de braços de origem e de tercis de HP relativo, XP bruto, nível, Whip, inimigos totais e inimigos em 1 u. O desempate tem seed fixa `20261205`. A seleção limita cada trajetória relacionada a um estado e cada seed a um estado por faixa e dois no banco inteiro.

| Faixa de início | Probabilidade no reset | Treino nominal | Treino DR | Reserva de sufixos |
| --- | ---: | ---: | ---: | ---: |
| 0 s, partida natural | 80% | — | — | — |
| 120–180 s | 4% | 12 | 12 | 2 |
| 180–240 s | 4% | 12 | 12 | 2 |
| 240–300 s | 5% | 12 | 12 | 2 |
| 300–360 s | 5% | 8 | 8 | 2 |
| 360–487 s | 2% | 7 | 7 | 2 |

O banco tem **102 estados de treino** e **10 estados de sufixo reservados**, um nominal e um DR por faixa. Cada uma das dez seeds reservadas fica integralmente fora da seleção de treino. Elas separam a exposição ao banco neste piloto. Os checkpoints geradores já foram treinados no intervalo 1000–1999. As seeds de desenvolvimento, os dois painéis independentes e 3001–3010 ficam fora de ambas as partições.

Cada arquivo contém um `Episode` autêntico com física, relógio, entidades, progressão e RNGs. O manifesto liga o arquivo à fronteira e ao rank de origem, com hashes do episódio, tensor V4, RNG e checkpoint. O congelamento confirmou os hashes e a recodificação com o tensor publicado. Use somente os arquivos locais provenientes desse inventário, com integridade validada. [Manifesto congelado](../../reports/ppo-policy-diagnostics/authentic-curriculum-v4/bank/manifest.json) · [Inventário de origem](../../reports/ppo-policy-diagnostics/late-weighting-analysis-v4/results.json)

## Reset, retorno e continuidade

O sorteio da faixa e o embaralhamento dos estados têm RNGs dedicados por stream e rank. Cada worker percorre uma permutação sem reposição dos estados da faixa antes de sortear outra. As repetições entre workers e ciclos ficam registradas. Os resets naturais mantêm seus cursores e a ordem dos sorteios de DR. O sufixo mantém os multiplicadores arquivados até o término. Cada reset restaurado desserializa sua própria cópia.

O wrapper mantém o `Monitor`, as partições de seeds e o RNG de ações do destino. A continuidade publica o worker com os dois RNGs de seleção, a fila de estados, o histórico e o episódio ativo. A validação confere banco, stream, cursores naturais e contagens. No campo histórico de DR, os cursores e sorteios se referem aos inícios naturais. A contagem de transições cobre a mistura inteira. O bloco `training_execution.curriculum` registra os sufixos e a origem de cada episódio ativo.

O relógio físico permanece absoluto. O retorno, o tempo vivenciado, o dano e os contadores do monitor começam no reset. As taxas de XP e abates usam apenas os incrementos e a duração do sufixo. Marcos e ondas anteriores à restauração aparecem como indisponíveis. O potencial de HP utiliza a fração real restaurada na primeira decisão. O SB3 recebe o reset como início de episódio, usa continuação zero na morte e usa a observação terminal aos 487 s. A GAE usa o sinal de início do próximo episódio e o valor da fronteira do rollout. Todas as ações e transições posteriores são coletadas pela política atual. [Reset e métricas](../../scripts/ppo_curriculum_training.py) · [Validação das publicações](../../scripts/ppo_curriculum_protocol.py)

## Plano e critérios fixados

| Braço | Stream | Origem | Orçamento novo |
| --- | ---: | ---: | ---: |
| D1 | 7123 | 15.368.704 | 256 rollouts / 524.288 decisões |
| D2 | 7124 | 15.368.704 | 256 rollouts / 524.288 decisões |

Os dois braços herdam os pesos e Adam de `g5-obstacles-v4-7m/checkpoints/step-15368704`, V4 com 6.232 entradas, física Fidelity V2, horizonte de 487 s e oito workers. Cada worker coleta 256 decisões por rollout. Minibatch de 256, quatro épocas, LR 0,000025, gamma 0,9998, GAE 0,95, entropia 0,01, coeficiente de valor 0,5, clipping PPO 0,2 e clipping global da norma 0,5. A loss do ator tem peso unitário. O treino mantém +0,10/s, +0,20 por XP bruto, morte com coeficiente zero e potencial de HP. A avaliação nominal usa a recompensa histórica, com +0,10 por XP bruto e −2 na morte, e começa sempre em 0 s.

As 320 avaliações arquivadas da origem, A1 e A2 são verificadas por protocolo, checkpoint e hash. Serão 240 partidas novas. O rollout 128 usa 2101–2120 e o 256 usa 2101–2120 e 42001–42020, ambos em modos determinístico e estocástico. A avaliação usa quatro processos e salva cada partida com hash. O painel de sufixos permanece reservado.

O critério de interesse exige ganho de alcance de **315 e 360 s** aos 256 rollouts contra A no painel principal, nos dois streams de um mesmo modo. Sobrevivência média, P10, retorno, XP/min, abates/min e HP incondicional aos 60 e 120 s devem ser preservados ou melhorar contra o controle e a origem. Mortes precoces e dano por minuto antes de 120 s devem ser preservados ou cair. Alcance e eficiência ofensiva devem sustentar a direção de 128 a 256. A regra histórica de refinamento usa a trajetória 0/128/256. As diferenças são pareadas com IC95%. O agregado tem dois streams de treino e reamostra seeds dentro de cada painel e modo. XP/min e abates/min por fase exigem cobertura em ambos os lados. A consolidação mostra a cobertura, inclusive para o contraste dentro de D.

O log `updates.jsonl` registra resets com origem, seed, trajetória, faixa, domínio, repetições e latência. As transições são estratificadas por onda, origem do reset e DR. Há vantagens antes da normalização, normas pré e pós-clipping, entropia, KL, duração, alcance, HP, retorno e eficiência ofensiva dos episódios concluídos. O ganho de competência será medido nas avaliações de inícios naturais. A fração de 20% de resets autênticos é uma probabilidade de sorteio. A fração de transições depende da duração dos sufixos.

## Validação e custo

| Verificação | Resultado |
| --- | --- |
| Currículo desligado | Primeira coleta, primeiro minibatch, atualização de 32 passos do Adam e cursores iguais aos arquivos de A1 e A2. |
| Rollout misto de oito workers | Seis resets naturais e dois restaurados, com 512/2.048 decisões em sufixos. Um worker recebeu um estado proveniente de outro rank. |
| Retomada | Dois trechos de 768 decisões coincidiram nos tensores, ações, recompensas, RNGs e estados. Três lotes posteriores de resets reproduziram quatro seleções autênticas. |
| Terminais autênticos | A seed 1177 morreu aos 334,40 s. A seed 1333 truncou em 487 s após começar em 479,15 s. O erro máximo da recompensa corrigida pelo bootstrap foi zero em float32. O erro absoluto máximo da GAE contra a referência foi 7,25e−6. |
| Isolamento | 1.416 verificações de hash das fontes, pesos e Adam iniciais intactos, carregador de avaliação sem ambiente de currículo. |

Foram **7.936 decisões nas provas dinâmicas**. A validação principal usou 7.680 decisões em 137,4 s, com pico de 67,2 °C. A prova de terminais usou outras 256 decisões e atingiu 56,9 °C. Apenas três atualizações de rollout em cópias descartáveis foram usadas para validar coleta, publicação e Adam. Houve 51 testes dirigidos aprovados em 30,12 s. A prova térmica dos terminais passou separadamente. O plano final foi validado sem iniciar D1/D2. [Validação principal](../../reports/ppo-policy-diagnostics/authentic-curriculum-v4/validation.json) · [Prova dos terminais](../../reports/ppo-policy-diagnostics/authentic-curriculum-v4/terminal-smoke.json) · [Plano congelado](../../runs/ppo-experiments/v4-authentic-curriculum-256/plan.json)

No rollout misto, restaurar um estado custou **10,9–11,9 ms** por reset, contra 1,1–1,9 ms nos resets naturais observados. A instrumentação somou 4,8 ms em 4,08 s de coleta, cerca de **0,12%**. O rollout misto coletou 502 decisões/s. Os naturais coletaram cerca de 1.015–1.023 decisões/s, com todos os workers nos primeiros segundos. A diferença inclui o custo das ondas densas e a espera pelo worker mais lento. Essa amostra mede o mecanismo e a carga do smoke, com throughput sustentado do experimento ainda por medir.

Os 102 estados de treino têm 102 seeds distintas, 51 estados por domínio e participação de 16 a 18 estados por braço. Acima de 360 s, o banco de treino tem 14 estados, todos com Whip no nível 8. A reserva protege contra reutilização de seeds nos testes de sufixo. O viés de sobrevivência e a escassez de estados próximos ao horizonte continuam sendo limites do banco.

O banco e o manifesto ocupam cerca de **5,3 MiB**. A cadência de 34 checkpoints por braço permite estimar até **0,6 GiB** para o experimento completo, com 2 GiB exigidos na validação de espaço. Reserve **55–70 min** para o treino sequencial e **20–25 min** para avaliar as 240 partidas, com base nos braços anteriores e na maior exposição potencial a ondas densas. As durações excluem pausas térmicas e dependem da distribuição de sobrevivência. O orçamento inicial da validação termina antes de qualquer treinamento de produção ou partida dos painéis.

## Comandos PowerShell 5.1

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

& $Py -B -X utf8 -m scripts.run_ppo_curriculum validate --hwinfo-csv $Sensor
```

Execute cada etapa manualmente após a anterior terminar com êxito.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_curriculum train --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_curriculum evaluate --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_curriculum consolidate --hwinfo-csv $Sensor
```

Use `Ctrl+C` para interromper. Os comandos de treino e avaliação retomam pelo último checkpoint válido e pelas partidas já publicadas. O executor pula um braço concluído após conferir pesos, Adam e logs. O treino publica em 0, a cada oito rollouts e em 41. A cauda posterior à publicação é arquivada para auditoria. Um braço incompleto sem fronteira íntegra requer inspeção e `train --restart-arm D1` ou `D2`, com arquivamento da tentativa anterior.

```powershell
$Run = 'runs\ppo-experiments\v4-authentic-curriculum-256'
Get-Content -LiteralPath (Join-Path $Run 'training-status.json') -Raw
Get-Content -LiteralPath (Join-Path $Run 'D1\monitor.json') -Raw
Get-Content -LiteralPath (Join-Path $Run 'D1\updates.jsonl') -Tail 1
Get-Content -LiteralPath (Join-Path $Run 'evaluation\status.json') -Raw
```

O executor usa os locks compartilhados de treino e dos experimentos de origem. A proteção térmica exige o CSV recente de Tctl/Tdie e interrompe a 90 °C em uma leitura ou 85 °C por 30 s. A consolidação publica `evaluation/summary.json`, `evaluation/REPORT.md` e `evaluation/learning-curves.png`.

O banco e os resultados preparatórios ficam em `reports/ppo-policy-diagnostics/authentic-curriculum-v4/`. Em um checkout com as fontes e versões compatíveis, as operações `freeze` e `smoke` antecedem `validate`. O executor protege os artefatos publicados contra sobrescrita.

O SHA-256 do manifesto do banco é `4085af25e0e1aaf4f327db7fe43693336f03f566962009b9759f85f9c680fe2c`. O SHA-256 do plano publicado neste worktree é `ee9ded9e15990e761c65e41b989140ba6f48bfbbc6783c02ce1c553cc70c76aa`. Os estados, o plano e os resultados de smoke são artefatos locais.

```powershell
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_curriculum.py tests/test_ppo_progressive.py tests/test_ppo_late_weighting.py tests/test_ppo_late_analysis.py tests/test_ppo_learning_dynamics.py
# Prova térmica dos terminais em um destino ainda sem terminal-smoke.json.
$env:PPO_CURRICULUM_TERMINAL_PROOF = '1'
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_curriculum.py -k authentic_terminals_live
Remove-Item Env:\PPO_CURRICULUM_TERMINAL_PROOF
```
