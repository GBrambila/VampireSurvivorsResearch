# PPO V4 — ponderação de experiências a partir de 300 s

## Protocolo congelado

A Parte 3.3 testa se aumentar a contribuição das decisões tardias para o objetivo do ator favorece o refinamento. Na bateria anterior, 4,85% das decisões começaram a partir de 300 s. A ponderação normalizada elevaria sua parcela do peso de 4,85% para 9,24% em um rollout com essa proporção. A exposição reduzida é um resultado observado. Sua contribuição para as regressões permanece uma hipótese. [Diagnóstico da Parte 3](LEARNING_DYNAMICS_V4.md)

Cada decisão recebe peso bruto 1 se começar antes de 300 s e 2 se começar em 300 s ou depois. O wrapper lê `sim.t` imediatamente antes da ação, inclusive na transição que coincide com um reset posterior. A elegibilidade usa a comparação `t >= 300.0` em float64. A atribuição de onda mantém a tolerância da telemetria histórica à soma dos ticks. A divisão pela média dos 2.048 pesos produz `1/(1+f)` e `2/(1+f)`, sendo `f` a fração elegível. A média é 1 e a parcela atribuída às decisões elegíveis é `2f/(1+f)`.

A rotina experimental preserva a ordem do `PPO.train` do SB3 2.7.1 para o protocolo discreto utilizado. O objetivo por minibatch é `−mean(w × min(A_norm × ratio, A_norm × clip(ratio, 0,8, 1,2)))`. Tanto vantagens positivas quanto negativas recebem o peso depois do mínimo. O buffer reutiliza a mesma ordem por worker e tempo e os mesmos índices do SB3 a cada época. A normalização das vantagens continua por minibatch. Amostragem, recompensa, value loss e entropy loss têm o cálculo original. O clipping global de 0,5 ainda pode mudar indiretamente a atualização do crítico quando o gradiente do ator muda.

| Braço | Stream | Comparação arquivada | Orçamento |
| --- | ---: | --- | ---: |
| C1 | 7123, RNG nativo | A1 | 256 rollouts, 524.288 decisões |
| C2 | 7124, RNG de ação dedicado | A2 | 256 rollouts, 524.288 decisões |

Ambos partem de `g5-obstacles-v4-7m/checkpoints/step-15368704` e chegam a `step-15892992`. São oito workers, 256 decisões por worker, minibatches de 256, quatro épocas, LR 0,000025, gamma 0,9998, GAE 0,95, entropia 0,01, coeficiente do crítico 0,5 e clipping da razão 0,2. O cenário Fidelity V2 de 487 s, o encoder V4 de 6.232 entradas, os pesos, o Adam, os cursores, a DR e os resets naturais são herdados. A recompensa de treinamento inclui 0,1 por segundo, 0,2 por XP, morte com coeficiente zero e potencial de HP com gamma 0,9998. O B2 final permanece arquivado como candidato experimental.

A primeira coleta é conferida contra os oito hashes dos buffers A1/A2. A atualização com pesos unitários é comparada aos gradientes, pesos e momentos do primeiro minibatch e às métricas de todos os 32 minibatches da referência. A execução manual ainda verifica as oito primeiras linhas de otimização e os hashes finais dos pesos e Adam no rollout 8. A elegibilidade nesse prefixo deve ser zero, pois o ambiente parte de um reset e 8 × 256 decisões de quatro ticks cobrem no máximo 136,53 s por worker. Se o prefixo divergir, a fila para e a reutilização fica bloqueada. Como o código histórico é identificado por hashes, sua reprodução integral continua vinculada à revisão `2701f20`. Os planos publicados dos braços A1–B2 permanecem intocados.

## Coleta congelada e verificação numérica

Foram arquivadas **8.192 decisões distintas** em oito workers, sem atualização dos modelos de coleta. A fronteira inicial foi A2/0 em `step-15368704`. A fronteira tardia foi B2/41 em `step-15452672`, com dois workers em 306,35 e 378,87 s. A restauração conferiu a observação V4 e os cursores da fronteira, as assinaturas da física e dos RNGs de todos os workers e dos streams do pai. A ordem de serialização de um `frozenset` é canonicalizada apenas nas cópias usadas para comparação.

| Origem e rollout coletado | Decisões ≥300 s | Fração da coleta | Fração do peso | Peso mín. / máx. | Morte / truncamento | Coleta (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2/1 | 0/2.048 | 0,00% | 0,00% | 1,0000 / 1,0000 | 0 / 0 | 1,85 |
| A2/2 | 0/2.048 | 0,00% | 0,00% | 1,0000 / 1,0000 | 0 / 0 | 1,98 |
| B2/42 | 360/2.048 | 17,58% | 29,90% | 0,8505 / 1,7010 | 1 / 0 | 9,16 |
| B2/43 | 256/2.048 | 12,50% | 22,22% | 0,8889 / 1,7778 | 0 / 0 | 9,61 |

As 616 decisões elegíveis ocorreram em episódios variados, nas ondas 6 e 8. A cobertura tardia nominal e a cobertura de truncamentos foram zero nesta amostra. O bootstrap de truncamento foi conferido em fixture. O erro máximo absoluto de recomputação da GAE em float64 foi de 0,000067. Os arquivos por decisão incluem as contagens de ameaças, HP, Whip, bloqueios físicos, XP, abates, recompensa por termo, valores, resíduos TD, vantagens e a ordem das quatro épocas. O diagnóstico manteve os hashes dos pesos e Adam de coleta e das 278 fontes listadas. [Resumo e hashes](late-experience-weighting-v4/summary.json)

A primeira sessão registrou A2/1 integralmente. A segunda coleta parou antes de avançar a física, pois o campo de reset do subprocesso ficou vazio após a restauração. O diagnóstico passou a ler o domínio diretamente do worker. Para recuperar a fronteira, foram reproduzidas 2.048 ações já gravadas em 2,08 s, com a fita e os hashes idênticos. Essas ações são reexecuções físicas registradas à parte. A recuperação acrescentou somente os três rollouts pendentes ao conjunto. [Estado preservado da interrupção](late-experience-weighting-v4/before-recovery.json)

**Controles verificados.** Os oito hashes de coleta, o primeiro passo de Adam e as métricas dos 32 minibatches coincidiram com A1/A2. A1 reutilizou a fita existente. A2 forneceu o primeiro rollout recuperado desta sessão. Os pesos unitários preservaram pesos, Adam e RNG após os 32 passos. [A1](late-experience-weighting-v4/A1-unit-update.json) · [A2](late-experience-weighting-v4/A2-unit-update.json)

**Rollout misto.** A comparação em cópias usou a mesma ordem de minibatches e os mesmos valores de partida. A loss escalar inicial coincidiu com a fórmula independente. O gradiente pré-clipping do crítico coincidiu bit a bit no primeiro minibatch, com a mesma value loss e a mesma entropy loss. A composição por onda, domínio e indicadores de dano, XP e abate coincidiu com a coleta histórica de B2/42.

| Medida | PPO padrão | Ponderado |
| --- | ---: | ---: |
| Primeiro minibatch, norma do ator pré / pós-clipping | 0,76456 / 0,02127 | 0,90692 / 0,02522 |
| Primeiro minibatch, norma do crítico pré / pós-clipping | 17,96066 / 0,49955 | 17,96066 / 0,49936 |
| Fator mediano de clipping nos 32 minibatches | 0,08484 | 0,09229 |
| Deslocamento L2 do ator após 32 passos | 0,05202 | 0,06053 |
| Deslocamento L2 do crítico após 32 passos | 0,05854 | 0,05742 |

A distância L2 final entre as duas cópias foi 0,01845 no ator e 0,00165 no crítico. O primeiro minibatch confirma o efeito indireto do clipping global sobre o crítico. A amostra estabelece a aplicação da intervenção, com efeito comportamental ainda por avaliar. [Comparação completa, por camada e minibatch](late-experience-weighting-v4/mixed-update.json)

## Instrumentação dos braços

Cada linha de `updates.jsonl` inclui elegibilidade, pesos atribuídos por onda e domínio, episódios e workers que atingiram as etapas tardias, distribuição de vantagens, soma dos termos do ator antes e depois da ponderação, totais de experiência do rollout e resultados dos episódios concluídos. Os logs incluem normas pré e pós-clipping, fator global, KL, entropia, variância explicada, loss de valor e deslocamento dos pesos do ator e do crítico. Os manifestos mantêm janelas de experiência e as fronteiras completas de ambiente e RNG. A soma de termos ponderados pode ter cancelamento de sinais. Ela mede a contribuição à loss escalar, enquanto as normas registram o gradiente do minibatch inteiro.

## Avaliações e critérios prévios

Haverá 240 partidas novas e 320 partidas arquivadas da origem e dos controles. Cada braço novo recebe 40 partidas no rollout 128 e 80 no rollout 256. O painel principal usa 2101–2120 e o complementar 42001–42020, com ambos os modos e RNG de ação pareado por seed. O cenário nominal e a recompensa arquivada de avaliação permanecem em 487 s, 0,1 por segundo, 0,1 por XP, −2 por morte e o mesmo potencial de HP. As seeds finais 3001–3010 permanecem reservadas.

A comparação prioritária é C − A no rollout 256, em cada stream e modo do painel principal. O sinal favorável requer aumento de alcance de 300 e 315 s e de sobrevivência média **nos dois streams do modo**. Alcance de 360 s, P10, XP/min global e retorno médio devem ao menos se manter. As guardas exigem que mortes antes de 60 e 120 s e dano por minuto de exposição antes de 120 s não aumentem, com HP incondicional aos 60 e 120 s ao menos preservado. O painel complementar é apresentado separadamente. Partidas completas e desempenho nos marcos 0/128/256 entram no balanço. A incerteza usa IC95% por bootstrap pareado de seeds dentro de cada modo e painel. O agregado dá o mesmo peso aos dois streams. A unidade de repetição do treinamento continua sendo o stream.

O critério histórico é apresentado em paralelo. Entre 0→128 e 128→256, retorno médio, sobrevivência média e P10 devem se manter ou melhorar, e mortes antes de 120 s devem se manter ou cair. O retorno final deve superar a origem.

As novas avaliações registram XP/min e abates/min em 0–120, 120–300 e 300–487 s, atribuindo eventos ao início de cada decisão e usando segundos de exposição na faixa. As taxas tardias são condicionadas a haver exposição. A origem e A1/A2 têm XP e abates globais e dano por onda, com a decomposição ofensiva por faixa indisponível. A consolidação informa a cobertura e compara a evolução 128→256 dentro de C. O resultado da guarda ofensiva contra A permanece indeterminado com a bateria prevista. Nenhum combate arquivado será reexecutado para completar esse campo.

## Execução no Windows PowerShell 5.1

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$Experimento = Join-Path $PWD.Path 'runs\ppo-experiments\v4-late-experience-weighting-256'

& $Py -B -X utf8 -m scripts.run_ppo_late_weighting validate --hwinfo-csv $Sensor
```

Execute cada etapa a seguir separadamente, na ordem, após sucesso da etapa precedente.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_late_weighting train --hwinfo-csv $Sensor
```

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_late_weighting evaluate --hwinfo-csv $Sensor
```

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_late_weighting consolidate --hwinfo-csv $Sensor
```

Acompanhe em outro PowerShell lendo `Get-Content (Join-Path $Experimento 'training-status.json') -Raw` após definir `$Experimento` com o caminho acima. O estado de cada braço fica em `C1/monitor.json` e `C2/monitor.json`. Digite Ctrl+C no terminal da execução. Para retomar, use o mesmo comando. O executor restaura a última fronteira atômica, inclui RNG e cursores e pula braços concluídos e validados. Uma interrupção entre publicações pode deixar até oito rollouts da tentativa fora da última fronteira publicada e arquiva a cauda de log correspondente. `--restart-arm C1` ou `--restart-arm C2` é uma opção explícita para uma tentativa incompleta sem fronteira utilizável, após examinar a causa. O executor move a tentativa antiga e reinicia o braço desde a origem.

Os checkpoints são publicados em `C1/checkpoints/` e `C2/checkpoints/` a cada oito rollouts, além do 41. Os arquivos de métricas ficam em `C1/updates.jsonl` e `C2/updates.jsonl`. A avaliação usa quatro processos, publica em `evaluation/episodes/` e retoma por identidade e hash da partida. A consolidação grava `evaluation/summary.json`, `evaluation/REPORT.md` e `evaluation/learning-curves.png`. A origem e os controles são verificados novamente na preparação. O executor exige uma leitura atualizada do HWiNFO, para a 90 °C em uma leitura, a 85 °C sustentados por 30 s ou com perda de leitura recente, e mantém os locks compartilhados.

## Duração, armazenamento e reprodução

O diagnóstico preservou 13,2 MiB de JSON. A sessão que completou a coleta e o comparativo durou 104 s, com pico de 69,6 °C no HWiNFO. As medianas de três repetições sobre o mesmo buffer foram 2,014 s para a otimização padrão instrumentada, 1,964 s com a ponderação e sem os novos agregados da loss e 1,955 s com a ponderação e os agregados completos. As faixas se sobrepuseram. Essa bancada pequena indica custo incremental abaixo da variação de medição, com hashes de atualização iguais entre as duas execuções ponderadas. A coleta diagnóstica inclui verificações adicionais e quatro rollouts de densidades diferentes.

A1/A2 processaram aproximadamente 313 e 316 transições/s. Isso projeta 55,5 minutos para os dois braços no throughput histórico. Reserve **55 a 65 minutos para treino** e **20 a 30 minutos para avaliação** com quatro processos. A exposição adicional a ondas densas pode elevar o tempo. Os 68 checkpoints esperados e os logs e resumos devem ocupar cerca de **0,4 a 0,6 GiB**. O pré-voo exige 2 GiB livres para acomodar publicações e retomadas.

Para validar a infraestrutura e rehashar a coleta publicada, use `validate`. A verificação de A1 pode ser reproduzida sem simulação pelo comando abaixo, num destino novo.

```powershell
& $Py -B -X utf8 -m scripts.diagnose_ppo_late_weighting --archived-only --output 'reports/ppo-policy-diagnostics/late-weighting-a1-repro' --hwinfo-csv $Sensor
```

O modo de coleta limitada é `scripts.diagnose_ppo_late_weighting` sem `--archived-only`, em uma execução nova com orçamento autorizado. A coleta registrada neste relatório deve ser reaproveitada nas próximas validações. O comando de testes dirigidos utiliza fixtures curtas e cópias do modelo.

```powershell
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_late_weighting.py tests/test_ppo_progressive.py tests/test_ppo_clipping_experiment.py tests/test_ppo_learning_dynamics.py tests/test_ppo_update_equivalence.py
```

Os **45 testes dirigidos passaram em 35,61 s**. As verificações cobrem o limite exato de 300 s, os dois sinais da vantagem e as regiões de clipping, a ordem dos minibatches, a coleta com truncamento, a integridade dos estados, a publicação e retomada exatas em fixtures, a seleção das 240 partidas, o reaproveitamento incremental e a consolidação com dados ofensivos ausentes. O comando `validate` conferiu o plano, o HWiNFO a 56,6 °C, 250,6 GiB livres e as 320 partidas arquivadas. A execução manual dos braços e da bateria permanece pendente. [Plano congelado](../../runs/ppo-experiments/v4-late-experience-weighting-256/plan.json)
