
# PPO V4 · refinamento em 256 rollouts

## Protocolo congelado antes da execução

| Braço | Stream de coleta | Clipping L2 | Origem | Rollouts novos | Transições novas |
| --- | ---: | --- | ---: | ---: | ---: |
| A1 | 7123, RNG nativo | Global 0,5 | 15.368.704 | 256 | 524.288 |
| A2 | 7124, RNG Torch dedicado | Global 0,5 | 15.368.704 | 256 | 524.288 |
| B1 | 7123, RNG nativo | Ator 0,15 e crítico 0,5 | 15.368.704 | 256 | 524.288 |
| B2 | 7124, RNG Torch dedicado | Ator 0,15 e crítico 0,5 | 15.368.704 | 256 | 524.288 |

Cada braço parte de `g5-obstacles-v4-7m/checkpoints/step-15368704`. A origem tem 283.728 passos do Adam por parâmetro e 46.364 épocas PPO acumuladas. O carregamento conferiu pesos `b1ea65765105…` e Adam `a74f724b1e5a…`. O plano registra os hashes completos, o cenário, os cursores herdados, a configuração efetiva e a identificação do código e das dependências. A meta de cada braço é 15.892.992 transições acumuladas. [Executor](../../scripts/run_ppo_progressive.py)

O PPO efetivo utiliza oito ambientes de coleta em CPU, 2.048 transições por rollout, 256 decisões por ambiente, quatro épocas e minibatches de 256. O aprendizado preserva LR 0,000025, gamma 0,9998, GAE 0,95, entropia 0,01, clip PPO 0,2 e coeficiente de valor 0,5. O ambiente preserva Fidelity V2, V4 de 6.232 entradas, 487 s, recompensa de treino de 0,1/s, 0,2 por XP, penalidade de morte zero, potencial de HP e Domain Randomization do checkpoint. Todos os parâmetros são treináveis. O limite conjunto do tratamento é aproximadamente 0,5220. [Protocolo dos pilotos](../../reports/ppo-policy-diagnostics/INTERMEDIATE_CLIPPING.md)

| Rollout | Transições novas | Checkpoint acumulado |
| ---: | ---: | --- |
| 0 | 0 | `step-15368704` |
| 41 | 83.968 | `step-15452672` |
| 128 | 262.144 | `step-15630848` |
| 256 | 524.288 | `step-15892992` |

Cada braço publica 34 checkpoints, contando a origem, os múltiplos de oito e o marco 41. O executor roda A1, A2, B1 e B2 sequencialmente. A hipótese é de maior refinamento e menor regressão entre marcos com o clipping independente moderado. A arquitetura V4 e o clipping global permanecem referências.

## Continuidade e equivalência com os pilotos

Os quatro checkpoints antigos de 41 rollouts validam pesos, Adam, configuração, cursores de seeds e totais de Domain Randomization. Os ZIPs também guardam a última observação e os indicadores de início de episódio. Os diretórios contêm apenas `model.zip` e `manifest.json`. Eles não têm os estados vivos dos oito ambientes nem os RNGs de Python, NumPy, Torch e da coleta dedicada. Carregar os pilotos para continuar reiniciaria episódios e mudaria a trajetória. Os quatro braços novos começam na origem. [Treinamento dos pilotos](../../scripts/run_ppo_selective_experiment.py)

O primeiro rollout de cada braço precisa reproduzir as impressões digitais dos oito tensores registrados no piloto correspondente. Uma divergência nesse ponto encerra a execução antes do primeiro passo do Adam. No rollout 41, a publicação registra a conferência dos hashes de pesos e Adam, épocas, contadores, últimas observações, indicadores de início, cursores e Domain Randomization. Uma divergência nesse marco invalida o reaproveitamento das avaliações do braço. O braço pode atingir 256 com sua própria trajetória verificada. O executável não estima a continuidade dos estados vivos dos pilotos a partir desses registros.

As novas publicações incluem `continuation.pkl.zlib` no mesmo diretório atômico que o modelo e o manifesto. O anexo contém o ambiente de cada worker, RNGs do ambiente e do learner, RNG dedicado de coleta e estado das janelas de coleta. A retomada verifica o hash do anexo, a identidade do plano, a última observação recomposta, os cursores e o log de atualizações. O SB3 preserva a última observação e os indicadores de início no ZIP, e continua sem resetar os episódios. Use esses artefatos locais com a revisão e o ambiente Python do plano. [Publicação](../../src/vs_sim/research/checkpoint.py) · [Retomada](../../scripts/ppo_progressive_training.py)

Uma interrupção pode descartar até sete rollouts completos desde a última publicação, ou oito se o próximo checkpoint falhar antes de ficar visível. O estado coletado depois do marco fica fora da retomada e a cauda do log é arquivada em `updates-unpublished-*.jsonl`. Se um diretório de checkpoint ficou visível antes da atualização do monitor, o executor valida a publicação e reconcilia o monitor. Checkpoints já concluídos são carregados e validados antes de o executor pulá-los. Falhas de integridade, perda de leitura térmica e Ctrl+C encerram o comando atual.

## Avaliação

O painel principal usa 2101–2120 nos rollouts 128 e 256. O complementar usa 42001–42020 no 256. Ambos executam inferência determinística e estocástica, totalizando **480 partidas novas**. A mesma seed pareia o cenário e, no modo estocástico, o gerador das ações. A física é nominal. A recompensa de avaliação histórica mantém 0,1/s, 0,1 por XP, penalidade de morte 2 e o mesmo potencial de HP. As seeds finais 3001–3010 permanecem reservadas.

O plano pode incorporar 80 partidas históricas da origem e 80 por braço no rollout 41, condicionadas à verificação correspondente. As 480 partidas novas têm prioridade fixa. Nenhum déficit de equivalência dispara avaliações extras. As séries principais e complementares registram as lacunas dos arquivos antigos. O painel principal arquivado contém HP e dano por onda, mas não tem os contadores de bloqueio. O complementar arquivado contém os contadores de bloqueio, mas não tem as amostras de HP e dano por onda. Para as novas avaliações, o código inclui o observador de bloqueios validado e o marco de HP de 480 s. Um teste conferiu a preservação dos resultados do episódio após acrescentar um marco de HP. [Avaliador](../../scripts/ppo_progressive_evaluation.py)

A bateria usa quatro processos e publica um JSON por partida, com o hash do conteúdo e do plano. Ao repetir o comando, cada partida publicada é validada antes de ser reaproveitada. Jogos em execução no momento da parada podem precisar ser refeitos. A consolidação usa somente uma bateria concluída e validada.

## Critério de refinamento

O painel principal mede os intervalos origem → 128 e 128 → 256. O critério por braço exige retorno médio, sobrevivência média e P10 estáveis ou crescentes, mortes antes de 120 s estáveis ou decrescentes e ganho final positivo de retorno nos dois modos. A comparação principal mede o ganho de retorno de 128 a 256 de B menos o de A, em cada stream e no agregado. O complementar verifica o ganho no 256 frente à origem. Os marcos 41 equivalentes detalham o percurso e a retenção do melhor ganho intermediário. Todos os resultados por braço, painel e modo continuam visíveis.

Os IC95% usam 10.000 reamostragens pareadas de seeds dentro do painel e modo. Nos dois contrastes de treino, a mesma amostra de seeds é aplicada aos dois streams e o agregado dá o mesmo peso a cada par. Os intervalos descrevem a variação entre partidas dos checkpoints observados. Há duas repetições de treinamento. O relatório inclui queda máxima entre marcos, ganho final sobre a origem, fração do melhor ganho intermediário retida, métricas físicas e otimização por rollout.

## Comandos PowerShell 5.1

Execute este bloco no início da sessão. O destino padrão é `runs/ppo-experiments/v4-progressive-clipping-256` dentro do worktree.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$Saida = 'runs/ppo-experiments/v4-progressive-clipping-256'
```

Validação opcional, sem coleta nem avaliação.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_progressive validate --output $Saida
```

1. Treinamento sequencial.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_progressive train --output $Saida
```

2. Avaliação independente após o treinamento.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_progressive evaluate --output $Saida
```

3. Consolidação após a avaliação.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_progressive consolidate --output $Saida
```

Para acompanhar o treino em outra janela no mesmo worktree, consulte `Get-Content "$Saida/training-status.json" -Raw` e o `monitor.json` do braço. A saída do treinador apresenta ETA, throughput, progresso e temperatura. Interrompa com Ctrl+C e aguarde a saída dos processos. Repita o comando `train` para continuar do último marco íntegro ou o comando `evaluate` para completar partidas pendentes. Se um braço explicitamente incompleto perdeu a fronteira restaurável, `train --output $Saida --restart-arm B1` arquiva a tentativa em `$Saida/attempts` e parte novamente da origem. Substitua B1 pelo braço desejado. O reinício explícito é recusado para um braço que já publicou o alvo.

O CSV padrão é `reports/rl-parallel/thermal-training.csv` no checkout principal. A pré-verificação confirma uma leitura recente de `CPU (Tctl/Tdie)` e aguarda o próximo timestamp para confirmar que o log está avançando. O monitor usa vírgula, consulta a cada cinco segundos e mantém o corte a 90 °C, a 85 °C sustentados por 30 s ou por leitura indisponível ou desatualizada. A fila utiliza os locks compartilhados e exige 2 GiB livres para treinamento.

| Artefato | Caminho relativo a `$Saida` |
| --- | --- |
| Plano congelado | `plan.json` |
| Progresso coletivo | `training-status.json` |
| Progresso, atualizações e resultado de um braço | `A1/monitor.json`, `A1/updates.jsonl`, `A1/training.json` |
| Histórico e checkpoints do braço | `A1/checkpoint-publications.jsonl`, `A1/checkpoints/step-*/` |
| Verificações do primeiro rollout e minibatch | `A1/first-rollout.json`, `A1/first-minibatch.json` |
| Plano, progresso e partidas de avaliação | `evaluation/plan.json`, `evaluation/status.json`, `evaluation/episodes/` |
| Consolidação | `evaluation/REPORT.md`, `evaluation/summary.json`, `evaluation/learning-curves.png` |

## Estimativa

Os quatro pilotos de 83.968 transições levaram 276–307 s por braço, com 274–304 transições/s de parede. A extrapolação linear dos quatro para 256 rollouts resulta em **2h01**. Use **2h–2h45** como faixa de planejamento, considerando publicações, tempo térmico e variações de densidade. O painel anterior de 160 partidas com quatro workers registrou 4.886 s somados por episódio. O ponto estimado para 480 é 61 min. Reserve **50–80 min** para avaliações. São estimativas baseadas nos pilotos. A duração depende das trajetórias novas.

São 136 publicações com aproximadamente 3,59 MiB de modelo cada, cerca de 489 MiB só em ZIPs, além de manifestos, anexos e logs. Os logs dos pilotos extrapolam para cerca de 35 MiB. Planeje **0,6–1,5 GiB** para o conjunto. O tamanho dos estados vivos varia com a duração e a densidade das partidas. A pré-verificação encontrou cerca de 252 GiB livres.

## Validação preparatória

O carregamento somente leitura conferiu a origem, os quatro pilotos e as duas partições históricas. A validação dirigida teve **45 testes aprovados e 5 desmarcados em 26,41 s**. As fixtures descartáveis exercitam os dois regimes de clipping, retomada após interrupção com pesos, Adam e atualizações idênticos bit a bit, preservação da cauda do log, monitor atrasado, preservação de tentativas, restauração de dois workers, rejeição de anexos corrompidos, falha térmica, seleção e retomada de avaliações e consolidação de métricas e curvas. A CLI `validate` passou com um CSV descartável de timestamps sintéticos e uma leitura simulada de 55 °C. O teste confirmou a ausência de um diretório de produção criado pelo dry-run.

O CSV térmico local estava desatualizado desde 04/12/2026 às 03:57. O comando de validação recusou a leitura com `sensor_unavailable`. A carga real de oito workers e a bateria de 480 partidas ficam para a execução manual com HWiNFO atualizado. Os checkpoints e avaliações históricos permaneceram somente leitura. Os números de treinamento deste relatório são estimativas ou medições dos pilotos anteriores.
