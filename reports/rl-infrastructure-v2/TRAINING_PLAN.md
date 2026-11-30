# Operação dos novos braços PPO

Execute os comandos a partir do worktree integrado. O plano vincula a origem pelos hashes do manifesto e do modelo. Cada braço registra os pesos e o Adam de origem, a versão do encoder e as transições herdadas. Os checkpoints são publicados após rollouts completos. Um episódio em curso recomeça com o próximo cursor ao retomar.

## Configuração e duração

Os braços herdam 2.789.888 transições de F-best, ator, crítico, Adam e os cursores de oito ambientes. Ambos usam Contact Fidelity V1, encoder defensivo v3, DR de F, XP 0,5, gamma 0,999, GAE 0,95, entropia 0,01, clipping 0,2, minibatch 128, quatro épocas e taxa de aprendizado de 0,0001. Há quatro processos de avaliação a cada 600 s de treino ativo e nos marcos do plano. Entre avaliações, publica-se um checkpoint a cada 300 s ativos. O limite por sessão é de 18 horas ativas.

| Braço | Rollout agregado | Passos por ambiente | Novas transições | Duração estimada |
|---|---:|---:|---:|---:|
| Longo | 512 | 64 | 5.999.616 | 5h57–7h35 |
| Experimental | 2.048 | 256 | 1.998.848 | 1h59–2h31 |
| Ambos em sequência | | | 7.998.464 | 7h56–10h06 |

A faixa usa **220–280 transições/s de parede** para planejamento, incluindo avaliações. F completo mediu 193,2 transições/s totais, e a mediana ativa dos seus intervalos a partir de 2M foi 249,0. A nova cadência de avaliação reduz pausas. O custo da física corrigida depende da densidade e do quanto a política progride. As taxas acima de 500 transições/s dos smokes cobrem apenas os primeiros 68 s de uma partida de coleta e servem à validação de curto prazo. Se a taxa ficar próxima de 193 transições/s, a fila cheia dura cerca de 11h30. Com as metas reduzidas de 3.997.696 e 999.424, a previsão a 220–280 transições/s é de 4h57–6h19. [Bancada e perfil por fase](PERFORMANCE_REPORT.md)

## PowerShell

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$worktree = Join-Path $project 'runs\.worktrees\rl-infrastructure-v2'
$py = Join-Path $project '.venv\Scripts\python.exe'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
$fresh = Join-Path $project 'runs\rl-fresh-training'
$out = Join-Path $project 'runs\rl-infrastructure-v2'
$plan = 'reports/rl-infrastructure-v2/training-configurations.json'
Set-Location $worktree
$env:PYTHONPATH = Join-Path $worktree 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$queue = @('-B', '-m', 'scripts.run_contact_training', '--project', $project, '--plan', $plan, '--hwinfo-csv', $csv)
$spec = Get-Content -Raw -LiteralPath $plan | ConvertFrom-Json
$source = Join-Path $fresh $spec.source
$long = Join-Path $out $spec.arms.long.directory
$rollout = Join-Path $out $spec.arms.rollout.directory
```

## Conferência antes de iniciar

Os comandos abaixo verificam o CSV e leem os manifestos. A fila também verifica a temperatura antes de criar os workers, exige leitura recente durante o treino e compartilha o lock da fila A–F. Os limites são 90 °C em uma leitura recente ou 85 °C sustentados por 30 s. Um CSV ausente ou desatualizado encerra esta fila. Treinos históricos continuam com o monitor opcional por padrão.

```powershell
$before = (Get-Item -LiteralPath $csv).LastWriteTimeUtc
Start-Sleep -Seconds 6
if ((Get-Item -LiteralPath $csv).LastWriteTimeUtc -le $before) { throw 'O CSV do HWiNFO parou de atualizar.' }
& $py -B -m vs_sim.research.parallel_bench --checkpoint $source --n-envs 1 --check-thermal --require-thermal --hwinfo-csv $csv
if ($LASTEXITCODE -ne 0) { throw 'Sensor indisponível ou condição térmica atingida.' }
& $py @queue
```

Para um smoke de integração manual em caminho novo e separado, use um rollout de 512 transições e repita até 1.024. A avaliação inicial e final usa as cinco seeds e o horizonte de 315 s, portanto leva mais tempo que a atualização do PPO.

```powershell
$smoke = Join-Path $out ('smoke-' + [guid]::NewGuid().ToString('N'))
& $py @queue --arm long --output-root $smoke --until-new 512 --execute
if ($LASTEXITCODE -eq 0) { & $py @queue --arm long --output-root $smoke --until-new 1024 --execute }
```

## Início e retomada

Abra apenas uma fila. Os comandos de cada braço também servem para retomar até o mesmo alvo. Para ampliar o orçamento após uma conclusão, informe `--until-new` com a nova meta acumulada de transições desde a transferência. O plano arredonda a meta para baixo em múltiplos do rollout. Durante um limite térmico ou uma falha de sensor, o último checkpoint válido permanece como `latest`. O trecho desde esse checkpoint pode ser recolhido na próxima sessão.

```powershell
& $py @queue --arm long --execute
& $py @queue --arm rollout --execute
```

Para executar os dois em sequência com uma única fila, use o comando abaixo. A fila para quando um braço encerra por temperatura, perda de leitura, interrupção, limite de tempo, falha ou checkpoint incompatível.

```powershell
& $py @queue --arm long --arm rollout --execute
```

Para comparar primeiro no orçamento comum de 999.424 transições, use a meta comum explícita. Em uma janela curta, 3.997.696 no braço longo e 999.424 no experimental também são múltiplos comuns. Ao final de qualquer faixa, o mesmo comando com o alvo padrão amplia a run a partir do último checkpoint publicado.

```powershell
& $py @queue --arm long --arm rollout --until-new 999424 --execute
# Alternativa de orçamento em uma fila de dois comandos sucessivos
& $py @queue --arm long --until-new 3997696 --execute
if ($LASTEXITCODE -eq 0) { & $py @queue --arm rollout --until-new 999424 --execute }
```

Use **Ctrl+C** no console da fila para uma parada normal. Aguarde o fim do rollout e a publicação. Uma segunda sessão deve aguardar a liberação do lock. Se a run registrou `failed`, verifique o log e valide explicitamente uma única retomada. Quando houve interrupção térmica ou manual registrada, o comando normal basta.

```powershell
& $py @queue --arm rollout --recover-failed
& $py @queue --arm rollout --recover-failed --execute
```

## Acompanhamento e avaliação

O histórico de avaliações fica em `development.jsonl`. `checkpoint-publications.jsonl` guarda as publicações entre avaliações. O melhor checkpoint representa a maior recompensa média nas mesmas cinco seeds de desenvolvimento. Se `latest` for um checkpoint intermediário, o visualizador indica que a política ainda não foi avaliada.

```powershell
Get-Content -Raw -LiteralPath (Join-Path $long 'monitor.json')
$log = Get-ChildItem (Join-Path $out 'logs\long') -Filter '*.log' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $log.FullName -Tail 24 -Wait
```

```powershell
& $py -B -m vs_sim.viewer --follow $long --seed 2001
& $py -B -m vs_sim.viewer --run $long --seed 2001
```

No acompanhamento, **L** segue `latest`, **B** segue `best`, **R** reinicia e os colchetes percorrem a seleção histórica. A troca ocorre entre partidas. Para uma avaliação independente compare checkpoints de orçamento igual e explicite ambos os modos. As seeds finais 3001–3010 ficam reservadas para uma decisão posterior.

```powershell
$result = 'reports/rl-infrastructure-v2/long-best-independent.json'
& $py -B -m vs_sim.research.evaluate --run $long --which best --split independent --inference both --only-agent --require-thermal --hwinfo-csv $csv --output $result
```

Para avaliar um marco específico, troque `--run $long --which best` por `--checkpoint <pasta-publicada>`. Os ensaios independentes usam a física média calibrada mesmo quando o PPO usou Domain Randomization na coleta.
