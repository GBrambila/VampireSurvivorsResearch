# Operação dos novos braços PPO

Execute os comandos a partir do worktree integrado. O plano vincula a origem pelos hashes do manifesto e do modelo. Cada braço registra os pesos e o Adam de origem, a versão do encoder e as transições herdadas. Os checkpoints são publicados após rollouts completos. Um episódio em curso recomeça com o próximo cursor ao retomar.

## Configuração e duração

Os braços herdam 2.789.888 transições de F-best, ator, crítico, Adam e os cursores de oito ambientes. Usam Contact Fidelity V1, encoder defensivo v3, DR de F, XP 0,5, gamma 0,999, GAE 0,95, entropia 0,01, clipping 0,2, minibatch 128 e quatro épocas. Os dois braços originais têm taxa de aprendizado de 0,0001. Há quatro processos de avaliação a cada 600 s de treino ativo e nos marcos do plano. Entre avaliações, publica-se um checkpoint a cada 300 s ativos. O limite por sessão é de 18 horas ativas.

| Braço | Rollout agregado | Passos por ambiente | Novas transições | Duração estimada |
|---|---:|---:|---:|---:|
| Longo | 512 | 64 | 5.999.616 | 5h57–7h35 |
| Experimental | 2.048 | 256 | 1.998.848 | 1h59–2h31 |
| Braços originais em sequência | | | 7.998.464 | 7h56–10h06 |
| Experimental com LR reduzido | 2.048 | 256 | 499.712 | |

A faixa usa **220–280 transições/s de parede** para planejamento, incluindo avaliações. F completo mediu 193,2 transições/s totais, e a mediana ativa dos seus intervalos a partir de 2M foi 249,0. A nova cadência de avaliação reduz pausas. O custo da física corrigida depende da densidade e do quanto a política progride. As taxas acima de 500 transições/s dos smokes cobrem apenas os primeiros 68 s de uma partida de coleta e servem à validação de curto prazo. Se a taxa ficar próxima de 193 transições/s, a fila cheia dura cerca de 11h30. Com as metas reduzidas de 3.997.696 e 999.424, a previsão a 220–280 transições/s é de 4h57–6h19. [Bancada e perfil por fase](../../../reports/rl-infrastructure-v2/PERFORMANCE_REPORT.md)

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
$env:PYTHONIOENCODING = 'utf-8'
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

## Braço contact-v3-rollout2048-lr005

O novo braço usa a configuração de `contact-v3-rollout2048` com LR constante de **0,00005**. A meta inicial é de **499.712 novas transições** (244 rollouts). A avaliação inicial e os três primeiros marcos ficam nos passos totais 2.789.888, 2.890.240, 3.039.744 e 3.289.600. Avaliações por tempo e publicações intermediárias seguem as mesmas cadências. O PPO grava `scheduled_learning_rate` e `optimizer_learning_rates` em `training_execution` no manifesto e em `ppo-stability.jsonl` a cada 16.384 novas transições por sessão. Os episódios individuais de treino aparecem no console e nos arquivos de `logs/contact-v3-rollout2048-lr005/`.

Após a preparação PowerShell e a conferência térmica acima, selecione o braço explicitamente. O comando de execução também retoma do último checkpoint publicado até a meta inicial. Para estender o treino, passe a nova meta acumulada com `--until-new`.

```powershell
$lrArm = 'contact-v3-rollout2048-lr005'
& $py @queue --arm $lrArm
& $py @queue --arm $lrArm --execute
# Extensão opcional após o primeiro orçamento
& $py @queue --arm $lrArm --until-new 999424 --execute
```

Quando os dois braços tiverem publicado o passo 3.289.600, execute a avaliação pareada abaixo. As três políticas recebem a mesma física corrigida com multiplicadores nominais e encoder v3. F-best entra com os pesos herdados. Cada política roda nas seeds 2101–2120 em ambos os modos. O modo estocástico usa um gerador de ações inicializado com a seed de cada episódio. A saída contém os episódios e as diferenças por seed e modo.

```powershell
$lrRun = Join-Path $out 'contact-v3-rollout2048-lr005'
$milestone = 'checkpoints\step-03289600'
$result = Join-Path $out ('contact-rollout2048-lr005-independent-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
& $py -B -m scripts.evaluate_contact_lr --project $project --f-best $source `
    --rollout (Join-Path $rollout $milestone) --lr005 (Join-Path $lrRun $milestone) `
    --require-thermal --hwinfo-csv $csv --output $result
```

### Validação do LR reduzido

O último checkpoint publicado de `contact-v3-rollout2048` foi o passo 3.680.768 (+890.880). O log registrou Ctrl+C e o monitor ficou em `evaluating`. A ausência de processos e os locks livres confirmaram a parada. Os hashes SHA-256 dos 41 arquivos auditados da run anterior, do seu log e do checkpoint F-best coincidiram antes e depois. O passo 3.289.600 do braço anterior está disponível.

Com Python 3.12.6 e SB3 2.7.1, o teste isolado usou F-best, oito ambientes e o CSV ativo do HWiNFO. A cadência do diagnóstico foi de um rollout no teste para observar as duas atualizações. O manifesto inicial preservou os pesos, os 68 estados do Adam e o cursor total de seeds 1.619. O schedule do SB3 e o grupo do Adam passaram a 0,00005. Os cinco episódios de desenvolvimento foram iguais aos do braço anterior, com média de 279,78 s. As ações também coincidiram em 160 observações de física corrigida nos modos determinístico e estocástico com o mesmo RNG.

| Novas transições | Checkpoint | Passo do Adam | Minibatches com LR 0,00005 | Sobrevida média de desenvolvimento |
|---:|---|---:|---:|---:|
| 0 | `step-02789888` | 87.184 | | 279,78 s |
| 2.048 | `step-02791936` | 87.248 | 64 | 199,64 s |
| 4.096, após retomada | `step-02793984` | 87.312 | 64 | 166,48 s |

A retomada carregou os pesos da primeira sessão e avançou o Adam em mais 64 minibatches. Os manifestos, o log do SB3 e os diagnósticos PPO confirmaram a taxa efetiva nas duas sessões. O teste de sensor ausente encerrou antes de criar a run. A suíte direcionada passou com 26 casos na base e 30 após a mudança. O avaliador foi exercitado com as três políticas iniciais em episódios de 0,2 s para verificar os dois modos e os três contrastes. A execução do orçamento de produção e o painel no marco de 499.712 ficam para a operação manual.
