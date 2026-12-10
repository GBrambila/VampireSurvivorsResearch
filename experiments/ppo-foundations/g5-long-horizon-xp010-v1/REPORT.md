# G5-long-horizon-xp010-v1

A etapa parte de `step-06038016`, com **6.038.016 transições acumuladas** e 249.856 da etapa de 487 s. Nas cinco seeds de desenvolvimento, esse checkpoint registrou sobrevivência mínima de 310,25 s, média de 380,83 s, XP médio de 351,8 e retorno médio de 52,67. Aos 6.787.584 passos, a etapa anterior registrou 395,31 s de sobrevivência média, 52,4 XP e retorno de 39,57. A fuga predominantemente diagonal observada pelo usuário motiva investigar se o incentivo adicional à coleta preserva a progressão.

## Transferência

A recompensa por XP bruto sobe de **0,05 para 0,10**. Permanecem sobrevivência de +0,10/s, morte de −2 e potencial de HP com gamma 0,9998. O cenário de 487 s é o objeto resolvido do manifesto de origem. A transferência verifica a igualdade do cenário, do encoder v3, da distribuição de seeds, do Domain Randomization e da configuração de PPO. O PPO usa oito ambientes, rollout agregado de 2.048, minibatch 256, quatro épocas, LR 0,00005, GAE 0,95 e entropia 0,01. [Configuração efetiva](../../../config/rl_ppo_487s_defensive_xp010_v1.json) · [Plano e hashes da origem](../../../reports/g5-long-horizon-xp010-v1/training-plan.json)

Ator, crítico, Adam, contadores e cursores são herdados. Os novos episódios começam conforme os cursores publicados. Para uma trajetória e valores de bootstrap fixos, a recompensa e o resíduo temporal aumentam em `0,05 × XP bruto` nas decisões com coleta, o que também altera as vantagens e os alvos de valor. Os valores e momentos do crítico começam com o estado do objetivo anterior. Acompanhe `value_loss` e `explained_variance` durante a adaptação.

A referência inicial é avaliada com XP 0,10 antes da primeira atualização. O acompanhamento mantém as cinco seeds de desenvolvimento, quatro workers de avaliação, checkpoints a cada 300 s ativos, avaliações a cada 600 s ativos e nos marcos configurados, além da avaliação final. O painel congelado usa o checkpoint de origem desta etapa e inclui os pontos de 6.287.872, 6.787.584 e 7.037.440. As seeds finais permanecem reservadas. Compare XP, HP e sobrevivência entre objetivos e use o retorno com a mesma fórmula dentro de cada etapa.

## Validação

- **Três testes direcionados passaram.** Os pré-voos validaram ambas as metas e o plano anterior de 487 s.
- O checkpoint inicial do smoke teve pesos de ator e crítico idênticos aos da origem, com SHA-256 `26d487663f5ea15dd3efd2392df47093cb93f8c5f7737e492bc6382b81ff3037`. O Adam inteiro manteve SHA-256 `c8656f22e45d70320d54cc9ad6a0ce65bee348569c9c255e2318a173b6366948` e 137.936 atualizações. O cursor global permaneceu em 2.779, com os oito cursores individuais iguais. Os hashes do manifesto e do modelo originais conferiram após o smoke.
- A avaliação inicial nas seeds 2001–2005 reproduziu 310,25 s de mínimo, 380,83 s de média, 351,8 XP e a distribuição de ações. O retorno médio foi **70,26** com XP 0,10, aumento de 17,59 para a mesma política. O modelo e o buffer usaram gamma 0,9998.
- Um rollout publicou `step-06040064` com 32 novos passos de Adam e um novo episódio iniciado por ambiente. A execução durou 167,8 s, incluindo as avaliações, e atingiu 83,8 °C no sensor Tctl/Tdie. O pré-voo de retomada encontrou esse checkpoint e calculou o saldo de outro rollout. Os artefatos estão em `runs/smoke-g5-xp010-20261201-161712/G5-long-horizon-xp010-v1` no worktree experimental.

## Operação em PowerShell

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$worktree = Join-Path $project 'runs\.worktrees\g5-long-horizon-xp010-v1'
$py = Join-Path $project '.venv\Scripts\python.exe'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
Set-Location $worktree
$env:PYTHONPATH = Join-Path $worktree 'src'
$env:PYTHONIOENCODING = 'utf-8'
$arm = 'G5-long-horizon-xp010-v1'
$run = Join-Path $worktree "runs\rl-g5-long-horizon-xp010-v1\$arm"
$queue = @('-B', '-m', 'scripts.run_contact_training', '--project', $project,
    '--plan', 'reports/g5-long-horizon-xp010-v1/training-plan.json', '--arm', $arm,
    '--hwinfo-csv', $csv)

& $py @queue --dry-run
# Parcial, 249.856 novas e 6.287.872 acumuladas
& $py @queue --until-new 249856 --execute
# Completo, 999.424 novas e 7.037.440 acumuladas
& $py @queue --execute
```

Escolha a meta desejada. O comando completo pode iniciar a run ou retomar o checkpoint mais recente publicado pela execução parcial. A fila usa o lock compartilhado e o monitoramento térmico estrito do G5. Para parar normalmente, pressione **Ctrl+C** uma vez e aguarde a publicação.

```powershell
Get-Content -Raw -LiteralPath (Join-Path $run 'monitor.json')
& $py -B -m vs_sim.viewer --follow $run --seed 2112
```

No visualizador, **B** acompanha o melhor checkpoint, **L** volta ao último e **R** reinicia a partida.
