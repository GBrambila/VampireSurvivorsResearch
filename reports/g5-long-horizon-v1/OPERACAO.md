# Operação em PowerShell

Execute no worktree `research/g5-long-horizon-v1`. O interpretador é o Python 3.12 da venv principal e o `PYTHONPATH` aponta para a revisão experimental.

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$worktree = Join-Path $project 'runs\.worktrees\g5-long-horizon-v1'
$py = Join-Path $project '.venv\Scripts\python.exe'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
Set-Location $worktree
$env:PYTHONPATH = Join-Path $worktree 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$plan = 'reports/g5-long-horizon-v1/training-plan.json'
$arm = 'G5-long-horizon-v1'
$runs = Join-Path $worktree 'runs\rl-g5-long-horizon-v1'
$run = Join-Path $runs $arm
$source = Join-Path $project (Get-Content -Raw -LiteralPath $plan | ConvertFrom-Json).source
$queue = @('-B', '-m', 'scripts.run_contact_training', '--project', $project,
    '--plan', $plan, '--arm', $arm, '--hwinfo-csv', $csv)
```

## Conferência e execução manual

O pré-voo valida origem, cenário, painel, checkpoint de retomada quando existente e leitura recente do HWiNFO. O treino usa a coluna Tctl/Tdie em CSV com vírgula. A fila usa o lock compartilhado do projeto e protege as publicações. As condições de parada térmica são 90 °C em uma leitura recente ou 85 °C sustentados por 30 s. Perda de leitura na fila estrita encerra a sessão, preservando o último checkpoint publicado.

```powershell
& $py @queue --dry-run
```

Após validar o pré-voo, o mesmo comando de execução serve para iniciar ou retomar até a meta acumulada de 8.786.432. Para interromper normalmente, pressione **Ctrl+C** uma vez no console da fila e aguarde a publicação do rollout em curso. A retomada carrega `latest` e continua do cursor publicado.

```powershell
& $py @queue --execute
```

Para ampliar a etapa, informe a meta de novas transições contadas desde o G5-final. Por exemplo, 5.996.544 novas transições levam ao passo total 11.784.704. A fila arredonda a meta para baixo em rollouts completos.

```powershell
& $py @queue --until-new 5996544 --dry-run
& $py @queue --until-new 5996544 --execute
```

Após uma falha inesperada, verifique o log. O modo de recuperação valida o checkpoint publicado ou o plano inicial, se ainda estiver sem checkpoint.

```powershell
& $py @queue --recover-failed --dry-run
& $py @queue --recover-failed --execute
```

## Acompanhar e visualizar

```powershell
Get-Content -Raw -LiteralPath (Join-Path $run 'monitor.json')
Get-Content -LiteralPath (Join-Path $run 'ppo-stability.jsonl') -Tail 6
$log = Get-ChildItem -LiteralPath (Join-Path $runs "logs\$arm") -Filter '*.log' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $log.FullName -Tail 24 -Wait
```

O visualizador acompanha o último checkpoint publicado. **B** alterna para o melhor, **L** volta ao último e **R** reinicia com a mesma seed.

```powershell
& $py -B -m vs_sim.viewer --follow $run --seed 2112
```

## Avaliar e reproduzir a validação

A primeira chamada reproduz a referência congelada de G5-final em 487 s. A segunda avalia `latest`. Use `--which best` para avaliar o melhor checkpoint. Para repetir o recorte comum, acrescente `--horizon 315` antes de `--output` e escolha outro arquivo. Os resultados usam o mesmo desconto do shaping e as seeds independentes 2101–2120.

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$checks = @('--split', 'independent', '--inference', 'both', '--only-agent', '--jobs', '4',
    '--require-thermal', '--hwinfo-csv', $csv)
& $py -B -m vs_sim.research.evaluate --checkpoint $source @checks `
    --evaluation-config config/forest_rl_487s_v1.json `
    --evaluation-experiment config/rl_ppo_487s_defensive_v1.json `
    --output "reports/g5-long-horizon-v1/origem-487s-$stamp.json"
& $py -B -m vs_sim.research.evaluate --run $run --which latest @checks `
    --output "reports/g5-long-horizon-v1/latest-independente-$stamp.json"
```

As cargas com HP controlado são diagnósticas. O smoke PPO usa os oito ambientes e o mesmo perfil de 487 s com HP normal, em pasta separada. O segundo comando de smoke retoma o primeiro checkpoint atualizado.

```powershell
& $py -B -m scripts.validate_g5_long_horizon --require-thermal --hwinfo-csv $csv `
    --output "reports/g5-long-horizon-v1/validacao-$stamp"
& $py -B -m pytest -p no:cacheprovider tests/test_g5_long_horizon.py tests/test_rl_battery_g.py
$smoke = Join-Path $worktree "runs\g5-long-horizon-smoke-$stamp"
& $py @queue --output-root $smoke --until-new 2048 --execute
if ($LASTEXITCODE -eq 0) {
    & $py @queue --output-root $smoke --until-new 4096 --execute
}
```
