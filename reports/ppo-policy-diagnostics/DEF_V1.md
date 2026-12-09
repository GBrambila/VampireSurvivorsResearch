# DEF-V1 — Primeiro especialista defensivo

`RewardWeights` oferecia potencial de HP. A penalização por dano foi implementada no wrapper exclusivo de DEF-V1, antes do `Monitor` do SB3. O termo é **−0,05 × HP perdido nos eventos de dano**, usando `hp_lost` já calculado pela simulação. Cura e upgrades, inclusive no mesmo passo, ficam fora desse cálculo. A recompensa base conserva XP 0,20, sobrevivência, morte e potencial de HP. O componente adicional fica registrado no retorno e no manifesto do braço. [Configuração](../../config/ppo-def-v1.json)

O braço herda pesos, Adam e cursores de `step-15368704` nas condições de A1, com stream 7123, oito ambientes, V4 e clipping global de 0,5. São 41 rollouts e 83.968 transições até `step-15452672`. O destino é `runs/ppo-experiments/v4-def-v1/DEF-V1`.

**Validação.** Cinco testes dirigidos confirmaram cálculo, cura, equivalência quando desativado e continuidade da fronteira com verificação do coeficiente. O `validate` real conferiu pesos, Adam, configuração de A1 e hashes, a 64,4 °C. Foi criado apenas o plano de treino. A avaliação futura usa a recompensa histórica comum, 40 partidas nas seeds 2101–2120, e as 40 partidas arquivadas de A1-41. `evaluation/summary.json` traz contrastes e IC95% pareados, incluindo P10. A guarda ofensiva exige ao menos 80% do XP/min e dos abates/min de A1 em cada modo.

## PowerShell

Com o HWiNFO ativo, execute as etapas separadamente. Para interromper, use `Ctrl+C`. Repetir `train` retoma a última publicação íntegra, e repetir `evaluate` reaproveita as partidas já publicadas.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
& $Py -B -X utf8 -m scripts.run_ppo_defensive validate --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_defensive train --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_defensive evaluate --hwinfo-csv $Sensor
```
