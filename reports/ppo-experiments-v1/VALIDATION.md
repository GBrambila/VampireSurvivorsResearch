# Validação dos experimentos PPO declarativos

O worktree `runs/.worktrees/ppo-experiments-v1` parte de `cf69a23`, a revisão G5 com
cenário de 487 s e recompensa XP 0,10. A execução histórica com LR reduzido ocupava o
lock compartilhado no início da implementação e terminou com o orçamento de 6.498.816
transições antes dos testes. Seus arquivos e worktree foram preservados.

## Testes

Foram **91 testes aprovados em 168,12 s** com Python 3.12.6 e SB3 2.7.1.
As regressões de treino, publicação, paralelismo, G5 e randomização cobriram também
os caminhos históricos. Antes da implementação, oito desses testes selecionados
passaram no worktree de referência.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
& $python -B -m pytest -q -o addopts='' -p no:cacheprovider `
  tests/test_ppo_experiment.py tests/test_rl_training.py tests/test_rl_parallel.py `
  tests/test_rl_battery_g.py tests/test_rl_checkpoint_publication.py `
  tests/test_domain_randomization.py tests/test_g5_long_horizon.py
```

Os testes declarativos cobriram transferência com alteração só de learning rate,
reinicialização explícita do Adam, transferência do ator, XP e potencial com
novo gamma, mudança de rollout e de partição de seeds, Domain Randomization,
checkpoint inicial, painel, interrupção, retomada com o JSON editável alterado,
rejeição de configurações incompatíveis, lock global e bloqueio térmico. As
configurações do PyCharm foram verificadas por leitura dos XMLs e execução do
comando equivalente de validação no PowerShell.

## Checkpoint real

O dry-run de `config/ppo-next-experiment.json` validou `step-06248960` com
XP 0,10, gamma 0,9998, potencial de HP, encoder v3 e randomização herdados.
A única diferença na configuração efetiva foi LR de 0,00005 para 0,00001.
O orçamento é de 122 rollouts e 249.856 transições novas, com meta em
**6.498.816**. O marco alcançável herdado do avaliador e do painel é 6.287.872.
O manifesto de origem tinha SHA-256
`8a7f99854b5eebf770e447d99a26350d79be7c8bc972108b55094f1eff12b004` e o modelo,
`60c4e0e80bc6c8d386e3156b9ae4ece128c25b0a4351c38db1a46d78389553d1`.

Um smoke test descartável com a mesma origem e horizonte reduzido a 0,16 s
executou oito transições e dois passos do Adam em um ambiente. O checkpoint inicial
preservou os pesos, todos os dados do Adam fora do LR e o cursor 2.826. O final
chegou ao passo 6.248.968, com LR 0,00001 no Adam e gamma 0,9998 no buffer.
Foram publicadas avaliações e medições no painel real nos dois checkpoints.
A leitura térmica do smoke foi de 81,8 °C, com uma amostra durante a sessão de 3,52 s.
A validação de retomada leu o plano congelado depois de alterar o JSON descartável.
Os hashes dos arquivos de origem permaneceram iguais. Artefato local em
`runs/validation/ppo-json-smoke-a47ed009/runs/smoke`, relativo ao novo worktree.

A validação se limitou aos testes direcionados, ao dry-run integral e ao
smoke descartável. O orçamento de 249.856 transições está preparado para execução
manual.
