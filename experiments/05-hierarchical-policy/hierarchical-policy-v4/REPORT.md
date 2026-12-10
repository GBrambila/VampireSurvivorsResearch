# Parte 5.1B — Piloto de complementaridade V4

Painel congelado com 24 seeds distintas e as cinco políticas aprovadas. Cada partição tem quatro estados por faixa temporal, quatro por contexto e oito estados nominais mais quatro variados. Os oito inícios precoces vêm de fitas verificadas. Os 16 restantes vêm do banco de treino do currículo. A verificação precoce usa seeds do teste arquivado. Foram excluídos os sufixos reservados e o holdout final. [Manifesto e hashes](../../../reports/ppo-policy-diagnostics/hierarchical-policy-v4/manifest.json) · [Protocolo aprovado](../HIERARCHICAL_POLICY_PRELIMINARY_V4.md)

O perigo usa folga publicada de até 0,40 u. A oportunidade usa gema detalhada com valor positivo a até 0,85 u. Conflito reúne os dois sinais. Os limiares foram fixados pela cobertura dos canais V4 antes das continuações. A oportunidade mede coleta potencial de XP, e os abates entram como desfecho. Nos estados tardios escolhidos, as oportunidades são variadas e os conflitos nominais. Esse recorte limita a análise separada do efeito de domínio.

## Execução e decisão

Cada política escolhe desde a primeira ação a partir de uma cópia física independente. O replay precoce confere a assinatura pré-ação arquivada. A restauração do banco confere payload, RNG físico e de upgrades, tensor e relógio. Para o banco, aplica-se a recompensa histórica comum sobre os incrementos da janela, com os acumuladores de origem preservados. `rollout_window` lê 1, 3 e 10 s da mesma continuação e preserva a duração das ações. [Executor](../../../scripts/diagnose_ppo_hierarchy.py)

O executor publica primeiro 60 janelas de desenvolvimento. A seleção usa o retorno aos 10 s para a referência fixa e prioriza as guardas de dano, mortes, HP e XP na escolha da dupla. A regra usa defesa em perigo, farm em oportunidade e escolhe um dos dois para conflito. `selection.json` vincula as escolhas ao desenvolvimento antes de qualquer janela de verificação ser lida ou executada.

As outras 60 janelas testam o critério de três vitórias em quatro por competência, os especialistas isolados e o ganho da regra frente à política fixa. A consolidação registra os contrastes individuais e IC95% pareados por seed, inclusive os oráculos retrospectivos restritos à dupla e às cinco políticas. Dano e XP medidos em 10 s e quatro exemplos por contexto dão evidência diagnóstica de precisão limitada. O valor da alternância durante uma partida exige outro teste.

## Validação executada

- **Três testes dirigidos passaram em 3,78 s.** Cobriram seleção e contraste pareado, ação inicial da própria política, retomada sem repetição e rejeição de um resultado alterado.
- Os 16 estados do banco passaram na restauração sem avançar a simulação. O smoke com proteção térmica ativa reproduziu a assinatura de `replay-416` e executou a Origem por 150 decisões, com os três marcos. Aos 10 s registrou −4 HP, 5 XP, nove abates e seis bloqueios em 120 comandos de movimento. [Smoke](../../../reports/ppo-policy-diagnostics/hierarchical-policy-v4/smoke.json)
- A bateria de 120 continuações fica para execução manual. O smoke tem registro próprio e fica fora da consolidação.

## PowerShell

Com o HWiNFO registrando leituras recentes, execute as etapas em ordem. Após uma interrupção, repita `run`. Cada janela é publicada atomicamente e conferida por hash antes do reaproveitamento.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
& $Py -B -X utf8 -m scripts.diagnose_ppo_hierarchy run --hwinfo-csv $Sensor
if ($LASTEXITCODE -eq 0) {
    & $Py -B -X utf8 -m scripts.diagnose_ppo_hierarchy consolidate --hwinfo-csv $Sensor
}
```

As publicações ficam em `windows/`. A consolidação grava `summary.json` nesta pasta do relatório. A operação `prepare` confere ou recupera o mesmo manifesto a partir dos arquivos existentes.
