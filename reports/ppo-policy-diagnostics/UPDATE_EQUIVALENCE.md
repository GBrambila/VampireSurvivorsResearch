# Piloto de equivalência das atualizações PPO

O piloto implementa a [seção 2 da auditoria](AUDIT.md#2-integridade-das-atualizações-neurais) para `step-08464896` e `step-15368704` de `g5-obstacles-v4-7m`. O código de treinamento permanece na revisão de referência. A bateria independente ainda estava executando durante a implementação. Foram feitas leitura das interfaces e verificações estáticas. A execução do piloto, a suíte de testes e as medições por minibatch ficam para depois do encerramento da bateria.

## Protocolo

1. O coletor usa `WorkerSeeds.restore`, `training_env`, `VecCheckNan` e `TimedPPO.collect_rollouts`. Cada checkpoint fornece um único rollout de 256 decisões em oito workers, da política congelada, com o cenário e o Domain Randomization gravados. São novos episódios a partir dos cursores restaurados. Os ZIPs históricos não contêm os rollouts originais. Em cada lane, a captura confere a identidade do worker e do episódio, a ação aplicada e a continuidade entre o vetor retornado e a observação seguinte. [Coletor](../../scripts/diagnose_ppo_update_equivalence.py)
2. A validação compara observações, ações e início de episódio com o buffer. Recalcula a log-probabilidade da ação a partir dos logits e da normalização em `float64`. Recalcula os componentes de recompensa e o bootstrap a partir da observação terminal. Uma recorrência em `float64` verifica vantagens e retornos por worker. O limite absoluto é `2 × 10⁻⁶` para as verificações diretas e `10⁻⁴` para o GAE e os retornos, com `rtol=2 × 10⁻⁶`. O relatório grava o erro efetivamente observado. Um rollout curto pode não encontrar mortes, truncamentos ou melhorias. Uma fixture dirigida cobre esses casos com observações finais distintas das de reset. [Validação](../../scripts/diagnose_ppo_update_equivalence.py) · [Testes](../../tests/test_ppo_update_equivalence.py)
3. O mesmo buffer é entregue ao `PPO + RolloutBuffer` nativo e ao `TimedPPO + CpuRolloutBuffer`. Pesos, Adam por nome, schedules, configurações e contadores são confrontados antes de otimizar. Os estados de Python, NumPy e Torch CPU são restaurados para a segunda cópia. `get()` continua produzindo a ordem nativa do SB3. Os índices colhidos permitem conferir as quatro épocas e a correspondência dos 32 minibatches, sem dirigir o embaralhamento. A comparação usa hashes de tensores por etapa, com a primeira diferença, sua posição e erro absoluto quando calculável. Cobre logits da ação na coleta, log-probabilidades no treino, alvos, vantagens normalizadas, perdas, gradientes e estados após cada Adam. [Traçado da atualização](../../scripts/ppo_update_trace.py)
4. Após a atualização, o piloto avalia as seeds de desenvolvimento por 0,20 s em modo serial e no paralelismo do manifesto. Compara pesos, Adam, modo, RNG, buffer, cursores e contagens de DR antes e depois. Publica um checkpoint descartável pelo caminho do treinador, verifica o `latest` e compara pesos, Adam e saídas neurais com a carga nativa. Carrega a retomada com `_declared_model` e reconstrói os próximos cursores. Uma prova adicional reaplica o mesmo gradiente do último minibatch em memória às cópias carregada e contínua para conferir o próximo passo do Adam. Essa prova não coleta transições. A pasta do checkpoint descartável é removida ao final. [Publicação e retomada do piloto](../../scripts/diagnose_ppo_update_equivalence.py)

## Como ler os resultados

`updates.json` contém as normas globais e por ramo antes e depois do clipping, o fator aplicado e a participação quadrática do ator e do crítico na norma conjunta. Traz também o deslocamento L2, relativo e RMS dos pesos por ramo e camada. Nas duas matrizes de entrada global, separa as colunas legadas das 32 novas V4, incluindo RMS por coluna nova nos gradientes, pesos e dois momentos do Adam. A identificação semântica das colunas e máscaras fica em `global_columns`. A taxa de minibatches cortados refere-se ao clipping de gradiente. A `clip_fraction` nativa mede a razão de probabilidades do PPO.

Na migração inicial, as novas colunas têm momentos zero e compartilham o contador 175.856 da matriz antiga. Para momentos armazenados `m`, `v` e passo `t`, o Adam usa `m / (1 − β₁ᵗ)` e `v / (1 − β₂ᵗ)`. Com os mesmos momentos e `ε` desprezível, o multiplicador sobre `lr × m / √v` é `√(1 − β₂ᵗ) / (1 − β₁ᵗ)`. Com β₁ 0,9 e β₂ 0,999, comparar `t=175857` com `t=1` dá **3,1623×** no primeiro passo de uma coluna com momentos inicialmente zerados. Esse valor é analítico. Para as colunas que ainda começam sem momentos, o diagnóstico calcula também a razão usando `ε` e os momentos produzidos pelo gradiente observado. O resultado descreve um contrafactual que conserva os gradientes. Pela mesma regra matemática, o checkpoint posterior, que já acumulou momentos, não equivale a uma inicialização nova. [Cálculo e instrumentação](../../scripts/ppo_update_trace.py)

| Resultado possível | Interpretação |
| --- | --- |
| `equivalent` com hashes iguais nos 32 passos | A cópia em CPU conserva a atualização SB3 para o lote e o estado testados |
| Diferença isolada na referência independente em `float64` dentro da tolerância | Arredondamento esperado da referência frente à aritmética `float32` do SB3 |
| `diverged` com primeira diferença em `batch`, `forward`, `grad_pre`, `grad_post`, `weights_after` ou `adam_after` | Localiza a fronteira para investigação. Os índices, nomes, hashes e erros permitem reproduzir o minibatch antes de atribuir a causa |
| Falha no alinhamento, em um controle de integridade ou na carga | O teste registra a etapa atingida e a exceção. O resultado de PPO deve aguardar a localização da divergência |

A norma bruta, a participação do crítico e a escala de atualização das colunas novas permitem investigar hipóteses para as regressões. Uma atualização equivalente com este rollout demonstra fidelidade ao SB3 nas condições testadas. O piloto começa com episódios novos, cobre no máximo cerca de 17 s por worker antes de melhorias ou resets e carece da densidade das ondas tardias. A influência desses mecanismos sobre sobrevivência e refinamento progressivo exige evidência adicional.

## Execução após a bateria independente

Confirme o término da fila antes de executar o bloco. A verificação de processos abaixo detecta uma avaliação ou treino em curso no momento do comando. O CSV do HWiNFO deve estar ativo com a coluna `CPU (Tctl/Tdie) [°C]`. O piloto usa o monitor estrito existente, interrompe se perder a leitura recente e mantém 90 °C instantâneos ou 85 °C sustentados por 30 s. O lock é o mesmo utilizado pelo treinamento declarativo.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs/.worktrees/ppo-experiments-v1')
$Python = Join-Path $Projeto '.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$EmExecucao = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match 'vs_sim\.research\.(evaluate|train)|ppo_experiment\.py|scripts\.diagnose_ppo_update_equivalence' }
if ($EmExecucao) { throw 'Aguarde o término da bateria e dos processos de treinamento.' }

$Id = [guid]::NewGuid().ToString('N').Substring(0, 8)
& $Python -B -m pytest -q -p no:cacheprovider --basetemp "runs/.test-update-equivalence-$Id" `
    tests/test_ppo_update_equivalence.py `
    tests/test_rl_checkpoint_publication.py `
    tests/test_rl_battery_g.py::test_actual_sb3_gae_bootstraps_truncation_and_rollout_boundary_only `
    tests/test_g5_long_horizon.py::test_sb3_bootstraps_real_environment_truncation_with_final_observation
if ($LASTEXITCODE -ne 0) { throw 'A validação direcionada falhou.' }

$Saida = "reports/ppo-policy-diagnostics/update-equivalence-$Id"
& $Python -B -m scripts.diagnose_ppo_update_equivalence --project $Projeto --output $Saida `
    --hwinfo-csv (Join-Path $Projeto 'reports/rl-parallel/thermal-training.csv') --require-thermal
Get-Content (Join-Path $Saida 'results.json')
```

O script aceita `--checkpoint` repetido para outros artefatos V4 de runs declarativas com DR, metadados dos workers e espaço no orçamento original para um rollout. O verificador independente de recompensa atual cobre coeficiente de XP constante. Os defaults são os dois passos solicitados. Em cada pasta `step-*`, `rollout.npz` preserva os arrays brutos, `collection.json` registra erros máximos, hashes e composição nominal/variada, e `updates.json` registra todos os minibatches. `results.json` resume igualdade, primeira divergência, validações de retomada e avaliação, proteção térmica e preservação dos hashes de origem. Os dois tensores brutos somam aproximadamente 102 MB em disco, além dos JSONs e dos arquivos temporários.

## Estado da validação

- **Concluída por revisão estática**. Sintaxe Python conferida com `ast.parse`, inspeção das interfaces do SB3 2.7.1, configuração efetiva e origem dos checkpoints, e verificação do diff.
- **Aguardando execução**. Os testes dirigidos e o piloto com os dois checkpoints. Os JSONs de execução serão produzidos pelo comando acima. Ainda não há medidas pré-clipping por ramo nem resultado de equivalência para esses rollouts.
