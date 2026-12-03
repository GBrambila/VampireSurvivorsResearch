# Piloto de equivalência das atualizações PPO

O piloto da [seção 2 da auditoria](AUDIT.md#2-integridade-das-atualizações-neurais) compara `TimedPPO + CpuRolloutBuffer` com `PPO + RolloutBuffer` do SB3 2.7.1 para `step-08464896` e `step-15368704` de `g5-obstacles-v4-7m`. A execução foi feita após o fim da bateria independente, com HWiNFO estrito e lock compartilhado.

## Falha de publicação e recuperação

Na primeira execução, `publish_copy()` salvou o checkpoint descartável, criou um `RunJournal` novo e chamou `record_checkpoint()`. O estado inicial do journal contém `format_version`, `latest`, `best` e `recent`. O registro avança `latest`, e o campo obrigatório `status` ainda faltava quando `read_status()` validou o arquivo. A falha ocorreu depois da coleta, da comparação com o SB3 e da avaliação isolada. Os arquivos parciais da coleta e das atualizações foram preservados. [Resultado inicial](update-equivalence-9e92f172/results.json) · [Contrato do monitor](../../src/vs_sim/research/monitoring.py)

O piloto agora inicializa o journal com `set_status("starting")` antes de salvar, como no treinador. Em seguida, publica o checkpoint pelo mesmo mecanismo atômico, atualiza `latest` e lê o resultado pelos validadores oficiais. Cada etapa concluída atualiza `results.json` atomicamente com os artefatos e resultados disponíveis. Uma falha posterior conserva esses dados e identifica a etapa interrompida. [Implementação](../../scripts/diagnose_ppo_update_equivalence.py) · [Regressões](../../tests/test_ppo_update_equivalence.py)

## Protocolo

1. O coletor usa `WorkerSeeds.restore`, `training_env`, `VecCheckNan` e `TimedPPO.collect_rollouts`. Cada checkpoint fornece um rollout de 256 decisões em oito workers, da política congelada, com o cenário e o Domain Randomization gravados. A captura confere a identidade do worker e do episódio, a ação aplicada e a continuidade entre o vetor retornado e a observação seguinte. Para recuperar `08464896`, o mesmo coletor recebeu as transições congeladas por um ambiente de replay em memória, conferindo cada ação reamostrada, os arrays do buffer e os rastros dos 32 passos arquivados. O replay verifica os hashes de origem, a versão das dependências e os 24 arrays. A opção aceita o arquivo quando há um único episódio sem término por worker. [Coletor e replay](../../scripts/diagnose_ppo_update_equivalence.py)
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
$Coleta = 'reports/ppo-policy-diagnostics/update-equivalence-9e92f172/step-08464896'
& $Python -B -m scripts.diagnose_ppo_update_equivalence --project $Projeto --output $Saida `
    --hwinfo-csv (Join-Path $Projeto 'reports/rl-parallel/thermal-training.csv') --require-thermal `
    --reuse-rollout $Coleta
Get-Content (Join-Path $Saida 'results.json')
```

O script aceita `--checkpoint` repetido para outros artefatos V4 de runs declarativas com DR, metadados dos workers e espaço no orçamento original para um rollout. O verificador independente de recompensa atual cobre coeficiente de XP constante. Os defaults são os dois passos solicitados. Em cada pasta `step-*`, `rollout.npz` preserva os arrays brutos, `collection.json` registra erros máximos, hashes e composição nominal/variada, e `updates.json` registra todos os minibatches. `results.json` resume igualdade, primeira divergência, validações de retomada e avaliação, proteção térmica e preservação dos hashes de origem. Os dois tensores brutos somam aproximadamente 102 MB em disco, além dos JSONs e dos arquivos temporários.

## Resultado dos dois checkpoints

Os **32 passos do Adam por checkpoint** foram idênticos aos do SB3 2.7.1. Coincidiram a ordem dos minibatches, as saídas, as perdas, os gradientes, os pesos, o Adam por parâmetro e os estados finais de RNG. A retomada restaurou pesos, Adam, learning rate de `2,5 × 10⁻⁵` e cursores. O passo adicional com gradiente congelado coincidiu nas cópias contínua e retomada. As avaliações curtas seriais e com quatro processos preservaram o estado de treino. [Resultado consolidado](update-equivalence-validated-20261203/results.json)

| Métrica | 08464896 | 15368704 |
| --- | ---: | ---: |
| Passos do Adam antes → depois | 175.856 → 175.888 | 283.728 → 283.760 |
| Transições nominais / variadas | 1.280 / 768 | 1.024 / 1.024 |
| Erro absoluto máximo em log-probabilidade | 4,33 × 10⁻⁷ | 4,24 × 10⁻⁷ |
| Erro absoluto máximo na recompensa do buffer | 7,23 × 10⁻⁹ | 7,43 × 10⁻⁹ |
| Erro absoluto máximo no GAE | 6,03 × 10⁻⁵ | 5,00 × 10⁻⁵ |
| Norma global pré-clipping, mín. / mediana / máx. | 0,5142 / 0,7679 / 1,0219 | 0,5718 / 0,8780 / 1,9893 |
| Norma global pós-clipping, mediana | 0,49999948 | 0,49999960 |
| Clipping, minibatches / fator mediano | 32 de 32 / 0,6512 | 32 de 32 / 0,5695 |
| Norma mediana do ator antes → depois | 0,6703 → 0,4332 | 0,6444 → 0,3648 |
| Norma mediana do crítico antes → depois | 0,3515 → 0,2495 | 0,5757 → 0,3420 |
| Fração quadrática média do ator / minibatches dominantes | 76,04% / 30 de 32 | 55,24% / 19 de 32 |
| Deslocamento relativo L2 mediano, ator / crítico | 0,0215% / 0,0081% | 0,0182% / 0,0085% |
| Razão do RMS mediano de atualização V4/legado, ator / crítico | 2,54× / 8,52× | 1,09× / 0,81× |
| KL aproximada / fração de razões PPO cortadas | 0,00618 / 4,52% | 0,00659 / 3,52% |

As camadas de decisão do ator tiveram as maiores mudanças relativas medianas nos dois lotes. Nas matrizes globais, o RMS dos gradientes V4 ficou próximo ao legado. A razão V4/legado da mediana do RMS de `exp_avg_sq` passou de 16,3% para 92,1% no ator e de 0,18% para 91,3% no crítico. No primeiro minibatch de `08464896`, a correção de viés com `ε = 10⁻⁵` e os momentos produzidos pelos gradientes observados deu deslocamento previsto de 1,82× no ator e 2,41× no crítico frente ao cálculo com contador 1. No checkpoint tardio, as colunas V4 já tinham momentos acumulados. [Atualizações iniciais](update-equivalence-validated-20261203/step-08464896/updates.json) · [Atualizações tardias](update-equivalence-validated-20261203/step-15368704/updates.json)

O teto de 0,5 explica a norma pós-clipping praticamente constante nesses dois lotes. O lote tardio requereu redução maior do gradiente e teve participação mais equilibrada do crítico. Os lotes vieram de episódios novos, têm composição de DR diferente e não registraram mortes ou truncamentos. A validação de bootstrap de truncamento foi feita nos testes dirigidos. A equivalência observada valida o caminho de atualização sob essas condições. A relação das medidas de clipping e do Adam com as regressões de desempenho permanece em aberto. [Coleta recuperada](update-equivalence-9e92f172/step-08464896/collection.json) · [Coleta nova](update-equivalence-validated-20261203/step-15368704/collection.json)

Foram **12 testes dirigidos aprovados**. O novo teste de integração reproduziu a mesma exceção ao omitir, em memória, o chamado inicial de `set_status`. Outro teste confirmou que o resumo preserva as atualizações e a avaliação já concluídas quando a publicação falha. A execução dos dois checkpoints levou cerca de 107 s, com média de 58,09 °C e pico de 63,8 °C em 54 amostras. Os hashes dos dois checkpoints de origem e dos três arquivos parciais recuperados permaneceram iguais. [Teste de integração](../../tests/test_ppo_update_equivalence.py) · [Integridade e temperatura](update-equivalence-validated-20261203/results.json)
