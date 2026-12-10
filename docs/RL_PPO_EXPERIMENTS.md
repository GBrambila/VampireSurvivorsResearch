# Experimentos PPO por JSON

`scripts/ppo_experiment.py` é o ponto de entrada para validar, iniciar e retomar. Ele usa o
treinador, os ambientes, o avaliador de desenvolvimento, o lock de fila e o monitor térmico
já usados no projeto. Os comandos históricos continuam disponíveis para reproduzir seus
experimentos e executar as migrações específicas já existentes.

## Fluxo pelo PyCharm

1. Abra como projeto o checkout ou worktree que contém este guia e as configurações `.run/`.
   Selecione o ambiente do simulador com `.[rl]` como interpretador do módulo no PyCharm. [Configurações compartilhadas no PyCharm](https://www.jetbrains.com/help/pycharm/sharing-project-settings.html)
2. Os perfis compartilhados usam a [declaração histórica do G5](../config/ppo-next-experiment.json) por padrão.
   Para uma nova execução, salve uma declaração `config/<nome>.local.json` e informe `--config` nos perfis locais de validação e início.
3. Execute **Validar próximo experimento**. Confira as diferenças, a saída, a meta e o sensor.
4. Execute **Treinar próximo experimento**. O início registra a configuração e publica uma
   avaliação inicial com a recompensa de destino, antes da primeira otimização.
5. Use **Retomar treinamento** para retomar a última run registrada neste worktree. O arquivo
   editável pode ser substituído para preparar outra run enquanto essa estiver em execução.

O dry-run realiza leituras e valida os hashes e o modelo de origem. Ele informa
`thermal.ready` mesmo se o CSV estiver ausente ou desatualizado. O início e a retomada
exigem leitura válida e verificam o lock compartilhado em `runs/rl-fresh-training` na
raiz principal. O HWiNFO deve continuar registrando a temperatura. Os limites existentes
são 90 °C em uma leitura ou 85 °C sustentados por 30 segundos. A perda de leitura válida
interrompe a execução. O PowerShell aceita **Ctrl+C** para interromper entre rollouts.
Após uma interrupção forçada, a retomada usa o último checkpoint publicado e íntegro.

## Formato da declaração v1

| Chave | Valor |
| --- | --- |
| `format_version` | Inteiro `1`. |
| `name` | Identificador de até 100 caracteres, começando por letra ou número. Aceita letras ASCII, números, pontos, hífens e underscores. |
| `description`, `hypothesis` | Textos opcionais. |
| `output` | Diretório novo dentro de `runs/` do worktree atual. |
| `scenario`, `experiment` | No treino do zero, `scenario` aponta para um perfil e `experiment` aceita o caminho de um JSON-base ou o objeto completo. Na ramificação, `scenario` é opcional e só pode adicionar correções versionadas de fidelidade ao cenário de origem. |
| `source_checkpoint`, `transfer` | Use em ramificação. O caminho aponta diretamente para o diretório que contém `manifest.json` e `model.zip`. Declare uma das políticas da matriz abaixo. O cenário resolvido e o experimento são herdados. |
| `source_hashes` | Objeto opcional da ramificação com `manifest_sha256` e/ou `model_sha256` esperados. O leitor sempre valida os hashes internos do checkpoint. |
| `overrides` | Objeto opcional com as mesmas chaves de `experiment`. Objetos são mesclados por campo. Arrays são substituídos integralmente. |
| `operation` | Objeto opcional com `policy_panel` e `thermal`. |

`output`, `scenario`, `experiment` e `--config` usam caminhos relativos ao worktree.
`source_checkpoint`, `operation.policy_panel` e `operation.thermal.csv` usam caminhos
relativos à raiz principal, inclusive quando a execução ocorre em um worktree. Também
aceitam caminhos absolutos no simulador. Use barras `/` no JSON para evitar escapes do
Windows. A raiz compartilhada é descoberta pelo Git.

### Campos de `experiment` e de `overrides`

| Objeto | Campos aceitos |
| --- | --- |
| `ppo` | `policy_seed`, `learning_rate`, `gamma`, `gae_lambda`, `entropy_coefficient`, `batch_size`, `epochs`, `rollout_steps`, `n_envs`, `transitions`, `wall_seconds`, `checkpoint_rollouts`, `architecture`, `hidden_layers`. |
| `environment` | `horizon_s`, `action_ticks`, `upgrades`, `observation`, `reward`, `defense_metrics`, `defense_hp_marks_s`. |
| `environment.reward` | `survival_per_second`, `raw_xp`, `death_penalty`, `xp_by_level`, `hp_potential_v1_gamma`. `xp_by_level` aceita pares `[nível inicial, coeficiente]` existentes. `[]` usa XP constante. `null` no campo de potencial desabilita o shaping. Um potencial habilitado exige o mesmo gamma no PPO. |
| `environment.observation` | `common_limit`, `property_limit`, `detail_radius`. |
| `seeds` | `train_start`, `train_count`, `development`, `evaluation`. Os dois últimos são arrays de inteiros. |
| `domain_randomization` | `seed`, `original_probability`, `speed_range`, `radius_range` e `version` opcional, igual a 1. Use `null` para desabilitar. |
| Campos na raiz do experimento | `encoder_version`, `evaluation_interval_seconds`, `evaluation_workers`, `evaluation_timesteps`, `save_interval_seconds`, `stability_every_rollouts`, `training_window_transitions`, `panel_timesteps`. |

- As arquiteturas existentes são `mlp`, `deep_sets`, `deep_sets_contextual` e
  `deep_sets_contextual_geometry`. `hidden_layers` configura a MLP. As Deep Sets mantêm
  suas torres fixas. O encoder acompanha a arquitetura e a versão solicitada.
- `rollout_steps` é o total agregado. `n_envs` e `batch_size` devem dividir esse total.
  `transitions` é o orçamento **novo** e deve ser múltiplo exato do rollout.
  `wall_seconds` limita o tempo ativo por sessão, incluindo nova sessão após uma retomada.
- `evaluation_interval_seconds` precisa ser positivo. `evaluation_workers` aceita de 1 a 4.
  A frequência de checkpoints é `save_interval_seconds`. Se este campo for `null`,
  usa-se `ppo.checkpoint_rollouts`. O monitor avalia no início e no final de cada etapa.
  O best usa retorno médio de desenvolvimento dentro da própria run.
- `evaluation_timesteps` e `panel_timesteps` são passos **acumulados absolutos**. As
  listas herdadas permanecem iguais. O dry-run mostra os marcos que serão alcançados e
  rejeita marcos incompatíveis com o rollout. O painel pode publicar no próprio passo inicial.
  Para agendar em outro orçamento, informe a lista desejada em `overrides`.
- `stability_every_rollouts` controla a amostragem periódica. Zero desabilita essa cadência.
  O diagnóstico também amostra os dois primeiros rollouts da etapa e os marcos do painel.
  `training_window_transitions` deve ser zero ou um múltiplo do rollout. O painel arquivado
  exige janela ativa, V2-G de 6.200 entradas e `operation.policy_panel` com o diretório
  de `dataset-metadata.json` e dos dois arquivos NPZ. A referência é a política inicial
  publicada **na própria ramificação**, inclusive após uma retomada.
- `operation.thermal` aceita `csv`, `column`, `separator` e `time_format`. O padrão é
  `reports/rl-parallel/thermal-training.csv`, `CPU (Tctl/Tdie) [°C]`, vírgula e
  `%d.%m.%Y %H:%M:%S.%f`. A ramificação herda as opções operacionais registradas pela
  origem declarativa. Campos operacionais ausentes em checkpoints históricos usam
  o padrão térmico. A proteção estrita é obrigatória.

## Compatibilidade da transferência

| `transfer` | Ator | Crítico | Adam |
| --- | --- | --- | --- |
| `preserve` | Pesos preservados | Pesos preservados | Grupos, momentos e passos preservados. Aplica a nova taxa nos grupos e no schedule do PPO. |
| `reset_optimizer` | Pesos preservados | Pesos preservados | Estado novo, com a taxa de destino. |
| `actor_only` | Encoders do ator e cabeça de ações preservados | Inicialização com a seed de destino | Estado novo, com a taxa de destino. |

As três políticas mantêm o contador de transições, o total histórico de épocas do
PPO e os cursores de cenário. A retomada de qualquer uma delas restaura o último
Adam publicado da própria run. Os contadores de Adam de uma reinicialização
começam do zero. O manifesto informa os contadores da origem e os iniciais da etapa.

- As transferências exigem a mesma arquitetura, camadas, semântica do encoder, duração
  das ações, observação e política de melhorias. Para mudar um contrato neural, use
  a migração específica existente ou treine do zero. O treino novo pode escolher entre
  os cenários e arquiteturas já implementados. A ramificação herda o cenário resolvido,
  com horizonte configurável até a duração disponível. Um `scenario` explícito pode
  acrescentar as correções em `fidelity_profile`, como
  [Whip V1](../config/forest_rl_487s_whip_v1.json). O hash do restante do cenário deve
  coincidir com o cenário de origem. O manifesto registra o hash de origem e as
  adições em `experiment_run.scenario_transfer`. A avaliação inicial usa o novo cenário.
- O encoder v4 acrescenta distâncias de obstáculos ao encoder defensivo v3.
  Publique uma cópia com `vs_sim.research.obstacle_migration` e use essa cópia como
  origem da ramificação. O cenário V2 pode ser selecionado explicitamente.
  [Comandos e validação](../reports/obstacle-encoder-v4/REPORT.md#comandos)
- O intervalo de seeds de treinamento é mantido na ramificação para preservar os
  cursores. Ao mudar `n_envs`, a partição é reconstruída com o histórico de consumo.
  Isso altera os segmentos temporais usados pelo GAE. O desenvolvimento pode mudar.
  As seeds finais da origem continuam reservadas e o histórico conhecido de
  desenvolvimento fica fora da avaliação final.
- Recompensa, gamma, horizonte e Domain Randomization podem mudar. Essas alterações
  são registradas como mudanças dos alvos de valor ou da distribuição do crítico.
  Preserve ou reinicialize seus parâmetros seguindo a política escolhida.
  A mesma validação de desconto alcança o buffer de rollout. Os totais de Domain
  Randomization da nova etapa contabilizam apenas suas novas transições e resets.
- A retomada usa `experiment-run.json` e o `latest` publicado, mesmo se a declaração
  editável tiver mudado. Cenário, configuração efetiva, contrato e hashes da origem
  ficam no plano congelado. Checkpoints e relatórios retratam a política de
  transferência, hashes dos pesos e do Adam e contadores herdados e novos.
  Para mudar os parâmetros ou aumentar um orçamento já registrado, crie uma ramificação
  com saída nova. Se a run foi interrompida antes da primeira publicação, o plano
  permite repetir sua inicialização. Um checkpoint publicado inconsistente impede a
  retomada. Episódios em andamento são reiniciados com os cursores registrados.

## Exemplos e PowerShell

O [exemplo versionado](../config/ppo-next-experiment.json) herda `step-06248960` com
XP 0,10 e usa `transfer: "preserve"` com learning rate 0,00001. Para iniciar do zero,
salve este exemplo em `config/mlp-315s.local.json`.

```json
{
  "format_version": 1,
  "name": "mlp-315s",
  "output": "runs/ppo-experiments/mlp-315s",
  "scenario": "config/forest_rl_315s.json",
  "experiment": "config/rl_ppo_315s_xp050.json",
  "overrides": {
    "ppo": { "transitions": 499712, "n_envs": 4 },
    "save_interval_seconds": 300
  }
}
```

Para ramificar um experimento alterando o XP, configure `source_checkpoint`, um novo
`output` e uma política explícita. Acrescente
`"environment": { "reward": { "raw_xp": 0.10 } }` dentro de `overrides`.
Para alterar gamma com shaping ativo, inclua os dois campos
`ppo.gamma` e `environment.reward.hp_potential_v1_gamma` com o mesmo valor.
Confira o dry-run antes de iniciar. Compare retornos brutos somente entre execuções
com a mesma recompensa e protocolo de avaliação.

Execute na raiz do checkout selecionado, com o [ambiente PPO](installation.md) criado nesse checkout.

```powershell
$python = '.\.venv\Scripts\python.exe'
$config = 'config/mlp-315s.local.json'
& $python -B scripts/ppo_experiment.py validate --config $config
& $python -B scripts/ppo_experiment.py start --config $config
& $python -B scripts/ppo_experiment.py resume

# Para inspecionar ou retomar uma run específica
$run = 'runs/ppo-experiments/mlp-315s'
& $python -B scripts/ppo_experiment.py resume --run $run --dry-run
& $python -B scripts/ppo_experiment.py resume --run $run

# Para monitorar ou visualizar em outra janela
Get-Content (Join-Path $run 'monitor.json') -Raw -Encoding UTF8
Get-Content (Join-Path $run 'development.jsonl') -Tail 1 -Wait -Encoding UTF8
# Instale .[viewer,rl] neste ambiente para visualizar o checkpoint
& $python -B -m vs_sim.viewer --follow $run --seed 2112
```

`validate` e `start` também aceitam `--config caminho.json`. Para acompanhar o
último checkpoint no visualizador, use **L**. Use **B** para o melhor checkpoint.
Os protocolos de avaliação independente continuam disponíveis no avaliador existente.

As ramificações e retomadas carregam apenas checkpoints locais confiáveis. O formato
SB3 contém objetos serializados em Python. A continuidade dos contadores e seeds
permite reprodução operacional, com a limitação de que não se restaura um episódio
nem um rollout parcialmente coletado.
