# Coleta PPO em vários processos de CPU

O treinador aceita `--n-envs 1`, `2`, `4` ou `8`. Quatro ambientes com monitoramento térmico são a configuração inicial recomendada para este Ryzen 5 5600. Os perfis existentes usam um ambiente na ausência de uma seleção. O processo principal mantém a política, o buffer, as atualizações PPO e a publicação de checkpoints. Cada subprocesso recebe ações e executa seu próprio simulador via `SubprocVecEnv` com `spawn`. Avaliação de desenvolvimento e visualização usam um simulador por episódio.

## Rollout e retomada

`ppo.rollout_steps` conta as transições **totais** por atualização. O SB3 recebe `n_steps = rollout_steps / n_envs`. O treino regular usa **512 transições**, minibatch de 128, quatro épocas, `gamma=0.995` e `gae_lambda=0.95` no perfil de 315 s.

| Ambientes | Passos por ambiente com total de 512 | Tempo simulado por trecho a 15 Hz |
|---:|---:|---:|
| 1 | 512 | 34,13 s |
| 2 | 256 | 17,07 s |
| 4 | 128 | 8,53 s |
| 8 | 64 | 4,27 s |

O GAE é calculado por trajetória. Com quatro ambientes, a coleta traz quatro sequências mais curtas para cada atualização e usa o valor estimado pelo crítico na borda de cada sequência. Os términos de episódio continuam delimitando a propagação entre estados. A ordem das amostras, as trajetórias e a sequência de ações estocásticas mudam com a quantidade de ambientes. Os benchmarks medem velocidade. Para comparar a qualidade das políticas, use o mesmo orçamento e as mesmas seeds de desenvolvimento.

O conjunto de treino é distribuído em partições disjuntas. A partir da origem documentada, a partição do ambiente de índice `i` visita as posições `i, i + N, i + 2N, …` na ordem das seeds, com retorno ao início de sua partição. O avanço do cursor depende dos resets daquele ambiente, inclusive o reset que iniciou um episódio ainda em andamento no checkpoint. O manifesto registra a origem, os cursores de cada ambiente e o contador acumulado `training_seed_cursor`.

Por padrão, a retomada usa a quantidade de ambientes do checkpoint e cada worker segue da sua próxima seed. Passe `--n-envs` para alterar o paralelismo, inclusive na mesma pasta de uma run acompanhada. Nesse caso, o ponto de partida deve ser o checkpoint mais recente publicado. O treinador restaura os pesos e o Adam, mantém a contagem acumulada de transições e recria o buffer com o mesmo total de amostras. Os workers iniciam episódios novos em qualquer retomada. A mudança altera a duração e a organização dos trechos usados no GAE e a ordem das ações amostradas. A trajetória de aprendizado pode divergir.

Ao trocar a quantidade de ambientes, o treinador reconstrói os usos por seed a partir dos cursores individuais e divide a ordem entre os novos workers, dando prioridade às seeds menos usadas. Cada worker volta ao início da própria partição quando a esgota. `training_seed_cursor` continua contando todos os episódios iniciados. `training_execution.seed_partition_history` guarda os cursores das partições anteriores para reproduzir a distribuição em novas retomadas. Checkpoints antigos com apenas o contador global seguem a ordem serial. Em checkpoints antigos já reparticionados, os usos anteriores à primeira origem registrada são estimados pela ordem serial, pois os cursores dessas etapas não foram gravados.

Os manifestos e relatórios da sessão que muda o paralelismo registram `parallelism_change` com o passo da mudança, a quantidade de ambientes e `n_steps` antes e depois. A opção independente `--learning-rate` continua exigindo a mesma quantidade de ambientes do checkpoint.

O comando limita NumPy e bibliotecas numéricas a uma thread via variáveis locais ao processo. O PyTorch usa uma thread intraop e uma interop no treinador pela CLI e em cada filho. A seção `training_execution` do manifesto registra o arranjo de coleta, `n_steps`, o minibatch, as épocas, as threads de PyTorch e os cursores. No treino acompanhado, Ctrl+C solicita parada entre rollouts, após a otimização do lote em andamento. Os processos do próprio treino são fechados ao sair.

## Monitoramento térmico

O treino, a retomada e a bancada procuram automaticamente `reports/rl-parallel/thermal-training.csv`. Para usar o monitor, aponte o registro de sensores do HWiNFO para esse caminho e inclua **CPU (Tctl/Tdie)** em °C. Os logs desta máquina usam **vírgula** entre campos e ponto decimal. Outra fonte pode ser indicada com `--hwinfo-csv CAMINHO` ou `--thermal-sample CAMINHO`. A opção `--no-thermal-monitor` desativa a consulta. [Registro de sensores no HWiNFO](https://hwinfo.com/forum/threads/is-it-possible-to-log-the-values-of-a-given-item-over-a-period-of-time-and-then-export-them-into-a-graph.7693/)

O monitor consulta o sensor **a cada 5 s**. A primeira consulta busca a última linha completa perto do fim do CSV. As demais reaproveitam a posição de leitura. A sessão para se a leitura atual atingir **90 °C**, ou se a sequência a **85 °C ou mais** alcançar **30 s consecutivos**. Uma leitura abaixo de 85 °C ou uma lacuna superior a 10 s reinicia a contagem. As linhas novas entre consultas permitem detectar quedas de temperatura nesse intervalo. Arquivo ausente, leitura inválida ou desatualizada há mais de 10 s gera um único aviso por sessão e o treino segue.

A parada térmica encerra os subprocessos da sessão e preserva o último checkpoint válido, inclusive no meio do rollout. `training.json` registra a leitura no corte, o último checkpoint e as transições processadas desde sua publicação. O modo regular só grava detalhes térmicos em caso de parada. As proteções nativas do hardware continuam operando normalmente.

A coluna padrão é `CPU (Tctl/Tdie) [°C]`, precedida pelas colunas locais de data e hora. Para outro formato, use `--hwinfo-separator`, `--hwinfo-column` ou `--hwinfo-time-format`. A alternativa JSON usa `sensor`, `temperature_c` e `measured_at_unix` (segundos Unix). [Formato de data e hora no CSV](https://hwinfo.com/forum/threads/what-is-the-time-column-in-the-csv-log-it-doesnt-match-my-system-time.7059/)

## Comandos de benchmark

Execute da raiz no PowerShell. Faça as medições uma a uma para comparar as configurações. O ensaio curto usa 2.016 transições, quatro rollouts e até 30 s de coleta e otimização por execução. A bancada descarta modelos e executa sem avaliações periódicas.

```powershell
$py = '.\.venv\Scripts\python.exe'
$sim = 'config/forest_rl_315s.json'
$exp = 'config/rl_ppo_315s_xp050.json'
$bench = @('-m', 'vs_sim.research.parallel_bench', '--config', $sim, '--experiment', $exp,
    '--transitions', '2016', '--rollout-transitions', '504', '--batch-size', '126', '--max-wall-seconds', '30')
```

Para consultar o sensor separadamente, `--check-thermal` mostra a leitura atual e sai antes de criar ambientes.

```powershell
& $py @bench --n-envs 1 --check-thermal
```

As linhas abaixo usam arquivos de saída distintos.

```powershell
& $py @bench --n-envs 1 --output reports/rl-parallel/comparativo-1-r2.json
& $py @bench --n-envs 2 --output reports/rl-parallel/comparativo-2-r2.json
& $py @bench --n-envs 4 --output reports/rl-parallel/comparativo-4-r2.json
& $py @bench --n-envs 6 --output reports/rl-parallel/comparativo-6-r2.json
& $py @bench --n-envs 8 --output reports/rl-parallel/comparativo-8-r2.json
```

Use apenas medições com `stop_reason=transition_budget` e o mesmo total de transições. Calcule o fator global dividindo `transitions_per_command_second` pela taxa da execução de um ambiente. `wall_seconds` cobre a criação e o fechamento dos ambientes, o modelo e o aprendizado. `command_seconds` inclui também os imports da pilha neural. `training_seconds` mede o aprendizado ativo, incluindo a inferência, a coleta, o buffer e a otimização. A avaliação de desenvolvimento do treino normal roda em série, por isso o ganho observado na bancada tende a ser maior que o ganho com avaliações frequentes.

O Windows mede a CPU agregada dos processos do benchmark em relação aos 12 processadores lógicos. O pico de RAM é a maior soma de conjuntos de trabalho simultâneos amostrada. Páginas compartilhadas podem aparecer mais de uma vez. A soma de memória privada comprometida aparece separadamente. O custo estimado de comunicação é o tempo do lote vetorial menos o tempo do ambiente mais lento desse lote, incluindo o reset quando houve término. Esse resíduo também inclui escalonamento, serialização e cópias de arrays. No modo serial, ele mede principalmente o custo do wrapper.

## Resultados medidos

Os dois benchmarks longos completaram 131.072 transições e 256 atualizações PPO no Ryzen 5 5600 (6 núcleos e 12 threads). Ambos usaram o cenário de 315 s, o perfil XP 0,50, rollout de 512, minibatch de 128 e quatro épocas. Os limites de tempo eram 600 s para um ambiente e 300 s para quatro, e ambos encerraram pelo orçamento de transições. Tempo total inclui os imports do comando. A bancada executa sem avaliações de desenvolvimento e sem gravação de checkpoints.

| Métrica | Um ambiente | Quatro ambientes |
|---|---:|---:|
| Tempo total | 332,94 s | 173,24 s |
| Tempo de aprendizado | 329,05 s | 166,09 s |
| Coleta | 290,95 s | 127,63 s |
| Otimização | 38,07 s | 38,43 s |
| Transições/s no comando | 393,68 | 756,61 |
| Transições/s no aprendizado | 398,34 | 789,15 |
| Resíduo vetorial por lote | 0,042 ms | 0,305 ms |
| Pico de RAM residente agregada | 353,5 MiB | 1.305,8 MiB |
| Pico de memória privada comprometida | 336,8 MiB | 1.192,7 MiB |
| CPU média dos processos | 8,29% | 18,44% |
| Temperatura inicial / pico | 52,0 / 64,9 °C | 53,0 / 67,0 °C |

Quatro ambientes deram **1,92× no comando** (48,0% menos tempo), **1,98× no aprendizado** e **2,28× na coleta**. O custo da otimização ficou em cerca de 38 s com os dois arranjos. O pico medido com quatro ambientes foi de 67 °C. As fontes são [comparativo-1-long.json](../reports/rl-parallel/comparativo-1-long.json) e [comparativo-4-long.json](../reports/rl-parallel/comparativo-4-long.json).

A matriz curta usou 2.016 transições, 504 por rollout e minibatch de 126 em todos os casos, incluindo seis ambientes. O custo de inicialização teve peso maior nessas execuções.

| Ambientes | Transições/s no aprendizado | Transições/s no comando | Pico térmico |
|---:|---:|---:|---:|
| 1 | 441,8 | 242,5 | 55,8 °C |
| 2 | 655,3 | 207,1 | 53,1 °C |
| 4 | 1.005,1 | 226,0 | 55,2 °C |
| 6 | 1.140,3 | 219,1 | 59,0 °C |
| 8 | 1.287,0 | 206,0 | 61,1 °C |

Os cinco relatórios estão em `reports/rl-parallel/comparativo-*.json`. Quatro é a recomendação inicial com base na medição de maior duração e na aprovação do usuário. O ensaio curto de oito ambientes mede velocidade ativa e temperatura em uma janela de poucos segundos. O ganho do treino acompanhado depende da frequência e do tempo das avaliações de desenvolvimento.

## Operação manual e PyCharm

No PowerShell, use `$py`, `$sim` e `$exp` do exemplo da bancada. O comando abaixo verifica quatro ambientes com um único rollout de 512 transições e episódios de 0,40 s em uma nova pasta.

```powershell
& $py -m vs_sim.research.train --config $sim --experiment $exp --n-envs 4 --horizon 0.40 --transitions 512 --output runs/rl-thermal-smoke-local
& $py -m vs_sim.research.train --resume runs/rl-thermal-smoke-local --transitions 512
```

Para continuar um treino originalmente serial usando o cenário, os hiperparâmetros e os pesos de seu checkpoint mais recente, informe quatro ambientes explicitamente.

```powershell
& $py -m vs_sim.research.train --resume runs/rl-315s-xp050 --n-envs 4 --transitions 4096
```

As cinco configurações do PyCharm permanecem disponíveis. Em **Treinar PPO**, use o campo **Parameters** da configuração existente para os argumentos após `-m vs_sim.research.train`. Para uma retomada, substitua `--config`, `--experiment` e `--output` por `--resume … --n-envs 4` e pelo orçamento adicional. O caminho padrão do CSV também funciona nos launchers.

## Validação da integração

A suíte passou com **533 testes**. Os casos térmicos usam relógio e leituras sintéticos para verificar cinco segundos entre consultas, histórico ignorado no início, 30 s consecutivos a 85 °C ou mais, interrupção a 90 °C e continuidade do treino com sensor indisponível. Os casos de retomada verificam a integridade do checkpoint serial e o encerramento dos processos antes da gravação do relatório de interrupção.

O smoke da CLI executou 512 transições em série com CSV ausente e retomou até 1.024 com quatro ambientes e o monitor desativado. A primeira sessão emitiu um aviso e a retomada preservou o hash de pesos na fronteira entre as sessões. Os artefatos estão em `runs/rl-thermal-optional-smoke`. As temperaturas de hardware da tabela vêm dos benchmarks existentes.
