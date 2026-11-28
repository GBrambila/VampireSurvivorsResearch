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

O conjunto de treino é distribuído em partições disjuntas. A partir da origem documentada, a partição do ambiente de índice `i` visita os índices relativos `i, i + N, i + 2N, …` dentro do conjunto, com retorno ao início da sua partição. O avanço do cursor depende apenas dos resets daquele ambiente. O manifesto registra a origem, o cursor de episódios iniciados de cada ambiente e o contador acumulado `training_seed_cursor`. No modo de um ambiente, a ordem das seeds segue a do treinador anterior.

A retomada usa a quantidade de ambientes do manifesto por padrão. `--n-envs 4` permite continuar um checkpoint serial com 512 transições por rollout. O treinador restaura política, crítico e otimizador e recria o buffer. Com a mesma quantidade, cada ambiente continua da sua próxima seed. Com quantidade diferente, o contador acumulado vira a origem de uma nova partição. Todos iniciam um episódio novo. Checkpoints legados são lidos como execuções de um ambiente.

O comando limita NumPy e bibliotecas numéricas a uma thread via variáveis locais ao processo. O PyTorch usa uma thread intraop e uma interop no treinador pela CLI e em cada filho. A seção `training_execution` do manifesto registra o arranjo de coleta, `n_steps`, o minibatch, as épocas, as threads de PyTorch e os cursores. No treino acompanhado, Ctrl+C solicita parada entre rollouts, após a otimização do lote em andamento. Os processos do próprio treino são fechados ao sair.

## Monitoramento térmico

1. Abra manualmente a janela de sensores do HWiNFO 8.40. Identifique **CPU (Tctl/Tdie)** no grupo do Ryzen e inicie um CSV de sensores novo, com amostragem de até 1 s. Os logs desta máquina usam **vírgula** entre campos e ponto decimal. [Registro de sensores no HWiNFO](https://hwinfo.com/forum/threads/is-it-possible-to-log-the-values-of-a-given-item-over-a-period-of-time-and-then-export-them-into-a-graph.7693/)
2. Passe `--hwinfo-csv CAMINHO` no treino, na retomada ou no benchmark. O processo valida a leitura antes de começar a carga. Mantenha a gravação ativa até o final. A bancada exige uma fonte para medições paralelas. No treinador, a opção ativa a proteção inclusive no modo serial.
3. O treinador consulta a fonte em intervalos de cerca de 250 ms entre decisões, durante a espera pelos subprocessos, em avaliações e entre minibatches. A inicialização tem checagens antes e depois da criação dos ambientes. **85 °C** ou um pico no CSV nesse limite encerra a sessão com `thermal_limit`. Arquivo indisponível, leitura inválida ou com mais de 3 s encerra com `thermal_sensor_unavailable`.

A parada térmica interrompe a coleta ou a avaliação na próxima checagem e a otimização na próxima fronteira de minibatch. Os subprocessos da sessão são encerrados imediatamente após a detecção. O treinador preserva o último checkpoint publicado e a referência do melhor checkpoint. O trabalho desde a última publicação pode ser perdido, mesmo se um rollout completo já tiver sido otimizado. `training.json` registra a causa, a temperatura, o contador do último checkpoint e as transições ainda sem checkpoint. O monitor do visualizador registra a sessão como interrompida. Se o corte ocorrer antes da primeira publicação de um treino novo, inicie o próximo treino em outra pasta. Use um CSV novo após uma parada térmica, pois o leitor conserva o pico desde o início do arquivo.

A leitura padrão procura a coluna `CPU (Tctl/Tdie) [°C]`. As duas primeiras colunas são data e hora locais, por exemplo `27.11.2026` e `18:00:01.000`. Para outro formato, use `--hwinfo-separator`, `--hwinfo-column` ou `--hwinfo-time-format`. O formato de data segue `strptime`. [Formato de data e hora no CSV](https://hwinfo.com/forum/threads/what-is-the-time-column-in-the-csv-log-it-doesnt-match-my-system-time.7059/)

O leitor preserva o pico registrado desde o início do CSV, inclusive durante a inicialização. Uma fonte alternativa pode alimentar `--thermal-sample` com um JSON atualizado de forma atômica. Forneça `sensor`, `temperature_c`, `measured_at_unix` (segundos Unix) e, se disponível, o maior valor desde o início da amostra em `peak_c`. Valide a fonte e registre o pico desde antes da criação dos subprocessos.

## Comandos de benchmark

Execute da raiz no PowerShell. Depois da aprovação térmica, faça as medições uma a uma, verificando os resultados antes de subir a quantidade. Use pela primeira vez um limite de 2.016 transições, quatro rollouts e até 30 s de coleta e otimização por execução. Repita as medidas com nomes novos para estimar a variabilidade, mantendo cenário, seeds, rollout, minibatch e orçamento iguais. A bancada descarta modelos e executa sem avaliações periódicas.

```powershell
$py = '.\.venv\Scripts\python.exe'
$sim = 'config/forest_rl_315s.json'
$exp = 'config/rl_ppo_315s_xp050.json'
$bench = @('-m', 'vs_sim.research.parallel_bench', '--config', $sim, '--experiment', $exp,
    '--transitions', '2016', '--rollout-transitions', '504', '--batch-size', '126', '--max-wall-seconds', '30')
```

Valide primeiro o CSV ativo. `--check-thermal` retorna a leitura atual e o pico e sai antes de criar ambientes.

```powershell
& $py @bench --n-envs 1 --check-thermal --hwinfo-csv reports/rl-parallel/thermal-1.csv
```

Com identidade, frescor e valor confirmados, execute uma linha de cada vez após a aprovação.

```powershell
& $py @bench --n-envs 1 --hwinfo-csv reports/rl-parallel/thermal-1-r2.csv --output reports/rl-parallel/comparativo-1-r2.json
& $py @bench --n-envs 2 --hwinfo-csv reports/rl-parallel/thermal-2-r2.csv --output reports/rl-parallel/comparativo-2-r2.json
& $py @bench --n-envs 4 --hwinfo-csv reports/rl-parallel/thermal-4-r2.csv --output reports/rl-parallel/comparativo-4-r2.json
& $py @bench --n-envs 6 --hwinfo-csv reports/rl-parallel/thermal-6-r2.csv --output reports/rl-parallel/comparativo-6-r2.json
& $py @bench --n-envs 8 --hwinfo-csv reports/rl-parallel/thermal-8-r2.csv --output reports/rl-parallel/comparativo-8-r2.json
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

Quatro ambientes deram **1,92× no comando** (48,0% menos tempo), **1,98× no aprendizado** e **2,28× na coleta**. O custo da otimização ficou em cerca de 38 s com os dois arranjos. O pico de 67 °C ficou 18 °C abaixo do limite preventivo na execução medida. As fontes são [comparativo-1-long.json](reports/rl-parallel/comparativo-1-long.json) e [comparativo-4-long.json](reports/rl-parallel/comparativo-4-long.json).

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

No PowerShell, use `$py`, `$sim` e `$exp` do exemplo da bancada. Inicie um CSV ativo como `reports/rl-parallel/thermal-training.csv`. O comando abaixo verifica quatro ambientes com um único rollout de 512 transições e episódios de 0,40 s em uma nova pasta. Para retomar, aponte para um CSV ativo e indique o orçamento adicional.

```powershell
$cpuLog = 'reports/rl-parallel/thermal-training.csv'
& $py -m vs_sim.research.train --config $sim --experiment $exp --n-envs 4 --hwinfo-csv $cpuLog --horizon 0.40 --transitions 512 --output runs/rl-thermal-smoke-local
& $py -m vs_sim.research.train --resume runs/rl-thermal-smoke-local --hwinfo-csv $cpuLog --transitions 512
```

Para continuar um treino originalmente serial usando o cenário, os hiperparâmetros e os pesos de seu checkpoint mais recente, informe quatro ambientes explicitamente.

```powershell
& $py -m vs_sim.research.train --resume runs/rl-315s-xp050 --n-envs 4 --hwinfo-csv $cpuLog --transitions 4096
```

As cinco configurações do PyCharm permanecem disponíveis. Em **Treinar PPO**, use o campo **Parameters** da configuração existente para os argumentos após `-m vs_sim.research.train`. Para uma retomada, substitua `--config`, `--experiment` e `--output` pelo trecho `--resume … --n-envs 4 --hwinfo-csv …` e pelo orçamento adicional desejado. O caminho do CSV é selecionado em cada execução e a raiz do projeto continua sendo o diretório de trabalho. **Acompanhar melhor PPO** usa a mesma pasta de treino para ler o último modelo publicado como melhor.

## Validação da integração

A suíte passou com **528 testes**. Os casos térmicos cobriram leitura desatualizada antes do início, 85 °C no meio do rollout, perda de leitura durante espera por um subprocesso, corte em avaliação de desenvolvimento e interrupção entre minibatches. Os casos de retomada conferiram que o manifesto e o modelo do checkpoint serial permaneceram íntegros e que os processos do treino fecharam antes da gravação do relatório de interrupção.

O smoke real da CLI usou uma fonte térmica **sintética** em CSV com vírgulas. Executou 512 transições em um ambiente e retomou até 1.024 com quatro, mantendo o rollout total de 512 e o hash dos pesos na fronteira da retomada. Checkpoints e relatórios do smoke estão em `runs/rl-thermal-smoke-synthetic`. As temperaturas de hardware são as dos benchmarks existentes.
