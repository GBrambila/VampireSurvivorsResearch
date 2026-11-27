# Coleta PPO em vários processos de CPU

O treinador usa um ambiente por padrão. Com `--n-envs N`, o processo principal mantém a política, o buffer, as atualizações PPO e a publicação de checkpoints. Cada subprocesso recebe ações e executa seu próprio simulador. O modo paralelo usa `SubprocVecEnv` com `spawn`, inclusive no Windows. Avaliação de desenvolvimento e visualização continuam usando um simulador por episódio.

## Rollout e retomada

`ppo.rollout_steps` conta as transições **totais** por atualização. O SB3 recebe `n_steps = rollout_steps / n_envs` e usa o mesmo minibatch, número de épocas, desconto, GAE e arquitetura dos perfis anteriores. Os perfis publicados comportam 1, 2, 4 ou 8 ambientes com 512 transições e minibatch de 128. Seis ambientes exigem outro total divisível por seis. A bancada usa 504 e 126 em **todas** as medições, com quatro minibatches por época e diferença de 1,56% em relação a 512 e 128.

| Ambientes | Passos por ambiente com total de 504 | Tempo simulado por trecho a 15 Hz |
|---:|---:|---:|
| 1 | 504 | 33,6 s |
| 2 | 252 | 16,8 s |
| 4 | 126 | 8,4 s |
| 6 | 84 | 5,6 s |
| 8 | 63 | 4,2 s |

O GAE é calculado separadamente por trajetória. Com mais ambientes, a janela temporal por trajetória encurta e o retorno estimado usa o valor do crítico na borda do rollout com mais frequência. O lote passa a representar mais episódios simultâneos. A ordem das amostras e a sequência de ações estocásticas também mudam. Compare o ganho de velocidade sob o mesmo orçamento e compare a qualidade das políticas nas mesmas seeds de desenvolvimento, com os resultados de avaliação final reservados.

O conjunto de treino é distribuído em partições disjuntas. A partir da origem documentada, a partição do ambiente de índice `i` visita os índices relativos `i, i + N, i + 2N, …` dentro do conjunto, com retorno ao início da sua partição. O avanço do cursor depende apenas dos resets daquele ambiente. O manifesto registra a origem, o cursor de episódios iniciados de cada ambiente e o contador acumulado `training_seed_cursor`. No modo de um ambiente, a ordem das seeds segue a do treinador anterior.

A retomada usa a quantidade de ambientes do manifesto por padrão. Uma quantidade nova pode ser solicitada explicitamente se dividir o mesmo total de transições por rollout. O treinador restaura política, crítico e otimizador e recria o buffer. Com a mesma quantidade, cada ambiente continua da sua próxima seed. Com quantidade diferente, o contador acumulado vira a origem de uma nova partição. Todos iniciam um episódio novo. Checkpoints legados são lidos como execuções de um ambiente.

O comando limita NumPy e bibliotecas numéricas a uma thread via variáveis locais ao processo. O PyTorch usa uma thread intraop e uma interop no treinador pela CLI e em cada filho. A seção `training_execution` do manifesto registra o arranjo de coleta, `n_steps`, o minibatch, as épocas, as threads de PyTorch e os cursores. No treino acompanhado, Ctrl+C solicita parada entre rollouts, após a otimização do lote em andamento. Os processos do próprio treino são fechados ao sair.

## Procedimento térmico para aprovação manual

1. Abra manualmente a janela de sensores do HWiNFO 8.40, já instalado nesta máquina. Identifique **CPU (Tctl/Tdie)** no grupo do Ryzen e inicie o registro CSV pelo botão de logging na janela de sensores. Use amostragem de até 1 s e, se a vírgula for o separador decimal, use ponto e vírgula como separador CSV nas configurações do HWiNFO. Confira a leitura do CSV com a leitura exibida no monitor. A consulta local ao Windows ficou sem uma leitura direta verificável. [Registro de sensores no HWiNFO](https://hwinfo.com/forum/threads/is-it-possible-to-log-the-values-of-a-given-item-over-a-period-of-time-and-then-export-them-into-a-graph.7693/) · [Separador CSV](https://www.hwinfo.com/forum/threads/log-outputs-useless-csv-files-if-region-defaults-to-comma-as-decimal-separator.7858/)
2. Aprove manualmente a sequência de cargas. Execute de forma progressiva e separada com 1, 2, 4, 6 e 8 ambientes. Aguarde a leitura se restabelecer entre amostras e use um arquivo de amostra novo por medição. Observe também a fase de inicialização dos subprocessos. Evite comparar amostras com outras cargas relevantes no computador.
3. Use 85 °C como limite de parada. Pressione **Ctrl+C** no console do benchmark se o monitor indicar 85 °C ou perder a leitura, inclusive durante a inicialização. O benchmark paralelo exige uma leitura inicial válida e abaixo do limite. Durante a coleta, ele confere a amostra a cada 250 ms e encerra se a temperatura ou o pico alcançar 85 °C, ou se a leitura estiver indisponível ou tiver mais de 3 s. Com a leitura indisponível, a matriz paralela fica pendente.

Salve um CSV novo por amostra, como `reports/rl-parallel/thermal-2.csv`. A leitura padrão procura a coluna `CPU (Tctl/Tdie) [°C]` e espera ponto e vírgula entre campos. As duas primeiras colunas são data e hora locais, por exemplo `27.11.2026` e `18:00:01.000`. Confira cabeçalho, unidades e formato ao iniciar o registro. Se necessário, ajuste `--hwinfo-separator`, `--hwinfo-column` e `--hwinfo-time-format` no comando. O formato é o de `strptime`. Para data com barras, por exemplo, passe `--hwinfo-time-format '%d/%m/%Y %H:%M:%S.%f'`. [Formato de data e hora no CSV](https://hwinfo.com/forum/threads/what-is-the-time-column-in-the-csv-log-it-doesnt-match-my-system-time.7059/)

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
& $py @bench --n-envs 1 --hwinfo-csv reports/rl-parallel/thermal-1.csv --output reports/rl-parallel/comparativo-1.json
& $py @bench --n-envs 2 --hwinfo-csv reports/rl-parallel/thermal-2.csv --output reports/rl-parallel/comparativo-2.json
& $py @bench --n-envs 4 --hwinfo-csv reports/rl-parallel/thermal-4.csv --output reports/rl-parallel/comparativo-4.json
& $py @bench --n-envs 6 --hwinfo-csv reports/rl-parallel/thermal-6.csv --output reports/rl-parallel/comparativo-6.json
& $py @bench --n-envs 8 --hwinfo-csv reports/rl-parallel/thermal-8.csv --output reports/rl-parallel/comparativo-8.json
```

Use apenas medições com `stop_reason=transition_budget` e o mesmo total de transições. Calcule o fator global dividindo `transitions_per_command_second` pela taxa da execução de um ambiente. `wall_seconds` cobre a criação e o fechamento dos ambientes, o modelo e o aprendizado. `command_seconds` inclui também os imports da pilha neural. `training_seconds` mede o aprendizado ativo, incluindo a inferência, a coleta, o buffer e a otimização. A avaliação de desenvolvimento do treino normal roda em série, por isso o ganho observado na bancada tende a ser maior que o ganho com avaliações frequentes.

O Windows mede a CPU agregada dos processos do benchmark em relação aos 12 processadores lógicos. O pico de RAM é a maior soma de conjuntos de trabalho simultâneos amostrada. Páginas compartilhadas podem aparecer mais de uma vez. A soma de memória privada comprometida aparece separadamente. O custo estimado de comunicação é o tempo do lote vetorial menos o tempo do ambiente mais lento desse lote, incluindo o reset quando houve término. Esse resíduo também inclui escalonamento, serialização e cópias de arrays. No modo serial, ele mede principalmente o custo do wrapper.

## Resultados medidos

Ryzen 5 5600 com 6 núcleos e 12 threads, Windows 11 Pro build 26200, Python 3.12.6, PyTorch 2.7.1+cpu e SB3 2.7.1. Bancada com o cenário calibrado de 315 s e o perfil XP 0,50. As duas amostras seriais completaram 2.016 transições, quatro rollouts, sem sensor térmico disponível.

| Amostra | Treino | Coleta | Otimização | Parede da bancada | Comando | Taxa no treino | Taxa no comando | RAM pico | CPU média | Resíduo vetorial por lote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Serial 1 | 4,90 s | 4,28 s | 0,62 s | 6,37 s | — | 411,1 trans./s | — | 352,0 MiB | 8,31% | 43,6 µs |
| Serial 2 | 5,13 s | 4,51 s | 0,61 s | 6,62 s | 8,96 s | 393,4 trans./s | 225,1 trans./s | 352,1 MiB | 8,21% | 46,1 µs |

Os dados brutos estão em `reports/rl-parallel/bench-1.json` e `reports/rl-parallel/bench-1-r2.json`. A medição dos imports foi adicionada à segunda execução.

Os testes de integração do modo paralelo usaram dois ambientes. O smoke pela CLI executou 128 e depois 64 transições, com microepisódios de 0,40 s. As sessões publicaram checkpoints válidos e atualizaram os pesos. A retomada começou com o hash de pesos do fim da sessão anterior e a saída registrou os cursores de ambos os ambientes. Os artefatos estão em `runs/rl-parallel-smoke`. Nos testes automatizados, observações, recompensas com XP, mortes, truncamentos e observações terminais coincidiram com simuladores independentes com as mesmas ações. Também houve verificação de parada por sinal, retomada com dois ambientes, retomada com um ambiente e reprodução de checkpoint. O leitor térmico e o corte a 85 °C foram testados com amostras sintéticas. A leitura ao vivo pelo HWiNFO ainda precisa ser confirmada.

A suíte completa passou com 523 testes. Foram conferidos 143 hashes históricos e a leitura dos checkpoints recentes das runs de 180 s e 315 s.

**Recomendação atual** é manter um ambiente para os experimentos regulares. Quando o sensor for confirmado, use dois ambientes no primeiro ensaio paralelo e quatro como o candidato seguinte para os seis núcleos físicos. Seis e oito ajudam a medir a saturação e o efeito de disputar CPU com o processo de otimização. A meta de 2× e o custo agregado do paralelismo permanecem sem medição. Com a bancada curta, as trajetórias também podem alcançar densidades diferentes entre arranjos. Uma medição posterior, com sensor e orçamento revisados, deve incluir as avaliações de desenvolvimento e ondas mais densas para estimar o ganho ponta a ponta.

## Operação manual

Os comandos abaixo reaproveitam `$py`, `$sim` e `$exp` definidos acima. O smoke usa uma pasta de saída nova e reduz o horizonte e o rollout apenas para conferir integração.

```powershell
& $py -m vs_sim.research.train --config $sim --experiment $exp --n-envs 2 --horizon 0.40 --smoke --output runs/rl-parallel-smoke-local
& $py -m vs_sim.research.train --resume runs/rl-parallel-smoke-local --transitions 64
& $py -m vs_sim.research.evaluate --run runs/rl-parallel-smoke-local --split development --only-agent
& $py -m vs_sim.viewer --follow-best runs/rl-parallel-smoke-local --seed 2001
```

O exemplo de piloto abaixo usa os parâmetros completos do perfil, com 512 transições por atualização. Use uma pasta nova ao comparar métodos de coleta. A alteração de quantidade durante uma retomada é opcional e deve ser registrada ao interpretar os resultados.

```powershell
& $py -m vs_sim.research.train --config $sim --experiment $exp --n-envs 2 --transitions 4096 --output runs/rl-315s-xp050-cpu2-piloto
& $py -m vs_sim.research.train --resume runs/rl-315s-xp050-cpu2-piloto --transitions 4096
```
