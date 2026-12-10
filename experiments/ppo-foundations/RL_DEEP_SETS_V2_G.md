# Deep Sets V2-G

A opção `deep_sets_contextual_geometry` mantém a Deep Sets contextualizada e acrescenta a geometria relativa que melhorou a previsão supervisionada de contato e dano. A V2-G parte do checkpoint V2 de **7.005.184 transições**, preservando a função inicial da política e as informações regionais. As medições desta etapa verificam a implementação e seu custo. A comparação de aprendizado fica para os dois braços preparados. [Diagnóstico de representação](../../reports/rl-representation-diagnostics/REPORT.md) · [Deep Sets V2](RL_DEEP_SETS_V2.md).

## Contrato e arquitetura

A versão **2 do encoder neural** consome a mesma Observação v2 decodificada, identificada pelo contrato JEV `069ad104fa5cf391951bfc77d827679ec72ea0aa`. O SHA do contrato de entrada continua publicado em `observation_contract`. A especificação nos manifestos distingue o layout numérico e permite reconstruir o vetor a partir da observação estruturada. MLP, V1 e V2 usam a versão 1. Os checkpoints anteriores são lidos com seus esquemas originais.

| Grupo | Offset V2 | Offset V2-G | Forma V2-G |
| --- | ---: | ---: | --- |
| Global | 0 | 0 | 1 × 127 |
| Comuns | 127 | 127 | 32 × 61 |
| Prioritários | 1.823 | 2.079 | 16 × 61 |
| Regiões | 2.671 | 3.055 | 32 × 91 |
| Gemas | 5.583 | 5.967 | 25 × 7 |
| Arma | 5.758 | 6.142 | 1 × 21 |
| Geometria potencial do Whip | 5.779 | 6.163 | 3 × 9 |
| Passivos | 5.806 | 6.190 | 2 × 5 |

Cada slot de inimigo conserva seus 26 valores, 26 máscaras e presença, e acrescenta quatro valores e quatro máscaras. Os campos novos são `clearance_u`, `relative_vx`, `relative_vy` e `closing_u_s`. Normalização `x/(|x|+escala)`, com 0,1 u para folga e 1 u/s para velocidades. O sinal de folga negativo indica sobreposição. A velocidade relativa usa vetor publicado do inimigo menos vetor publicado do jogador. A projeção radial é positiva na aproximação e fica indisponível com distância entre centros até 10⁻⁸ u. O eixo Y aponta para cima. A folga de círculos subtrai os raios da distância central calculada de X/Y. Para caixas alinhadas, usa a distância assinada à soma de Minkowski. Uma geometria ou velocidade indisponível limpa apenas as máscaras dos campos dependentes. Os slots ausentes são preenchidos com zeros e presença falsa.

A função geométrica é compartilhada com os scripts do diagnóstico e usa os dados causais publicados. No simulador, o vetor publicado do inimigo é o desejado. A semântica da velocidade aplicada em contatos e a transferência para corpos rotacionados ainda dependem das medições no jogo. O contrato atual não publica o ângulo das caixas. [Geometria](../../src/vs_sim/research/geometry.py) · [Encoder](../../src/vs_sim/research/encoder.py).

Os 48 slots passam pela projeção compartilhada `61 → 32 → 32` em cada ramo. A contextualização residual, o pooling de média/máximo mascarados, contagens e distâncias mínimas mantêm seus tamanhos. A fusão continua recebendo 733 canais e executa `733 → 128 → 128`, com saídas independentes de nove ações para o ator e um valor para o crítico. Cada primeira projeção acrescenta `8 × 32 = 256` pesos. A V2 passa de 134.609 para 134.865 parâmetros no ator e de 133.577 para 133.833 no crítico, totalizando **268.698**, com **512 adicionais**. [Seletor de arquiteturas](../../src/vs_sim/research/architecture.py) · [Extrator](../../src/vs_sim/research/deep_sets.py).

## Migração de pesos, Adam e seeds

A CLI de migração exige um checkpoint V2 íntegro, uma pasta nova fora da execução de origem e os layouts completos. Ela identifica cada coluna por campo, escala e função de valor, máscara ou presença. Os offsets das máscaras originais mudam e são mapeados pelo significado, assim como a presença. Os canais adicionais começam em zero. A carga da política é estrita para todos os tensores, inclusive os aliases do extrator do ator usados pelo SB3. A retomada normal continua validando arquitetura, espaço, cenário, hiperparâmetros e mapa de ações. A linhagem da migração segue nos checkpoints e relatórios da V2-G.

Os 68 estados de parâmetros do Adam passaram por comparação bit a bit após o remapeamento. Foram preservados momentos de primeira e segunda ordem, passos do Adam, taxa de 0,0001, betas (0,9, 0,999), epsilon 10⁻⁵ e demais opções do grupo. As novas colunas receberam momentos zero e compartilham o passo escalar do tensor ampliado, **218.912** no checkpoint de partida. Os contadores do PPO ficaram em 7.005.184 transições e 54.728 atualizações registradas pelo SB3. Foram mantidos o cursor total de 9.595 resets, cursores por worker, histórico 4→8 e a origem de partição. O carregamento recompõe o buffer no espaço novo. Como na retomada normal, os dois braços começam novos episódios a partir das partições salvas. [Implementação da migração](../../src/vs_sim/research/geometry_migration.py) · [Comparação de tensores e Adam](../../reports/rl-deep-sets-v2-g/equivalence.json).

## Equivalência inicial

O principal painel contém 4.096 estados arquivados e o painel de transferência, 557. O verificador manteve os canais originais e encaixou a geometria arquivada pelos identificadores de campo. Usou tolerância relativa de 2 × 10⁻⁶ e tolerâncias absolutas de 10⁻⁶ para probabilidades, 8 × 10⁻⁶ para logits, 2 × 10⁻⁴ para valor e 3 × 10⁻⁶ para entropia. As tolerâncias dão margem ao arredondamento das reduções e projeções em float32. O erro observado antes da primeira atualização foi **zero em ambas as amostras**, para logits brutos e normalizados, probabilidades, valor, entropia e argmax. Todas as saídas foram finitas.

Foram comparados 12 pares de episódios, com cinco seeds de desenvolvimento nos dois modos e duas trajetórias externas do arquivo. O RNG estocástico usou dois geradores CPU iniciados na mesma seed de episódio. As **14.431 decisões** coincidiram, assim como métricas e hashes de estado físico terminal. Em 68 estados reproduzidos, a observação diretamente codificada coincidiu com o vetor arquivado e com a expansão geométrica esperada. Na permutação de 257 estados, incluindo um estado vazio, a maior diferença de probabilidade foi 2,39 × 10⁻⁷, a de valor foi 3,06 × 10⁻⁵ e o argmax permaneceu idêntico. Os checkpoints históricos de MLP (dois) e V1 (três) reproduziram as saídas de referência em 1.024 estados cada, com hashes de Adam e arquivos idênticos. [Verificador](../../scripts/verify_geometry_migration.py) · [Resultados por seed e painel](../../reports/rl-deep-sets-v2-g/equivalence.json).

## Smoke de aprendizado e retomada

A run descartável executou **1.024 transições e retomou por mais 512**, com oito ambientes e os hiperparâmetros do pai. O hash dos pesos, o Adam e o contador do PPO conferiram antes da primeira atualização de cada sessão. Cada tensor do Adam avançou 48 passos, de 218.912 para 218.960. As oito colunas novas receberam gradientes finitos e não nulos no ator e no crítico e passaram a ter pesos não nulos.

Após o smoke, zerar os oito canais geométricos na entrada alterou três argmax no painel de 4.096 estados, com diferença máxima de probabilidade de 0,00212 e valor de 1,1365. As avaliações publicaram 7.005.184, 7.005.696, 7.006.208 e 7.006.720. O acompanhamento headless carregou o último checkpoint e executou um segundo de jogo. A CLI de avaliação também executou ambos os modos no checkpoint final, com cinco seeds de desenvolvimento e horizonte de 2 s para essa verificação. O smoke durou 104,6 s de parede incluindo avaliações, inicialização dos workers e retomada. [Smoke com gradientes e replay](../../reports/rl-deep-sets-v2-g/smoke.json) · [Avaliação CLI](../../reports/rl-deep-sets-v2-g/evaluation-cli-smoke.json).

## Desempenho

O encoder teve mediana de **0,759 ms por observação na V2** e **0,905 ms na V2-G** (+19,2%), em 12 repetições alternadas com as mesmas 97 observações estruturadas. A comparação exclui o tempo do produtor da Observação v2. As latências de inferência abaixo apresentam medianas em ms por lote. O caminho `predict` inclui conversão e uma ação determinística. O caminho de probabilidades e crítico parte dos tensores prontos. [Latências e dispersão](../../reports/rl-deep-sets-v2-g/equivalence.json).

| Lote | V2 predict | V2-G predict | V2 probabilidades e crítico | V2-G probabilidades e crítico |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,21 | 1,37 | 1,75 | 2,01 |
| 4 | 1,64 | 1,52 | 2,15 | 2,47 |
| 8 | 2,04 | 1,82 | 2,95 | 2,74 |

A bancada em CPU partiu dos checkpoints de cada braço. Cada medição usou 8.192 transições, 16 rollouts de 512, quatro épocas, batch 128 e uma thread numérica por worker. Foram mantidos os pesos, Adam e a ordem de seeds aplicável à quantidade de ambientes. Ao rodar com quatro ambientes, ambas as redes tiveram o mesmo remapeamento de partições 8→4. O maior episódio de cada medição chegou à segunda onda, entre 68,2 e 90,1 s. As trajetórias podem divergir entre redes após a primeira atualização. O tempo de parede abaixo inclui montagem e fechamento dos workers.

| Ambientes | Rede | Transições/s em treino | Transições/s de parede | Coleta / otimização | Parede | Pico da soma de working sets |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | V2 | 345,4 | 259,6 | 13,50 / 10,22 s | 31,56 s | 1.321 MiB |
| 4 | V2-G | 318,7 | 252,3 | 14,84 / 10,86 s | 32,48 s | 1.323 MiB |
| 8 | V2 | 434,2 | 302,5 | 8,32 / 10,54 s | 27,08 s | 2.277 MiB |
| 8 | V2-G | 417,2 | 284,0 | 8,78 / 10,85 s | 28,85 s | 2.278 MiB |

A V2-G teve throughput ativo 7,7% menor com quatro ambientes e 3,9% menor com oito. A medição é uma execução curta por configuração. A primeira rodada incluiu acumuladores históricos de coleta e otimização, corrigidos antes de repetir as quatro medições da tabela. O monitor térmico reutilizou o perfil local de CSV com vírgulas e reportou fonte indisponível. A temperatura ficou sem medição. [V2 com 4](../../reports/rl-deep-sets-v2-g/parallel/control-4.json) · [V2-G com 4](../../reports/rl-deep-sets-v2-g/parallel/geometry-4.json) · [V2 com 8](../../reports/rl-deep-sets-v2-g/parallel/control-8.json) · [V2-G com 8](../../reports/rl-deep-sets-v2-g/parallel/geometry-8.json).

## Braços preparados

| Braço | Checkpoint inicial | Pasta de treino manual |
| --- | --- | --- |
| A, V2 controle | `runs/rl-v2-geometry-start/control/step-07005184` | `runs/rl-315s-deepsets-v2-control` |
| B, V2-G | `runs/rl-v2-geometry-start/geometry/step-07005184` | `runs/rl-315s-deepsets-v2-g` |

O controle é uma cópia byte a byte da origem em `runs/rl-315s-deepsets-v2-xp1000-lr0001/checkpoints/step-07005184`. O cenário do manifesto tem SHA-256 `361f86aa9569e640fa306d960c4fd088eb072fca35b8777a5052a9aa733ccb9e`. Os dois braços herdam 315 s, ações de quatro ticks, oito ambientes, 64 decisões por ambiente, rollout de 512, minibatch 128 e quatro épocas. O PPO usa seed 7123, gamma 0,995, GAE 0,95, entropia 0,01 e taxa constante 0,0001. A recompensa usa 0,10 por segundo, 10 por XP bruto e −2 por morte. Os braços usam as mesmas seeds de treino 1000–1999 e de desenvolvimento 2001–2005. As seeds finais 3001–3010 permanecem reservadas.

Os marcos são acumulados a partir do checkpoint de partida e arredondados por rollouts completos. O treino acompanhado usa as mesmas avaliações por tempo ativo de treinamento (120 s) e avalia também ao alcançar os marcos. Se o marco coincidir com o fim da execução, a avaliação final o registra. O manifesto e `development.jsonl` guardam o passo do marco. A mesma lista é herdada na retomada. A interpretação dos comandos e a igualdade das condições foram verificadas antes de chamar o treinador. [Plano dos dois braços](../../reports/rl-deep-sets-v2-g/preparation.json).

| Adicional nominal | Adicional efetivo | Passo acumulado |
| ---: | ---: | ---: |
| 50.000 | 49.664 | 7.054.848 |
| 250.000 | 249.856 | 7.255.040 |
| 500.000 | 499.712 | 7.504.896 |
| 1.000.000 | 999.936 | 8.005.120 |

Execute manualmente a partir da raiz, no PowerShell.

```powershell
$py = '.\.venv\Scripts\python.exe'
$inicio = 'runs/rl-v2-geometry-start'
$controle = 'runs/rl-315s-deepsets-v2-control'
$geometria = 'runs/rl-315s-deepsets-v2-g'
$marcos = @(7054848, 7255040, 7504896, 8005120)

& $py -B -m vs_sim.research.train --resume "$inicio/control/step-07005184" --output $controle --n-envs 8 --transitions 250000 --eval-timesteps @marcos
& $py -B -m vs_sim.research.train --resume "$inicio/geometry/step-07005184" --output $geometria --n-envs 8 --transitions 250000 --eval-timesteps @marcos
```

Para continuar até outro marco, use a pasta do braço, que resolve automaticamente o último checkpoint publicado. O exemplo usa o marco de 500 mil. Para 1 milhão, use `8005120`.

```powershell
$run = $geometria
$atual = (Get-Content "$run/monitor.json" -Raw | ConvertFrom-Json).latest.timesteps
$restante = 7504896 - $atual
& $py -B -m vs_sim.research.train --resume $run --transitions $restante
```

Para avaliar a política aos 250 mil adicionais e acompanhar os braços no visualizador.

```powershell
$marco = 7255040
$avaliacao = Get-Content "$run/development.jsonl" | ForEach-Object { ConvertFrom-Json $_ } |
    Where-Object { $_.milestones -contains $marco } | Select-Object -Last 1
$checkpoint = Join-Path $run $avaliacao.checkpoint
& $py -B -m vs_sim.research.evaluate --checkpoint $checkpoint --split development --only-agent --inference both
& $py -B -m vs_sim.viewer --checkpoint $checkpoint --seed 2001
& $py -B -m vs_sim.viewer --follow $controle --seed 2001
& $py -B -m vs_sim.viewer --follow $geometria --seed 2001
```

## Reproduzir a migração e a equivalência

Com a `.venv` local, a partir da raiz, usando um destino novo.

```powershell
$py = '.\.venv\Scripts\python.exe'
$fonte = 'runs/rl-315s-deepsets-v2-xp1000-lr0001/checkpoints/step-07005184'
$migrado = 'runs/rl-v2-geometry-repro/geometry/step-07005184'
$relatorios = 'reports/rl-deep-sets-v2-g-repro'

& $py -B -m vs_sim.research.geometry_migration --checkpoint $fonte --output $migrado
& $py -B -m scripts.verify_geometry_migration --source $fonte --migrated $migrado --output "$relatorios/equivalence.json"
& $py -B -m scripts.smoke_geometry_migration --validation "$relatorios/equivalence.json" --run "$relatorios/smoke-run" --output "$relatorios/smoke.json"
```

Para refazer a bancada, use `python -B -m vs_sim.research.parallel_bench --checkpoint CHECKPOINT --n-envs 4 --transitions 8192 --max-wall-seconds 90 --output ARQUIVO_NOVO`. Faça a mesma medição com oito ambientes e nos dois checkpoints de partida.

## Testes e integridade

Os **58 testes direcionados passaram** em 25,69 s. A suíte completa passou de 593 aprovações em 97,19 s para **602 em 110,50 s**, com a mesma falha preexistente em ambas. `test_full_horizon_profiles_differ_only_in_xp_reward` espera `raw_xp=0.50` e a edição local de `config/rl_ppo_315s_xp050.json` contém `10.0`. Os testes específicos verificaram máscaras, remapeamento por identidade do campo, migração do Adam, rejeição de retomada entre arquiteturas, publicação periódica, CLI e contadores locais de bancada. Os hashes do inventário de equivalência conferiram após os experimentos. [Testes](../../tests/test_rl_geometry_migration.py) · [Registro de verificação](../../reports/rl-deep-sets-v2-g/verification.json).

## Limites

A equivalência foi verificada nos estados e seeds descritos antes da primeira atualização. Após o aprendizado, a geometria pode mudar as ações e, com elas, a ordem de estados visitados. A retomada preserva pesos, Adam, orçamento e partições, e reinicia a execução dos episódios em ambos os braços. O smoke serve para validar o caminho de aprendizado, gravação e retomada. A utilidade defensiva da V2-G em PPO e a fidelidade da percepção geométrica no jogo continuam questões experimentais.
