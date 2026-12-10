# Desempenho do simulador e do PPO

A revisão de contato `f6a4e55` foi usada como base em `research/rl-performance-v1`. O fator de aceleração mediano da simulação, observação e encoder foi **1,22×** em dez cenários curtos, com faixa de **1,13× a 1,50×**. Trinta janelas produziram hashes idênticos de trajetória e tensor. F continuava treinando no worktree congelado `c7797da` e publicou 2.338.816 transições na leitura registrada. A comparação paralela do PPO fica para depois de F, com leitura térmica atual. [Medições e estimativas](../../../reports/rl-performance-v1/optimization-summary.json)

## O que o histórico de F mede

No primeiro intervalo foram **483,5 transições/s**, ante **272,9** no intervalo que terminou em 2.033.152. A mediana dos dez intervalos até 2.136.064 foi **286,2 transições/s**. A taxa cumulativa naquele ponto era **313,2 transições/s**. As taxas são calculadas das diferenças de transições e tempo ativo entre publicações. O diário registra tempo de treino e inferência de desenvolvimento, sem subdividir coleta, otimização, espera dos workers ou contato físico no treino. A maior exposição às ondas densas é uma hipótese compatível com o perfil de custo. A série disponível não permite quantificar sua contribuição à queda. [Histórico e hash do prefixo](../../../reports/rl-performance-v1/bottlenecks.json)

Até aquele passo, as **59 avaliações** consumiram **3.174,0 s**, com mediana de **51,6 s**, ante **6.819,5 s** de treino ativo. As partidas de desenvolvimento representam **31,8%** da soma desses dois cronômetros, com aproximadamente **213,7 transições/s** incluindo o tempo dos episódios avaliados. Publicação, montagem e gravação acrescentam tempo fora desse cálculo. Cada avaliação mantém as cinco seeds 2001–2005, decisão determinística e as mesmas métricas defensivas. A coleta aguarda enquanto as seeds são executadas em série. Distribuir cinco episódios independentes após medir capacidade de CPU e RAM é uma opção de comparação. A frequência histórica de 120 s ativos e os marcos do manifesto permanecem disponíveis. [Treinador](../../../src/vs_sim/research/train.py)

Os benchmarks longos históricos com 131.072 transições registraram **393,7** e **756,6 transições/s no comando** com um e quatro ambientes. Eram execuções MLP sem avaliações. Na bancada V2-G anterior com 8.192 transições, quatro e oito ambientes registraram **318,7** e **417,2 transições/s ativos**. Os picos amostrados da soma de working sets foram **1.323 MiB** e **2.278 MiB**. Com oito ambientes, a otimização consumiu **10,85 s** dos 19,64 s ativos e o resíduo vetorial foi **0,83 s**. A carga durou até a segunda onda. F usa políticas, densidades e física de coleta próprias, sob randomização por episódio. [Benchmarks históricos](../../../reports/rl-performance-v1/bottlenecks.json) · [Paralelismo](../../../docs/RL_CPU_PARALLEL.md) · [Deep Sets V2-G](../../../RL_DEEP_SETS_V2_G.md)

## Onde o tempo é gasto

Foram construídos estados a partir das espécies, drops, offsets, raios e eventos da configuração calibrada. As cargas reproduzem os marcos de fase em um processo com uma thread numérica, seed 1000, seis decisões por janela e três repetições intercaladas. Cada decisão usa até quatro passos nominais de 1/60 s. As janelas incluem o cerco de 300 s e variam compactação, gemas e atividade do Whip. O Whip fornece retângulos de ataque, com zero projéteis balísticos nesse perfil. A captura de trajetórias contínuas controladas até 300 s está disponível separadamente para medir a distribuição produzida por uma partida. As janelas curtas são cargas de comparação, com populações escolhidas para cobrir estresse além dos episódios típicos.

| Fase | Inimigos | Gemas | Pares avaliados em seis decisões | Base, ms/decisão | Otimizado, ms/decisão | Aceleração |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 s | 32 | 8 | 1.322 | 3,49 | 2,43 | 1,43× |
| 60 s | 49 | 20 | 34.938 | 6,72 | 5,93 | 1,13× |
| 120 s | 80 | 40 | 35.474 | 7,44 | 6,11 | 1,22× |
| 180 s | 121 | 70 | 63.033 | 14,95 | 13,25 | 1,13× |
| 240 s | 156 | 110 | 64.819 | 14,40 | 11,22 | 1,28× |
| 300 s | 301 | 160 | 143.273 | 32,33 | 28,72 | 1,13× |

Com os mesmos 80 inimigos e 40 gemas aos 120 s, a carga mais espaçada avaliou **9.778** pares, ante **35.474** na carga compacta. O custo é linear na inclusão de entidades na grade e cresce com os pares dentro de cada célula e entre células vizinhas. Com muitas entidades concentradas, esse segundo termo pode crescer quadraticamente. Aumentar de 4 para 160 gemas com o mesmo arranjo de inimigos manteve os pares. A amostragem instrumentada registrou **6,7 → 10,6 ms** de custo próprio do censo regional nessas seis decisões. Aos 300 s, a separação respondeu por **55%** do custo próprio total instrumentado na base. O encoder e o censo também tiveram custo relevante. Os cronômetros de parede da tabela excluem a instrumentação, a clonagem, os hashes e a inferência neural. O processo intercalado atingiu **40,3 MiB** de working set de pico. F compartilhava a CPU e há dispersão entre repetições. [Distribuições, ticks, subpassos e perfil por função](../../../reports/rl-performance-v1/profiling-results.json)

Como estimativa condicional, se o caminho otimizado representar 40–60% do tempo ativo e a aceleração mediana se repetir, a taxa de 270 transições/s iria para **291–303 transições/s**. O efeito no treino completo, a fração de espera pelo worker mais lento e a temperatura ainda precisam da bancada pareada. O resíduo vetorial mede relógio de lote menos worker mais lento e inclui IPC, cópias, escalonamento e instrumentação. A bancada também registra a soma do tempo ocioso estimado dos demais workers. Um lote com oito vetores de 6.200 float32 carrega pelo menos 198.400 bytes de observação, além de terminais e metadados. Antes de adotar memória compartilhada ou código compilado, compare esse resíduo com separação, encoder, atualizações e avaliação. O PyTorch verificado é `2.7.1+cpu`, com CUDA indisponível. [Dados estruturados](../../../reports/rl-performance-v1/profiling-results.json)

## Otimizações

- A separação resolve offsets antes de visitar pares, opera em listas de candidatos por inimigo e reaproveita a lista de vizinhos quando a célula de cada entidade é igual à da iteração anterior. Mantém a ordem de iteração, os cálculos sobre posições correntes e o critério de encerramento. A contagem de pares conferiu em todas as cargas. [Separação](../../../src/vs_sim/spatial.py)
- O encoder reaproveita as flags categóricas e lê os momentos regionais em grupos. A escrita preserva tipos aceitos, recorte, arredondamento e máscaras. O censo mantém o acúmulo na mesma ordem e elimina o cálculo de espaçamento da amostra quando toda a população já cabe no orçamento. [Encoder](../../../src/vs_sim/research/encoder.py) · [Censo](../../../src/vs_sim/research/spatial_observation.py)

A versão 2 continua sendo a do encoder V2-G dos checkpoints históricos. A versão 3 conserva o contrato defensivo da revisão de contato, a folga e o fechamento com centros físicos. Os dois caminhos continuam passando pela mesma observação estruturada. A física legada fica disponível em `config/forest_rl_315s.json` e a corrigida em `config/forest_rl_contact_fidelity_v1.json`. A bancada resolve a correção sobre o cenário arquivado do checkpoint escolhido. Esse procedimento usa pesos e Adam como ponto inicial de uma medição descartável. A validação normal de retomada continua exigindo o cenário do manifesto. [Revisão de contato](../../calibration/rl-contact-fidelity-v1/REPORT.md)

## Verificação

- O recorte inicial passou com **112 testes**. A validação final passou com **294 testes em 13,60 s**. Foi deixado de fora o teste que cria oito workers para aprender com DR, além da suíte integral, enquanto F treinava. O teste novo do pipeline usou 16 transições seriais descartáveis, DR, duas atualizações, avaliações determinísticas nos passos 0, 8 e 16 e publicação e recarga dos checkpoints temporários.
- As **30 janelas pareadas** cobriram física corrigida com encoders 2 e 3 e física legada com encoder 2. Os hashes incluem snapshots dinâmicos, velocidade aplicada, próximo ID, RNG, spawns, eventos, danos, transições e recompensas, upgrades, observação estruturada e bytes do tensor. Os testes também verificaram máscaras com valores inválidos, semântica de rollout, serialização de uma fábrica do painel e interrupção da bancada no portão térmico.
- Foram abertos F `step-02276352`, E `step-02999808` e MLP `step-06085120` para inferência em **60 observações pareadas** nas duas físicas. Probabilidades, logits e valores do crítico foram idênticos bit a bit. Os hashes dos arquivos, dos pesos e do Adam foram conferidos antes e depois. As seeds finais 3001–3010 ficaram reservadas. [Testes](../../../tests/test_rl_performance_v1.py) · [Diferenças numéricas e hashes](../../../reports/rl-performance-v1/profiling-results.json)

## Rollout e desenho da bancada final

O campo `experiment.ppo.rollout_steps` é **agregado**. Confirmado nos manifestos de F, `training_execution.rollout_transitions=512` e `training_execution.n_steps=64` com oito ambientes. Com quatro são 128 passos por ambiente. Em ambos os casos o SB3 recebe lotes de 128 em quatro épocas, ou 16 minibatches por atualização completa. O trecho temporal passa de **8,53 s** com quatro ambientes a **4,27 s** com oito, antes de cortes por morte ou escolha. Partições de seeds, ordem das ações amostradas e fronteiras estimadas pelo crítico mudam. Para medir ganho de software, compare as duas revisões **dentro da mesma quantidade de ambientes**. [Configuração PPO](../../../src/vs_sim/research/experiment.py)

Seis e doze ambientes não dividem 512. A matriz de quatro, seis, oito e doze usa uma coleta congelada, com os mesmos 24 estados, ações determinísticas do ator, valor do crítico, física e orçamento agregados. Cada janela começa no mesmo estado, com HP controlado exclusivamente no painel. O hash é por janela, independente da divisão em lotes. O teste PPO mantém 512 e compara quatro e oito. A avaliação pareada usa passos fixos no início, meio e fim. O modo histórico usa a cadência original do manifesto. Repetir em ordem invertida ajuda a separar deriva térmica, aquecimento e carga de fundo.

A bancada registra tempo por decisão, vector step, rollout e atualização, inferência do ator e crítico, conversão de observações, operações de buffer e GAE, backward, Adam, callbacks, serialização dos checkpoints, avaliações e leitura térmica. Os tempos de função podem estar contidos em outros cronômetros. CPU e working sets incluem o processo principal e todos os workers amostrados. Use os hashes de pesos, Adam e avaliações para comparar execuções completas pareadas. O JSON identifica saídas interrompidas pelo motivo de parada. [Bancada](../../../scripts/benchmark_rl_performance.py)

## Reprodução no PowerShell

Na sessão dedicada, aponte para a venv existente e execute a partir do worktree de desempenho. Cada arquivo de saída deve ter um nome novo.

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$base = Join-Path $project 'runs\.worktrees\contact-fidelity-v1'
$opt = Join-Path $project 'runs\.worktrees\rl-performance-v1'
$py = Join-Path $project '.venv\Scripts\python.exe'
$report = 'reports/rl-performance-v1'
$f = Join-Path $project 'runs\rl-fresh-training\F-v2g-dr-v1'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
$config = 'config/forest_rl_contact_fidelity_v1.json'
$experiment = 'config/rl_ppo_fresh_v2g_xp050_gamma999.json'
Set-Location $opt
$env:PYTHONPATH = Join-Path $opt 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

& $py -B -m scripts.profile_rl_performance --config $config --experiment $experiment --seed 1000 --decisions 6 --repeats 3 --against-src (Join-Path $base 'src') --output "$report/repro-leve.json"
& $py -B -m pytest -p no:cacheprovider tests/test_rl_performance_v1.py tests/test_contact_fidelity.py tests/test_observation_v2.py tests/test_rl_encoder.py tests/test_sim.py tests/test_progression.py tests/test_research_episode.py tests/test_domain_randomization.py tests/test_attributes.py tests/test_validation.py tests/test_multiweapon.py -k 'not eight_workers'
```

Após F encerrar, confirme o checkpoint publicado e a leitura atual de **CPU (Tctl/Tdie)** no CSV de vírgula. Durante a implementação, o CSV apontava para **29/11/2026 às 13:42**, sem escrita recente. Uma tentativa de usar a pré-checagem do benchmark foi rejeitada pela revisão automática por risco de iniciar oito ambientes e concorrer com F. As medições paralelas ficaram pendentes. As proteções de 85 °C sustentados por 30 s e 90 °C em uma leitura do monitor continuam vigentes. A bancada definitiva também exige leitura recente antes da criação de workers e sai se a fonte ficar indisponível.

```powershell
$m = Get-Content -Raw -LiteralPath (Join-Path $f 'monitor.json') | ConvertFrom-Json
if ($m.status -ne 'completed' -or $m.stop_reason -ne 'transition_budget') { throw 'Aguarde F concluir seu orçamento.' }
$checkpoint = Join-Path $f $m.latest.checkpoint
& $py -B -m vs_sim.research.parallel_bench --checkpoint $checkpoint --n-envs 1 --check-thermal --hwinfo-csv $csv
```

Com leitura válida, execute os ensaios em sequência. O replay controlado usa HP elevado em memória somente para alcançar as fases finais. No PPO o HP é o do cenário, o DR e os cursores são os do manifesto e o checkpoint final temporário fica fora das runs históricas.

```powershell
$variants = @{ base = $base; opt = $opt }
$common = @('--f-run', $f, '--checkpoint', $checkpoint, '--hwinfo-csv', $csv, '--max-wall-seconds', '600')
foreach ($variant in @('base', 'opt')) {
    $env:PYTHONPATH = Join-Path $variants[$variant] 'src'
    & $py -B -m scripts.profile_rl_performance --config $config --experiment $experiment --source trajectory --seed 1000 --decisions 16 --repeats 3 --f-run $f --hwinfo-csv $csv --output "$report/replay-$variant.json"
    if ($LASTEXITCODE -ne 0) { throw "Replay interrompido em $variant" }
    foreach ($n in @(4, 8)) {
        & $py -B -m scripts.benchmark_rl_performance @common --mode ppo --n-envs $n --transitions 16384 --evaluation paired --output "$report/ppo-$variant-$n.json"
        if ($LASTEXITCODE -ne 0) { throw "PPO interrompido em $variant com $n ambientes" }
    }
    foreach ($n in @(4, 6, 8)) {
        & $py -B -m scripts.benchmark_rl_performance @common --mode panel --n-envs $n --output "$report/coleta-$variant-$n.json"
        if ($LASTEXITCODE -ne 0) { throw "Coleta interrompida em $variant com $n ambientes" }
    }
}
```

Para medir a cadência histórica, repita o comando PPO com `--evaluation historical`, `--transitions 65536`, limite de parede de 900 s em `$common` e novos nomes de saída. Para medir o mesmo workload na física arquivada, acrescente `--historical-scenario`. Use a condição corrigida em ambos os lados ao quantificar o ganho da otimização.

Doze ambientes ficam condicionados à margem observada nos resultados de oito, incluindo working set, utilização de CPU e temperatura. Com essa margem, use a mesma coleção de estados e orçamento.

```powershell
foreach ($variant in @('base', 'opt')) {
    $env:PYTHONPATH = Join-Path $variants[$variant] 'src'
    & $py -B -m scripts.benchmark_rl_performance @common --mode panel --n-envs 12 --allow-12 --output "$report/coleta-$variant-12.json"
    if ($LASTEXITCODE -ne 0) { throw "Coleta interrompida em $variant com 12 ambientes" }
}
```
