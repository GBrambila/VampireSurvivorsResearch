# Deep Sets V1 no PPO

`ppo.architecture = "deep_sets"` seleciona a Deep Sets V1. A MLP 64×64 do experimento histórico continua sendo resolvida como `mlp` quando o metadado está ausente. A Deep Sets usa a observação v2 de 5.816 valores com `common_limit=32`, a política categórica de nove ações do SB3 e dois extratores independentes, um por ramo. Na bancada de 16.384 transições, atingiu **448,69 transições/s**, frente a **807,67 transições/s** da MLP medida na mesma sessão. O experimento de aprendizado de um milhão de transições fica a cargo do usuário. [Preparação e diagnóstico da MLP](../../RL_ARCHITECTURE_REPORT.md)

## Rede e layout

O extrator recebe um tensor `float32` de forma `(B, 5816)`. `Encoder.specification()` fornece as formas e os offsets, além de identificar pela descrição dos campos o valor e a máscara de `distance_u`. Cada projeção recebe os valores já normalizados e as máscaras escalares originais das linhas usadas. As linhas dos conjuntos têm a presença como último canal. O extrator resolve as fatias ao ser construído. `B` pode ser 1 ou o tamanho do lote de coleta ou otimização. [Encoder](../../src/vs_sim/research/encoder.py)

| Grupo | Entrada por observação | Encoder por ramo | Saída |
| --- | ---: | --- | ---: |
| Comuns | `32 × 53` | `53 → 32 → 32`, compartilhado com prioritários | 66 |
| Prioritários | `16 × 53` | A mesma projeção dos comuns | 66 |
| Gemas | `25 × 7` | `7 → 16 → 16` por linha | 33 |
| Regiões | `32 × 91` | `91 → 32 → 16` por região, concatenadas em ordem | 512 |
| Global | `1 × 127` | `127 → 64 → 32` | 32 |
| Arma e geometria | `1 × 21` e `3 × 9` | `48 → 32 → 16` | 16 |
| Passivos | `2 × 5` | `10 → 16 → 8` | 8 |
| **Concatenação** | | | **733** |

- Comuns e prioritários são codificados em um lote conjunto por ramo. A divisão em dois conjuntos ocorre antes da redução. Cada resumo contém média e máximo mascarados de 32 canais, `presentes/capacidade` e a menor distância normalizada conhecida. O mínimo exige validade e presença. A sentinela é `-1`, inclusive quando existem entidades sem distância conhecida.
- Gemas têm média e máximo mascarados de 16 canais e `presentes/25`. A regra do encoder pode publicar uma gema extra pelo valor, e a rede processa todos os membros da lista, incluindo essa gema em qualquer posição. Comuns usam o `common_limit` da especificação como denominador e prioritários usam 16.
- Conjuntos vazios produzem média, máximo e contagem zero. A presença exclui padding na projeção e nas reduções. `amax` exclui o padding mesmo quando os embeddings presentes são negativos e distribui gradientes entre máximos empatados.
- Regiões preservam `anel × 8 + setor`, com setores a partir do norte, em sentido horário. São 32 embeddings concatenados até a fusão. A linha completa preserva a validade de contagens zero quando a presença da região é zero. Os retângulos do Whip seguem a ordem dos golpes. AmountCharm e ArmorCharm seguem seus slots fixos, com canais distintos para ausência conhecida e valor indisponível.
- `share_features_extractor=False` cria duas redes completas. Cada uma termina na concatenação de 733 canais. O `MlpExtractor` nativo executa `733 → 128 → 128` por ramo, seguido de `128 → 9` logits no ator e `128 → 1` no crítico. As duas projeções de cada encoder e as duas camadas de fusão usam `Tanh`. O SB3 aplica sua inicialização ortogonal e constrói a distribuição categórica. `hidden_layers` continua configurando apenas a MLP.

| Medida da Deep Sets | Ator | Crítico | Total |
| --- | ---: | ---: | ---: |
| Parâmetros treináveis | 130.961 | 129.929 | 260.890 |
| MACs lineares por observação | 373.200 | 372.176 | 745.376 |

As contagens vêm dos parâmetros e das formas das entradas em cada `Linear` executada. Os MACs incluem todos os slots com limite 32. Máscaras, reduções, ativações e despacho do PyTorch acrescentam custo. A separação entre a projeção por linha (`enemy_encoder`, `gem_encoder`) e as reduções permite acessar os embeddings individuais em uma extensão futura. As entradas globais, de arma e de regiões têm projeções próprias. [Extrator](../../src/vs_sim/research/deep_sets.py) · [Seletor](../../src/vs_sim/research/architecture.py)

## Invariância, treinamento e checkpoints

As permutações deslocaram linhas completas, incluindo presença e validade. Cada caso sintético inclui conjuntos com padding, lotados e vazios. O caso de prioritários inclui vários chefes. O checkpoint usado para a medição foi o passo 1.536 do smoke paralelo. As 1.024 observações reais são da captura anterior com seeds 2001–2005. [Testes específicos](../../tests/test_rl_deep_sets.py)

| Linhas permutadas | Observações | Máx. \|Δ probabilidade\| | Máx. \|Δ valor\| | Máx. \|Δ gradiente\| | Argmax diferentes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Comuns, sintéticas | 3 | 0 | 2,38 × 10⁻⁷ | 4,77 × 10⁻⁷ | 0 |
| Prioritários, sintéticas | 3 | 0 | 0 | 4,77 × 10⁻⁷ | 0 |
| Gemas, sintéticas | 3 | 0 | 2,38 × 10⁻⁷ | 4,77 × 10⁻⁷ | 0 |
| Três conjuntos, sintéticas | 3 | 0 | 2,38 × 10⁻⁷ | 4,77 × 10⁻⁷ | 0 |
| Três conjuntos, reais | 1.024 | 4,47 × 10⁻⁸ | 9,54 × 10⁻⁷ | — | 0 |

Os testes também verificam uma entidade presente, distâncias indisponíveis, campos parcialmente válidos, embeddings negativos, padding arbitrário, máscaras de regiões e passivos presentes e ausentes, geometria ordenada e gradientes finitos. A troca de regiões desloca seus embeddings dentro dos 512 canais. A troca de retângulos ou passivos muda a representação do bloco correspondente. Batches individuais e múltiplos passaram com `common_limit` 1, 16, 32, 64 e 128. A dimensão final é 733 em todos esses layouts. O espaço de entrada e a especificação gravada vinculam cada checkpoint a seu limite de comuns.

- **Treinamento e retomada.** O smoke serial executou 128 transições. O paralelo usou quatro processos e publicou 0, 512, 1.024 e 1.536, com duas retomadas de 512 e continuidade exata dos hashes dos pesos nas fronteiras. Em teste automatizado, os dois extratores tiveram parâmetros atualizados. Um processo Python novo reproduziu exatamente as probabilidades e os valores salvos. A verificação imediatamente antes da primeira atualização da retomada encontrou o mesmo Adam, pesos e contador de atualizações. O contador de transições e os cursores de seeds avançaram segundo os manifestos.
- **Transferência na troca de recompensa.** A operação copia extrator do ator, rede de fusão do ator e cabeça de ações. O teste compara os três componentes com a origem e o crítico com uma inicialização nova na mesma seed. O Adam da nova etapa começa vazio. A compatibilidade é verificada antes da cópia e a retomada exige a mesma arquitetura do checkpoint. [Teste de etapa de recompensa](../../tests/test_rl_training.py)
- **Avaliação e viewer.** A CLI avaliou o melhor checkpoint nas cinco seeds de desenvolvimento em modo determinístico e estocástico. Os retornos médios foram 90,83 e 45,12 e as sobrevidas médias foram 68,27 s e 11,19 s. O viewer em SDL `dummy` executou ações com `LATEST` (1.536), `BEST` (1.024), `HISTORICAL` (512) e voltou a `LATEST`, com seed 2001. O smoke serve para verificar operação e aprendizado do otimizador.
- **MLP histórica.** `step-06085120` e `step-06999040` carregaram como MLP. A inferência e a leitura pelo treinador reproduziram as probabilidades e valores das 1.024 entradas de referência com erro máximo zero em ambos os checkpoints. O SHA-256 do estado do Adam coincidiu com a captura anterior em cada caso. Os hashes dos arquivos históricos e dos manifestos também coincidiram. [Carregamento](../../src/vs_sim/research/checkpoint.py)

A suíte completa passou de 537 para **554 testes aprovados**, com a mesma falha de `test_full_horizon_profiles_differ_only_in_xp_reward` em ambas as execuções. O teste espera `raw_xp=0.50` no perfil `rl_ppo_315s_xp050.json`, cuja edição local tem `raw_xp=10.0`. [Teste do perfil](../../tests/test_rl_experiment.py)

## Benchmark em CPU

Windows 11, Ryzen 5 5600, Python 3.12.6, PyTorch 2.7.1+cpu e SB3 2.7.1. Os dois modelos partiram de uma inicialização com seed neural 7123 e a mesma partição das seeds de treino 1000–1999. Quatro processos `spawn` coletaram 128 passos cada, com 32 rollouts de 512 transições, minibatch 128 e quatro épocas. PyTorch intraop, interop e as bibliotecas numéricas ficaram em uma thread por processo. O cenário resolvido é o do melhor checkpoint histórico (`361f86aa9569e640fa306d960c4fd088eb072fca35b8777a5052a9aa733ccb9e`). O monitor térmico padrão reportou o CSV indisponível e continuou conforme o procedimento do projeto. [Bancada paralela](../../src/vs_sim/research/parallel_bench.py) · [Referência histórica](../../RL_ARCHITECTURE_REPORT.md#benchmark-e-testes)

| Medida | MLP histórica | MLP nesta sessão | Deep Sets V1 |
| --- | ---: | ---: | ---: |
| Parâmetros treináveis | 753.546 | 753.546 | 260.890 |
| Transições e rollouts | 16.384 / 32 | 16.384 / 32 | 16.384 / 32 |
| Aprendizado ativo | 19,86 s | 20,29 s | 36,52 s |
| Coleta | 14,47 s | 15,04 s | 22,11 s |
| Passos dos ambientes durante a coleta | 11,15 s | 11,97 s | 12,07 s |
| Otimização | 5,38 s | 5,24 s | 14,40 s |
| Tempo com montagem e fechamento | 25,32 s | 25,10 s | 41,21 s |
| Transições/s durante aprendizado | 825,17 | 807,67 | 448,69 |
| Transições/s com montagem e fechamento | 647,20 | 652,66 | 397,56 |
| Transições/s desde o início do comando | 583,48 | 598,01 | 376,67 |
| Pico amostrado de working sets (MiB) | 1.311,08 | 1.310,91 | 1.318,09 |
| Pico amostrado de commit privado (MiB) | 1.199,15 | 1.198,54 | 1.207,96 |
| Ticks simulados (`dt = 1/60 s`) | — | 65.362 | 65.360 |
| Segundos simulados somados | — | 1.089,37 s | 1.089,33 s |
| Maior tempo simulado em um episódio | — | 18,23 s | 24,42 s |
| `model.zip` com Adam (bytes) | 9.275.751 no melhor | Mesmo checkpoint para inferência | 3.459.485 no passo 1.536 |

Os picos de memória somam o processo principal e os quatro workers. Os dois treinos da bancada ficaram na primeira onda de 0–60 s. A comparação de inferência reutilizou as mesmas observações reais e a função `inference_benchmark` do diagnóstico preparatório. Cada caminho fez 64 chamadas de aquecimento e 24 repetições de 64 chamadas medidas por tamanho de batch, com PyTorch em uma thread. As medidas abaixo estão em µs por batch. O caminho de distribuição e crítico começa com o tensor pronto. `predict` inclui a conversão da observação e a ação retornada. [Bancada de inferência](../../scripts/diagnose_ppo.py)

| Caminho | Batch | MLP histórica, média | MLP nesta sessão, média / mediana / P95 | Deep Sets V1, média / mediana / P95 |
| --- | ---: | ---: | ---: | ---: |
| `predict` determinístico | 1 | 230,3 | 223,9 / 220,0 / 249,9 | 891,7 / 887,0 / 934,2 |
| `predict` determinístico | 4 | 282,7 | 275,5 / 274,2 / 284,0 | 1.052,5 / 1.049,6 / 1.082,3 |
| Distribuição e crítico | 1 | 203,7 | 194,4 / 193,7 / 203,2 | 1.269,0 / 1.269,7 / 1.299,1 |
| Distribuição e crítico | 4 | 301,2 | 286,6 / 286,6 / 293,1 | 1.564,6 / 1.558,8 / 1.612,8 |

A primeira medição da Deep Sets atingiu 434,70 transições/s. O profiler mostrou custo de fatiamento, máscaras e cópias no batch 4 e de operações lineares, `Tanh` e máscaras no forward e backward do batch 128. A versão final usa fatias pré-calculadas para os grupos adjacentes, compartilha a preparação de máscaras e distâncias dos inimigos e reduz cópias na agregação. Os tamanhos, ativações e regras de redução seguem a especificação da V1. A diferença para a MLP motivou a repetição contemporânea de controle. O tempo dos ticks dos ambientes foi próximo, enquanto a otimização ficou 2,75× mais longa e o throughput ativo ficou 44,4% menor. Os lotes pequenos despacham mais operações de projeção e redução, mesmo com menos parâmetros e um total similar de MACs lineares.

**Duração estimada.** A 448,69 transições/s, o primeiro orçamento ocupa cerca de **37,1 minutos de aprendizado ativo**. Montagem, checkpoints, avaliações a cada 120 s de treino e episódios que alcancem ondas mais densas acrescentam tempo de parede. Se o custo em CPU limitar o experimento, vale medir o custo regional em batches de otimização e testar o pooling em isolamento antes de considerar uma variante mais estreita com identificador próprio. O treino curto valida a infraestrutura. Eficiência amostral, sobrevivência e kiting exigem comparar curvas de aprendizado com os mesmos orçamentos, seeds e cenários. O truncamento por alcance, a disponibilidade de campos e as ondas tardias continuam relevantes para essa comparação.

## Iniciar os experimentos

Na raiz do projeto, exporte apenas o cenário e a configuração efetiva do melhor checkpoint histórico para uma pasta nova. Isso recupera o horizonte de 315 s, os upgrades `prefer_slash`, quatro ticks a 60 Hz por decisão, `common_limit=32`, os pesos de recompensa `0,1 × segundos ativos + 10 × XP bruto − 2 em caso de morte` e as seeds originais. A taxa constante será `0.0001`, com `gamma=0.995`, `gae_lambda=0.95`, entropia `0.01` e clip `0.2` do SB3. A exportação cria somente os dois JSON de entrada.

```powershell
$py = '.\.venv\Scripts\python.exe'
$source = 'runs/rl-315s-xp1000-lr0001/checkpoints/step-06085120/manifest.json'
$work = 'reports/rl-deep-sets-input'
$deep = 'runs/rl-315s-deepsets-xp1000-lr0001'
$control = 'runs/rl-315s-mlp-control-xp1000-lr0001'

@'
import json
from pathlib import Path
import sys

manifest = json.loads(Path(sys.argv[1]).read_bytes())
work = Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=False)
for key in ("scenario", "experiment"):
    (work / f"{key}.json").write_text(json.dumps(manifest[key], indent=2, ensure_ascii=False), encoding="utf-8")
'@ | & $py -B - $source $work

& $py -B -m vs_sim.research.train --config "$work/scenario.json" --experiment "$work/experiment.json" `
    --output $deep --architecture deep_sets --learning-rate 0.0001 --transitions 1000000 `
    --n-envs 4 --rollout-transitions 512 --batch-size 128
```

O treinador agenda 1.953 rollouts completos, ou 999.936 transições. Cada processo coleta 128 passos por rollout. `--resume $deep` retoma o orçamento restante a partir do latest. Passe `--transitions` para acrescentar outro orçamento depois de completar o anterior.

```powershell
& $py -B -m vs_sim.research.train --resume $deep
& $py -B -m vs_sim.research.evaluate --run $deep --split development --inference both --only-agent
& $py -B -m vs_sim.viewer --follow $deep --seed 2001
```

No viewer, `L` seleciona latest, `B` seleciona best, `[` e `]` navegam pelo histórico e `R` reinicia com a seleção atual. Para iniciar a MLP de controle com pesos novos, use os mesmos JSON exportados e uma pasta de saída própria.

```powershell
& $py -B -m vs_sim.research.train --config "$work/scenario.json" --experiment "$work/experiment.json" `
    --output $control --architecture mlp --learning-rate 0.0001 --transitions 1000000 `
    --n-envs 4 --rollout-transitions 512 --batch-size 128
```

### Retomar a Deep Sets com oito ambientes

No benchmark de CPU com 16.384 transições, a Deep Sets passou de 448,69 transições/s com quatro ambientes para 630,00 com oito, ganho de 40,4% no tempo de aprendizado ativo. O rollout total de 512, o minibatch de 128 e as quatro épocas foram mantidos. [Benchmark com oito ambientes](../../reports/rl-deep-sets-input/parallel-deepsets-8.json)

Para levar a run de 99.840 a 999.936 transições acumuladas, execute na raiz do projeto.

```powershell
.\.venv\Scripts\python.exe -m vs_sim.research.train `
    --resume runs/rl-315s-deepsets-xp1000-lr0001 --n-envs 8 --transitions 900160
```

O treinador usa o checkpoint mais recente, na mesma pasta, e arredonda o orçamento adicional para 900.096 transições em rollouts completos. São 64 passos por ambiente em cada rollout. Pesos, Adam e taxa `0.0001` continuam a partir do checkpoint. A redistribuição das seeds e os trechos mais curtos mudam a trajetória de aprendizado. [Retomada e seeds](../../docs/RL_CPU_PARALLEL.md#rollout-e-retomada)

O smoke da CLI usou uma cópia temporária da run de 99.840 passos. Cada retomada 4→8, 8→4 e 4→4 executou um rollout. A cópia terminou com 101.376 passos e os hashes dos 11 arquivos da origem permaneceram iguais. Os testes automatizados comparam todos os tensores da política e o estado do Adam antes da primeira atualização de cada retomada e exercitam a redistribuição após voltas desiguais das partições. [Testes de paralelismo](../../tests/test_rl_parallel.py)

## Reproduzir as verificações

Os dados brutos desta sessão ficaram em `reports/rl-deep-sets-v1`, incluindo `parallel-deep_sets.json`, `parallel-mlp.json`, `measurements.json` e `viewer.json`. Use os mesmos JSON exportados acima para repetir a bancada com caminhos novos. O manifesto registra a arquitetura em `architecture` e `experiment.ppo.architecture`. O carregador valida a classe do extrator e as opções neurais salvas pelo SB3 contra o manifesto. `deep_sets` identifica exatamente esta estrutura e uma arquitetura com formatos diferentes deve ter um novo identificador.

```powershell
foreach ($arch in ('deep_sets', 'mlp')) {
    & $py -B -m vs_sim.research.parallel_bench --config "$work/scenario.json" --experiment "$work/experiment.json" `
        --architecture $arch --n-envs 4 --transitions 16384 --rollout-transitions 512 `
        --batch-size 128 --max-wall-seconds 60 --output "$work/parallel-$arch.json"
}
& $py -B -m pytest
```

Para repetir a inferência, use `inference_benchmark(load_policy(checkpoint), vectors, thermal.poll)` de `scripts/diagnose_ppo.py` com `vectors` de `reports/rl-architecture/before-complete.npz`. A função mede `predict` e distribuição mais crítico nos batches 1 e 4. A referência em que se baseia a regressão histórica está documentada no relatório preparatório. [Reprodução da captura](../../RL_ARCHITECTURE_REPORT.md#reprodução)

### Arquivos da implementação

- `deep_sets.py` implementa projeções, reduções e integração dos grupos. `architecture.py` configura o SB3 e copia os parâmetros do ator na etapa de recompensa. [Extrator](../../src/vs_sim/research/deep_sets.py) · [Seletor](../../src/vs_sim/research/architecture.py)
- `checkpoint.py` valida opções de rede e especificação na leitura. `train.py` expõe arquitetura e taxa inicial na CLI. `parallel_bench.py` seleciona arquitetura e mede os ticks efetivos e o tempo simulado. [Checkpoint](../../src/vs_sim/research/checkpoint.py) · [Treinador](../../src/vs_sim/research/train.py) · [Bancada](../../src/vs_sim/research/parallel_bench.py)
- `test_rl_deep_sets.py`, `test_rl_training.py` e `test_rl_parallel.py` cobrem a nova rede, treinamento e retomada, transferência e medições. `README.md` aponta para este relatório. [Rede e serialização](../../tests/test_rl_deep_sets.py) · [Treino e transferência](../../tests/test_rl_training.py) · [Paralelismo](../../tests/test_rl_parallel.py)
