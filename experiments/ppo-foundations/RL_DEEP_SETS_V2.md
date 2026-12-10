# Deep Sets V2 contextualizada no PPO

`--architecture deep_sets_contextual` seleciona a V2. Os identificadores `deep_sets` e `mlp` continuam selecionando a V1 e a MLP histórica. O diagnóstico que motivou a V2 encontrou o atacante na observação individual em 5.917 contatos com perda de HP. Para o XP10 best determinístico, a mediana de TV foi 0,00055 ao girar a ameaça dentro do mesmo setor e 0,273 ao cruzar a fronteira. A V2 permite aprender relações entre cada ameaça e o estado do personagem e do Whip antes da agregação. A comparação de aprendizado ainda precisa verificar se essa hipótese reduz dano evitável mantendo a coleta de XP. [Diagnóstico de sobrevivência](../../reports/rl-survival-diagnostics/REPORT.md) · [Deep Sets V1](RL_DEEP_SETS.md)

## Rede e fluxo de tensores

O extrator lê a especificação de `Encoder` uma vez na construção. Com `common_limit=32`, a entrada é `(B, 5816)`. `B` é o tamanho do lote. O quadro descreve um ramo. O ator e o crítico têm instâncias e pesos independentes.

| Etapa | Operação | Saída |
| --- | --- | ---: |
| Inimigos | Comuns e prioritários em um lote `(B, 48, 53)`, encoder compartilhado `53 → 32 → 32` | `(B, 48, 32)` |
| Global | `127 → 64 → 32` | `(B, 32)` |
| Arma e geometria do Whip | `48 → 32 → 16` | `(B, 16)` |
| Contexto | Concatenação das duas últimas saídas | `(B, 48)` |
| Contextualização | `hᵢ + MLP([hᵢ, c])`, com `80 → 32 → 32` e `Tanh` nas duas camadas | `(B, 48, 32)` |
| Comuns e prioritários | Agregação separada em média, máximo, contagem normalizada e menor distância válida | `(B, 66)` por conjunto |
| Demais ramos | Gemas 33, regiões em ordem 512, global 32, arma 16 e passivos 8 | `(B, 601)` |
| Fusão | Concatenação de 733 canais e MLP nativa `733 → 128 → 128` | `(B, 128)` |
| Cabeças | Distribuição categórica de nove ações e estimativa de valor | `(B, 9)` e `(B, 1)` |

A primeira `Linear` contextual armazena um único peso `32 × 80`, inicializado ortogonalmente pelo SB3. No forward, sua projeção se decompõe em `Wₕ hᵢ + (W꜀ c + b)`. O contexto é projetado uma vez e somado com broadcasting. A segunda `Linear` transforma cada linha após o primeiro `Tanh`. As duas projeções são matematicamente equivalentes à multiplicação sobre a concatenação explícita. Os testes conferem saídas e gradientes contra essa forma. `enemy_encoder` dá acesso ao embedding individual original. `enemy_embeddings()` devolve os embeddings efetivamente usados no pooling de comuns e prioritários. [Extrator](../../src/vs_sim/research/deep_sets.py) · [Seletor do PPO](../../src/vs_sim/research/architecture.py)

A presença filtra o padding antes do encoder individual e nas reduções. O contexto pode produzir uma ativação em um slot ausente, mas as reduções mascaradas excluem esse slot. Um conjunto vazio produz médias, máximos e contagem zero e distância `−1`. A menor distância vem do campo original e exige presença e validade. A contagem usa a capacidade de cada conjunto. A V2 preserva layout, máscaras, regiões, ordem do Whip, slots fixos de passivos e o pooling das gemas da V1. Os layouts com limites de comuns entre 1 e 128 usam o mesmo extrator, com espaços de observação vinculados ao respectivo checkpoint. [Contrato de observação](RL_DEEP_SETS.md#rede-e-layout)

| Medida por observação | V1 ator | V1 crítico | V1 total | V2 ator | V2 crítico | V2 total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parâmetros treináveis | 130.961 | 129.929 | 260.890 | 134.609 | 133.577 | 268.186 |
| MACs lineares com todos os slots | 373.200 | 372.176 | 745.376 | 473.040 | 472.016 | 945.056 |

O aumento medido é de 7.296 parâmetros (**2,8%**) e 199.680 MACs (**26,8%**). Cada ramo acrescenta `2 × 48 × 32 × 32 + 48 × 32 = 99.840` MACs com a decomposição. A concatenação materializada seguida de `Linear(80, 32)` levaria o total a 1.089.440 MACs nos dois ramos. As contagens foram conferidas com os parâmetros e as formas que passam pelas projeções. Ativações, somas residuais, máscaras e pooling têm custos adicionais.

## Invariância e compatibilidade

As medições usaram a V2 após 16.384 transições da bancada. As três observações sintéticas incluem conjuntos lotados, vazios e parcialmente preenchidos, com vários prioritários. As permutações moveram linhas completas, inclusive entre slots ocupados e padding. As 1.024 observações reais vêm das seeds 2001–2005, da captura preparatória. [Testes de rede](../../tests/test_rl_deep_sets.py) · [Medições](../../reports/rl-deep-sets-v2-validation/final/invariance.json)

| Permutação | Observações | Máx. Δ probabilidade | Máx. Δ valor | Máx. Δ gradiente de parâmetros | Mudanças de argmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comuns | 3 sintéticas | 2,24 × 10⁻⁸ | 0 | 9,54 × 10⁻⁷ | 0 |
| Prioritários | 3 sintéticas | 1,49 × 10⁻⁸ | 9,54 × 10⁻⁷ | 4,77 × 10⁻⁷ | 0 |
| Gemas | 3 sintéticas | 2,24 × 10⁻⁸ | 0 | 4,77 × 10⁻⁷ | 0 |
| Três conjuntos | 3 sintéticas | 2,24 × 10⁻⁸ | 9,54 × 10⁻⁷ | 4,77 × 10⁻⁷ | 0 |
| Três conjuntos | 1.024 reais | 5,96 × 10⁻⁸ | 1,91 × 10⁻⁶ | — | 0 |

- **Interação contextual.** O teste com pesos controlados aplica a mesma mudança de contexto a embeddings diferentes. O canal ativo muda cerca de 0,32145 para uma entidade e 0,04568 para a outra. Alterar uma entidade muda sua própria representação, mantendo a da outra. Os demais canais preservam o embedding original pela conexão residual. Hooks confirmam uma chamada por ramo dos encoders de inimigos, global e arma, e uma única transformação dos 48 slots em conjunto.
- **Máscaras e gradientes.** As verificações cobrem uma entidade, capacidade máxima, padding com `NaN`, contexto não nulo com conjuntos vazios, embeddings negativos, distância desconhecida e campos parcialmente válidos. Saídas e gradientes são finitos. As regiões preservam contagens válidas mesmo com presença zero. Os testes passam com `common_limit` 1, 16, 32, 64 e 128.
- **PPO e retomada.** O teste serial instrumenta os oito tensores de parâmetros contextuais, quatro por ramo. Todos recebem gradientes finitos e não nulos em pelo menos um minibatch e mudam após o PPO. Um novo processo Python reproduz probabilidades e valores do checkpoint com erro zero. Antes da primeira atualização na retomada, pesos, Adam e contador de atualizações coincidem com o checkpoint. Os cursores e contador de transições avançam após outro rollout.
- **Transferência do ator.** Na etapa de recompensa V2, o teste parte de um ator cujo encoder contextual já mudou pelo treino. Todos os parâmetros do ator, incluindo o encoder contextual, coincidem com os do pai. O crítico coincide com sua inicialização nova e o Adam começa vazio. Testes rejeitam V1 ↔ V2 e retomadas com layout divergente. [Etapas de recompensa](../../tests/test_rl_training.py)
- **Regressão histórica.** XP10 best e latest e XP1 latest da V1, mais best e final da MLP, reproduziram probabilidades, log-probabilidades e estimativas de valor com erro máximo **zero** nas 1.024 observações. Os hashes do Adam, manifestos e arquivos `model.zip` coincidiram antes e depois. [Regressão](../../reports/rl-deep-sets-v2-validation/final/regression.json)

O smoke da CLI fez 128 transições em série. Com oito ambientes, publicou 0, 512, 1.024 e 1.536 em três sessões, com duas retomadas e continuidade dos hashes de pesos nas fronteiras. A avaliação headless executou os dois modos nas cinco seeds 2001–2005 sobre o best de 1.024. O viewer, com SDL `dummy` e seed 2001, executou ações com latest 1.536, best 1.024, histórico 512 e latest de novo. [Avaliação](../../reports/rl-deep-sets-v2-validation/final/evaluation-development.json) · [Viewer](../../reports/rl-deep-sets-v2-validation/final/viewer.json)

O smoke do diagnóstico selecionou apenas o checkpoint V2 de 1.024 e a seed 2101. Os dois modos produziram 10 estados contrafactuais, todos verificados na transição original e na sequência de ações da janela curta. O diagnóstico e o agregador concluíram com pesos, Adam e arquivos de origem intactos. A medição de canais máximos usa os embeddings pré-pooling efetivos de cada versão. [Resumo do smoke](../../reports/rl-deep-sets-v2-validation/final/survival/summary.json)

A suíte completa teve **577 testes aprovados e uma falha**. A falha já aparecia antes da implementação. `test_full_horizon_profiles_differ_only_in_xp_reward` espera `raw_xp=0.50` em `config/rl_ppo_315s_xp050.json`, cuja edição local preservada usa `10.0`. [Teste do perfil](../../tests/test_rl_experiment.py)

## Benchmark contemporâneo com oito ambientes

Windows 11, Ryzen 5 5600, Python 3.12.6, PyTorch 2.7.1+cpu e SB3 2.7.1. Cada medição usa 16.384 transições, 32 rollouts de 512, 64 decisões por ambiente, minibatch 128 e quatro épocas. São oito processos de coleta `spawn` e o processo principal, com uma thread numérica por processo. Cenário, perfil XP10 e partições de seeds são os dos comandos desta página. Os dois manifestos registram o cenário resolvido `361f86aa9569e640fa306d960c4fd088eb072fca35b8777a5052a9aa733ccb9e`. A seed neural 7123 reproduz a inicialização de cada arquitetura. A inclusão do módulo contextual muda a sequência de inicialização dos tensores. O monitor térmico seguiu seu comportamento normal com a fonte CSV indisponível. [Bancada paralela](../../src/vs_sim/research/parallel_bench.py)

| Medida | V1 | V2 |
| --- | ---: | ---: |
| Aprendizado ativo | 36,03 s | 35,73 s |
| Coleta | 17,04 s | 15,80 s |
| Passos vetorizados dos ambientes | 9,17 s | 8,16 s |
| Tempo no caminho crítico dos workers | 7,41 s | 6,84 s |
| Otimização | 18,99 s | 19,93 s |
| Montagem, aprendizado e fechamento | 45,43 s | 43,43 s |
| Transições/s de aprendizado ativo | 454,67 | 458,53 |
| Transições/s com montagem e fechamento | 360,64 | 377,23 |
| Pico amostrado de working sets | 2.259,81 MiB | 2.264,70 MiB |
| Pico amostrado de commit privado | 2.055,81 MiB | 2.061,40 MiB |
| Ticks simulados a 1/60 s | 65.361 | 65.367 |
| Segundos simulados somados | 1.089,35 s | 1.089,45 s |
| Maior tempo em um episódio | 16,48 s | 16,77 s |
| `model.zip` com Adam | 3.586.970 bytes | 3.684.913 bytes |

O tempo de passos vetorizados inclui espera e IPC. O caminho crítico soma o maior tempo de worker por decisão e inclui o avanço do simulador, a observação, o encoder e eventuais resets. A memória soma os valores amostrados do processo principal e dos oito workers. O checkpoint opcional foi gravado após os cronômetros de aprendizado e fechamento. Ambas as execuções ficaram na primeira onda.

Na primeira medição do mesmo processamento neural, na ordem V1–V2, as taxas foram 610,87 e 548,99 transições/s e a otimização durou 14,46 e 17,02 s. A medição da tabela inverteu a ordem. O maior tempo de otimização da V2 se repetiu, com aumentos de **4,9% a 17,7%**. A dispersão observada no tempo total impede atribuir um ganho de throughput à V2. A decomposição do produto contextual evita replicar 48 canais por slot e concentra o trabalho adicional em duas projeções por entidade e seus gradientes.

As latências abaixo vêm dos checkpoints contemporâneos, sobre as mesmas observações reais. Cada tamanho usa 64 chamadas de aquecimento e 24 repetições de 64 chamadas medidas. `predict` inclui a conversão da entrada e a ação de saída. Os demais caminhos começam com o tensor pronto. Unidades em ms por lote, com média / mediana / P95. [Medições de inferência](../../reports/rl-deep-sets-v2-validation/final/inference.json)

| Caminho | Batch | V1 | V2 |
| --- | ---: | ---: | ---: |
| `predict` determinístico | 1 | 1,200 / 1,191 / 1,341 | 1,287 / 1,277 / 1,410 |
| `predict` determinístico | 8 | 1,553 / 1,556 / 1,688 | 1,788 / 1,731 / 1,980 |
| Distribuição e crítico | 1 | 1,724 / 1,729 / 1,896 | 1,890 / 1,862 / 2,106 |
| Distribuição e crítico | 8 | 2,463 / 2,487 / 2,626 | 2,867 / 2,847 / 3,131 |
| Forward da política | 128 | 13,942 / 13,906 / 14,554 | 17,137 / 17,086 / 18,025 |

| Orçamento | V1, tempo ativo estimado | V2, tempo ativo estimado |
| --- | ---: | ---: |
| 1 milhão | 27,3–36,7 min | 30,4–36,4 min |
| 3 milhões | 81,9–110,0 min | 91,1–109,0 min |

As faixas extrapolam as duas medições curtas. Avaliações, checkpoints periódicos e ondas mais densas acrescentam tempo de parede. Com apenas uma seed neural, o próximo experimento permite examinar trajetórias de aprendizado nessas condições. Melhor sobrevivência e precisão dependem da comparação posterior.

Para repetir a bancada, use os caminhos de entrada e o interpretador da seção seguinte. Escolha uma pasta de saída nova. A verificação de latência reaproveita `inference_benchmark` de `scripts/diagnose_ppo.py` com `batches=(1, 8), forward_batch=128`, uma thread, `load_policy()` nos dois checkpoints e as observações de `reports/rl-architecture/before-complete.npz`. [Procedimento da captura original](RL_ARCHITECTURE_REPORT.md#reprodução)

```powershell
$benchDir = 'reports/rl-deep-sets-v2-bench-repeat'
foreach ($arch in ('deep_sets_contextual', 'deep_sets')) {
    & $py -B -m vs_sim.research.parallel_bench --config "$inputDir/scenario.json" --experiment "$inputDir/experiment.json" `
        --architecture $arch --n-envs 8 --transitions 16384 --rollout-transitions 512 --batch-size 128 `
        --max-wall-seconds 100 --output "$benchDir/parallel-$arch.json" --checkpoint-output "$benchDir/bench-$arch"
}
```

## Iniciar a comparação controlada

Na raiz do projeto, os JSON já exportados em `reports/rl-deep-sets-input` resolvem o mesmo cenário de 315 s do experimento XP10. O perfil tem `prefer_slash`, `common_limit=32`, quatro ticks por decisão, recompensa de `10 × XP bruto + 0,1 × segundos ativos − 2` quando ocorre morte, seed de política 7123, seeds de treino 1000–1999, quatro épocas, `gamma=0.995`, `gae_lambda=0.95` e coeficiente de entropia `0.01`. O clip é o padrão `0.2` do SB3, confirmado nos modelos carregados. O perfil de entrada foi exportado com quatro ambientes. Os comandos selecionam arquitetura, taxa e oito ambientes explicitamente. Cada run começa com pesos novos em uma pasta própria.

```powershell
$py = '.\.venv\Scripts\python.exe'
$inputDir = 'reports/rl-deep-sets-input'
$v1 = 'runs/rl-315s-deepsets-v1-control-xp1000-lr0001'
$v2 = 'runs/rl-315s-deepsets-v2-xp1000-lr0001'

if ((Test-Path -LiteralPath $v1) -or (Test-Path -LiteralPath $v2)) {
    throw 'Escolha diretórios novos para começar com pesos novos.'
}

& $py -B -m vs_sim.research.train --config "$inputDir/scenario.json" --experiment "$inputDir/experiment.json" `
    --output $v1 --architecture deep_sets --learning-rate 0.0001 --transitions 1000000 `
    --n-envs 8 --rollout-transitions 512 --batch-size 128

& $py -B -m vs_sim.research.train --config "$inputDir/scenario.json" --experiment "$inputDir/experiment.json" `
    --output $v2 --architecture deep_sets_contextual --learning-rate 0.0001 --transitions 1000000 `
    --n-envs 8 --rollout-transitions 512 --batch-size 128
```

O orçamento inicial agenda **999.936 transições**, em 1.953 rollouts de 512, com 64 decisões por ambiente a cada rollout. Para completar um orçamento inicial interrompido, retome com `--resume $v1` ou `--resume $v2`. Depois de completar cada primeiro orçamento, os comandos abaixo acrescentam 1.999.872 transições, chegando a **2.999.808** acumuladas. O limite de parede para cada extensão é de seis horas. A retomada usa latest e conserva arquitetura, pesos, Adam e partição de seeds.

```powershell
& $py -B -m vs_sim.research.train --resume $v1 --transitions 2000000 --max-wall-seconds 21600
& $py -B -m vs_sim.research.train --resume $v2 --transitions 2000000 --max-wall-seconds 21600
```

A avaliação da CLI seleciona best quando recebe `--run`. Passe `--checkpoint` com o diretório de um passo específico para comparar orçamentos iguais. No viewer, `L` seleciona latest, `B` seleciona best, `[` e `]` percorrem o histórico e `R` recarrega a seleção.

```powershell
& $py -B -m vs_sim.research.evaluate --run $v1 --split development --inference both --only-agent
& $py -B -m vs_sim.research.evaluate --run $v2 --split development --inference both --only-agent
& $py -B -m vs_sim.viewer --follow $v1 --seed 2001
& $py -B -m vs_sim.viewer --follow $v2 --seed 2001
```

## Protocolo de avaliação posterior

Mantenha 2001–2005 para continuidade, use 2101–2120 como desenvolvimento adicional e preserve 3001–3010 para a avaliação final. As seeds 2101–2120 já fundamentaram a escolha desta arquitetura. Compare curvas e checkpoints em orçamentos iguais, com um milhão como triagem inicial e nova leitura após treinamento suficiente. Separe inferência determinística e estocástica.

- **Sobrevivência.** Compare HP incondicional aos 15, 30, 45 e 60 s, dano efetivo por minuto na primeira onda, tempo até a primeira perda de HP e até perder 25%, 50% e 75% do HP, frequência de chegar às ondas posteriores e sobrevivência média e mediana.
- **Eficiência ofensiva.** Registre XP por episódio e por minuto, abates, HP perdido por XP e progressão de nível. Para XP por minuto, a avaliação já registra taxas por episódio e a análise mecânica permite calcular a taxa agregada `60 × XP / duração`.
- **Precisão mecânica.** Use `safe_probability_mass`, `best_safe_probability`, a probabilidade da ação que causou dano e as alternativas que preservam HP por 0,40 s. Compare também TV da geometria individual dentro do setor, interação distância × fase do Whip e projeção da ação em direção ao atacante antes do contato. Relacione os sinais de sensibilidade com dano evitável e XP.

O diagnóstico aceita dois checkpoints explícitos e o agregador gera deltas pareados por seed. O exemplo usa latest, após ambos atingirem o mesmo orçamento. Para diagnosticar best ou um passo histórico, substitua o caminho publicado pelo diretório correspondente. Escolha uma nova saída para cada orçamento.

```powershell
$cp1 = Join-Path $v1 (Get-Content -Raw "$v1/monitor.json" | ConvertFrom-Json).latest.checkpoint
$cp2 = Join-Path $v2 (Get-Content -Raw "$v2/monitor.json" | ConvertFrom-Json).latest.checkpoint
$diag = 'reports/rl-survival-deepsets-v1-v2-1m'
& $py -B -m scripts.diagnose_survival --checkpoint v1 $cp1 --checkpoint v2 $cp2 --jobs 2 --output $diag
& $py -B -m scripts.summarize_survival $diag
```

Para comparar **os mesmos estados** futuramente, use `mode`, `seed` e `i` de `counterfactuals.jsonl` e reproduza as ações até `i` de `decisions.jsonl.gz` com `Episode` e a rotina de replay do diagnóstico. Verifique o hash no mesmo ambiente quando disponível e codifique uma única observação para os dois checkpoints. Em cada estado, aplique às duas distribuições o mesmo conjunto de `safe_actions` verificadas na primeira decisão. Para 0,40 s, as ações após a primeira vêm de cada política. Reavalie essas ramificações a partir do mesmo estado com controle e sorteadores equivalentes se a comparação incluir a janela curta. Separe resultados por trajetória de origem e por onda e mantenha também a avaliação por episódios completos. [Diagnóstico](../../scripts/diagnose_survival.py) · [Agregador](../../scripts/summarize_survival.py)

## Limites e decisões técnicas

- A V2 mantém uma agregação fixa após o condicionamento. O contexto usa os sinais já publicados, como a geometria potencial do Whip. Cobertura das entidades, disponibilidade de campos e compressão por conjunto continuam relevantes para a precisão mecânica. O diagnóstico anterior sustenta investigar a hipótese, e o resultado depende dos experimentos controlados.
- A decomposição da primeira projeção é a diferença de implementação em relação à concatenação literal. Dimensões, pesos, viés, ativações e conexão residual seguem a especificação. Os testes conferem a equivalência numérica, com a tolerância usual de ponto flutuante.
- A instrumentação herdada mede passos completos dos ambientes, incluindo observação e encoder. Ela permite aferir separadamente coleta, espera dos workers e otimização com o mesmo protocolo nas duas versões. As segundas e demais ondas estão fora da carga medida.
- A validação atual usa treino curto, observações de referência e um smoke contrafactual da V2. Os experimentos de um milhão e a comparação de V1 e V2 em estados compartilhados ficam para depois que houver checkpoints treinados com orçamentos comparáveis.

## Arquivos da implementação

- `deep_sets.py` compartilha a extração e agregação das duas versões e implementa o encoder contextual. `architecture.py` registra `deep_sets_contextual` com as opções de política nativas. [Extrator](../../src/vs_sim/research/deep_sets.py) · [Seletor](../../src/vs_sim/research/architecture.py)
- `parallel_bench.py` publica opcionalmente o checkpoint final fora do cronômetro e registra seu tamanho. `diagnose_ppo.py` mede os lotes de inferência e o forward com o protocolo existente. [Bancada paralela](../../src/vs_sim/research/parallel_bench.py) · [Inferência](../../scripts/diagnose_ppo.py)
- `diagnose_survival.py` aceita checkpoints explícitos e lê os embeddings usados no pooling. `summarize_survival.py` aceita os novos rótulos e calcula os deltas pareados. [Diagnóstico](../../scripts/diagnose_survival.py) · [Agregador](../../scripts/summarize_survival.py)
- `test_rl_deep_sets.py`, `test_rl_training.py` e `test_rl_parallel.py` verificam arquitetura, gradientes, treinamento, transferência, retomada e publicação da bancada. `README.md` aponta para este relatório. [Rede](../../tests/test_rl_deep_sets.py) · [Treino](../../tests/test_rl_training.py) · [Paralelismo](../../tests/test_rl_parallel.py) · [README](../../README.md)

Os JSON da medição e os checkpoints pequenos de validação estão no diretório local ignorado `reports/rl-deep-sets-v2-validation`. [Bancada V1](../../reports/rl-deep-sets-v2-validation/final/parallel-deep_sets.json) · [Bancada V2](../../reports/rl-deep-sets-v2-validation/final/parallel-deep_sets_contextual.json)
