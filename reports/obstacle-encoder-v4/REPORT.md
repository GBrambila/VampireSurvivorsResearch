# Encoder v4 de obstáculos e migração dos pesos

O encoder v4 estende o contrato interno para `sim_defensive_observation.v2`. Adiciona 16 valores e 16 máscaras ao grupo global. A observação passa de 6.200 para 6.232 posições, com grupo global de 127 para 159. Os extratores de ator e crítico mantêm as larguras e a arquitetura Deep Sets contextual. Cada primeira camada de `global_encoder` ganha 32 colunas de entrada. O modelo passa de 268.698 para 272.794 parâmetros. Os arquivos e o contrato v3 continuam disponíveis. [Encoder](../../src/vs_sim/research/encoder.py) · [Perfil físico V2](../../config/forest_rl_487s_fidelity_v2.json)

## Distâncias locais

São oito direções para cada camada, na ordem de ações 1–8 do PPO. O alcance é de 1,936 u. Cada valor mede o comprimento dos passos de referência inteiros que cabem antes de a primeira face ativa cortar o deslocamento de algum eixo. A referência são 128 passos de 0,015125 u na direção normalizada, equivalentes a 0,9075 u/s a 60 Hz. A consulta usa o AABB do corpo do jogador e calcula analiticamente o primeiro passo que seria cortado, com X antes de Y como na física. A simulação e o RNG ficam no estado amostrado. A busca se limita às células da janela ao redor do corpo. [Consulta](../../src/vs_sim/research/obstacle_observation.py) · [Faces e projeção física](../../src/vs_sim/obstacles.py)

As categorias são `walls`, que afeta ambos os grupos, e `player_wall`, exclusiva do jogador. As distâncias em ambas usam o corpo do jogador. O primeiro bloqueio da união é o menor dos dois valores quando as duas categorias estão disponíveis. A célula compartilhada do perfil atual entra em `walls`, que já tem todas as suas faces ativas. O padrão periódico e as origens negativas são consultados pelo mesmo mapa do viewer. [Layout calibrado](../../config/mad_forest_obstacles_v1.json)

Cada distância bruta `d` entra como `d / (d + alcance)` com máscara 1. Um contato no primeiro passo produz valor zero com máscara 1. Um caminho verificado como livre por todo o alcance produz 0,5 com máscara 1. Um dado indisponível produz valor e máscara zero. O campo de presença global e os valores e máscaras anteriores mantêm a semântica v3.

A sonda descreve o primeiro corte sob direção constante. Deslizamento posterior, rotas, alcance além da janela e colisões com entidades móveis permanecem fora da medida. O comprimento é quantizado pelo passo de referência. A correspondência com a física discreta pressupõe o corpo, as faces e o passo daquele perfil. As direções que passam entre os oito raios e paredes ocultas depois do primeiro bloqueio da mesma camada ficam fora da representação.

## Migração e separação do perfil físico

O checkpoint `step-08464896` de `g5-fidelity-xp020-lr000025` contém a física combinada V1. A migração conserva o cenário arquivado. O perfil V2, que contém obstáculos e contato pontual do Whip, é escolhido explicitamente no avaliador, no viewer ou numa ramificação declarativa. Isso mantém distintas a expansão das entradas e a mudança física.

O migrador remapeia valores, máscaras e presença pelo nome, escala e papel da coluna. Para as duas matrizes de entrada globais, replica os pesos e os momentos Adam das colunas anteriores e inicializa os 32 canais novos e seus momentos a zero. A publicação usa o mesmo mecanismo de checkpoints, conserva cursores, contagens de randomização, histórico de treino e identidade da origem e registra a migração em `geometry_migration`. Conserve os dois checkpoints em diretórios separados. [Migrador](../../src/vs_sim/research/obstacle_migration.py)

## Validação

- A sonda coincidiu com a colisão do simulador em 1.760 comparações por posição, direção e camada. Em mais 880 comparações, o menor dos dois valores coincidiu com a colisão do jogador contra a união das camadas. A regressão inclui cantos, faces ativas, coordenadas negativas, a célula compartilhada e a abertura da estrutura. Valores e máscaras v3 coincidiram após o remapeamento. [Testes da observação](../../tests/test_obstacle_observation.py)
- O checkpoint publicado preservou exatamente os pesos, momentos e passos antigos depois do remapeamento. Conferi 8.464.896 transições, 32.880 épocas PPO, 175.856 passos de Adam e cursor de seeds 3.342. As opções efetivas do PPO coincidiram, incluindo LR 0,000025, gamma 0,9998, oito ambientes, batch 256 e rollout agregado de 2.048. Manifesto e modelo de origem mantiveram hashes e datas de modificação. [Resultados](measurements.json)
- O ator escolheu ações iguais nas 21.930 decisões pareadas da bancada. Nas 1.371 amostras salvas em memória para comparação em lote, a diferença absoluta máxima foi zero em logits, probabilidades, entropia e valor do crítico.
- O treinador declarativo iniciou uma cópia em memória com o Adam migrado, o perfil V2 e o mesmo PPO. Um rollout de 2.048 transições fez 32 passos de Adam em oito ambientes. Os gradientes máximos absolutos nos 16 valores de distância foram 0,00164 no ator e 0,00464 no crítico. Todas as 4.096 novas conexões saíram de zero. Zerar só as novas distâncias, com a validade fixa, alterou o valor em até 0,1081 e uma probabilidade em até 0,00118. A cópia em memória foi descartada após 7,60 s de teste. [Resultados](measurements.json)
- A suíte dirigida passou com 89 testes e cinco casos de treino desmarcados. Uma verificação complementar passou com 16 testes, incluindo `MovementPolicy` com a cópia real v4 e a regressão da migração geométrica histórica. O avaliador completou seis segundos nas cinco seeds de desenvolvimento e o viewer reproduziu o checkpoint v4 com V2 via SDL dummy. [Testes de migração e consumidores](../../tests/test_obstacle_migration.py)

## Desempenho headless

A bancada usou o Ryzen 5 5600 com uma thread numérica, 60 ticks/s e quatro ticks por decisão. Os dois encoders observaram a mesma instância, sob o perfil físico V2, nas seeds 1101–1103 até 487 s. A execução usou HP controlado e ações fixas para cobrir as ondas densas. Em 12.199 decisões, pelo menos um canal detectou bloqueio dentro do alcance. Pico de temperatura de 68,1 °C. [Bancada](benchmark.py) · [Resultados por seed](measurements.json)

| Mediana das médias por seed | v3 | v4 |
| --- | ---: | ---: |
| Construção da observação, µs/decisão | 754,8 | 796,8 |
| Codificação, µs/decisão | 774,0 | 785,0 |
| Inferência determinística do ator, µs/decisão | 1.265,0 | 1.270,6 |
| Decisões/s pela soma das fases, incluindo física | 190,0 | 187,4 |

O acréscimo pareado da construção foi de 31,7 a 53,1 µs por decisão. A taxa pela soma das fases caiu 1,3%. Essa taxa inclui a inferência unitária do ator e mede o caminho headless. A vazão do treinamento paralelo depende da coleta em lote e da otimização do PPO.

## Requisitos para a observação futura do JEV

A interface Python aceita `MovementPolicy.transform(observation, contact, obstacles=...)`. `observation` e `contact` conservam os contratos vigentes. O argumento opcional é um complemento decodificado e versionado, da mesma amostra do corpo e da percepção da política.

| Campo | Valor |
| --- | --- |
| `version` | Inteiro 1 |
| `range_u` | 1,936 u |
| `walls`, `player_wall` | Lista opcional de oito números em u ou `null` por direção. Categoria ausente ou nula significa cobertura desconhecida |
| Ordem | L, SE, S, SO, O, NO, N, NE, nos eixos de mundo. No JEV o eixo Y positivo aponta para norte |

A futura sondagem precisa do centro e dos semi-eixos físicos do jogador, das células locais das camadas ativas, das faces e dos vínculos com jogadores e inimigos. A política recebe somente as distâncias e máscaras. Um valor de alcance máximo exige que a janela correspondente tenha cobertura suficiente para certificar passagem livre. Páginas incompletas, camada incerta, corpo ausente ou revisões de layout incompatíveis exigem máscara zero nos canais afetados. O guia v0.19.2 confirma que esses dados existem na instrumentação diagnóstica. O bridge atual chama `transform(frame.observation, frame.contact)`. O produtor e o bridge precisam publicar e encaminhar o complemento da mesma amostra, após validação de cobertura, eixos e resolução nos cantos. [Guia de calibração](/C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/artifacts/sim-to-real-v1/jev/MAD_FOREST_CALIBRATION.md) · [Adaptador](../../src/vs_sim/research/transfer.py)

Quando o complemento está ausente, a v4 usa máscaras zero. A função inicial migrada coincide com a anterior dentro da precisão numérica. Depois de aprender, a política pode depender das distâncias válidas. A cobertura do complemento deve ser aferida antes de transferir essa política ao jogo.

## Comandos

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$Python = Resolve-Path '../../../.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$Original = 'runs/ppo-experiments/g5-fidelity-xp020-lr000025/checkpoints/step-08464896'
$Migrado = 'runs/ppo-experiments/g5-fidelity-xp020-lr000025-encoder-v4/checkpoints/step-08464896'
$Perfil = 'config/forest_rl_487s_fidelity_v2.json'

# Reprodução opcional em outro destino. A cópia de referência indicada já foi publicada.
& $Python -B -m vs_sim.research.obstacle_migration --checkpoint $Original --output "$Migrado-reproducao"
& $Python -B reports/obstacle-encoder-v4/benchmark.py --source $Original --migrated $Migrado --project ../../.. --output runs/benchmark-obstacle-encoder-v4-repeticao.json
& $Python -B -m vs_sim.research.evaluate --checkpoint $Migrado --evaluation-config $Perfil --split development --only-agent --horizon 6
& $Python -B -m vs_sim.viewer --checkpoint $Migrado --playback-config $Perfil --seed 2001 --hitboxes
```

Para validar uma futura ramificação com o perfil V2, salve como `config/ppo-obstacles-v4.json`. Os parâmetros omitidos vêm do checkpoint.

```json
{
  "format_version": 1,
  "name": "g5-obstacles-v4",
  "scenario": "config/forest_rl_487s_fidelity_v2.json",
  "source_checkpoint": "runs/.worktrees/ppo-experiments-v1/runs/ppo-experiments/g5-fidelity-xp020-lr000025-encoder-v4/checkpoints/step-08464896",
  "output": "runs/ppo-experiments/g5-obstacles-v4",
  "transfer": "preserve"
}
```

```powershell
& $Python -B scripts/ppo_experiment.py validate --config config/ppo-obstacles-v4.json
```

No exemplo, `transfer=preserve` usa o Adam migrado. O dry-run validou essa configuração com o HWiNFO ativo e o orçamento herdado de 3.000.320 transições, até o passo 11.465.216. Os painéis diagnósticos legados de 6.200 entradas permanecem vinculados aos encoders anteriores. A avaliação oficial, o viewer e a coleta do PPO usam o encoder que consta no manifesto.
