# Vampire Survivors Research Simulator

This research snapshot covers the historical 315-second V2-G arm E, the human benchmark and the original simulator and JEV research guidelines.

Start with the [technical index](docs/README.md) or the [experiment index](experiments/README.md). Use the main branch for current development.

Este simulador independente permite desenvolver, treinar e avaliar políticas
para Vampire Survivors. Os primeiros cinco minutos de Mad Forest foram o
recorte inicial de calibração. O JEV fornece dados do jogo original e opera
a execução das políticas nesse ambiente. [Contexto do projeto](docs/PROJECT_CONTEXT.md)

O primeiro experimento de PPO usou `config/forest_rl_315s.json` e a percepção v2.
O relatório reúne comandos de treino, retomada, avaliação e reprodução do checkpoint
no visualizador. [Primeiro experimento de RL](experiments/ppo-foundations/RL_IMPLEMENTATION_REPORT.md)
O [guia do PPO de 180 segundos](experiments/ppo-foundations/RL_MONITORING.md) descreve o treino acompanhado,
a comparação com direções fixas e a reprodução simultânea do melhor checkpoint.
O [guia de paralelismo em CPU](docs/RL_CPU_PARALLEL.md) reúne a configuração opcional,
o procedimento térmico e a bancada curta de PPO.
O [relatório da Deep Sets V1](experiments/ppo-foundations/RL_DEEP_SETS.md) descreve a arquitetura, a
comparação com a MLP e os comandos do experimento de 315 segundos.
O [relatório da Deep Sets V2 contextualizada](experiments/ppo-foundations/RL_DEEP_SETS_V2.md) registra a
validação e os comandos para comparar as duas versões em oito ambientes.

## Objetivos

O núcleo foi separado da renderização para permitir:

- execução headless;
- execução determinística;
- benchmarks;
- validação automatizada;
- visualização opcional em Pygame;
- calibração posterior contra o jogo real.

## Perfil jogável padrão

`python -m vs_sim.viewer` abre `forest_attributes_315s.json`, com oito níveis por arma e doze passivos.
Com `--dev`, **F12** abre o painel de equipamentos e **Tab** alterna para a tabela de atributos.
O perfil da Etapa 5 está disponível em `--config config/forest_multiweapon_315s.json`.
[Atributos, controles e benchmarks](docs/ATTRIBUTE_MODEL.md)

O [perfil de referência de 60 s](experiments/calibration/REFERENCE_PROFILE.md) continua disponível
em `--config config/mad_forest_reference.json`,
com dez morcegos iniciais, ataque horizontal automático e parâmetros
publicamente documentados de Antonio/Whip. Geometria, velocidades e parte da
lógica de contato continuam provisórias. O perfil não cobre os cinco minutos
completos nem escolhas de upgrades. Para as bancadas antigas, informe
`--config config/calibration_demo.json` ou `--config config/waves_0_5min.json`.
O padrão headless legado continua disponível e inalterado como configuração.
O visualizador usa passos fixos. Em perfis sem câmera calibrada e fora do
modo de desenvolvimento, ele limita a 50 ms o tempo acumulado por frame.

## Calibração espacial do primeiro minuto

O perfil `config/forest_calibrated.json` usa unidades de mundo, câmera
ortográfica e separação física configurável. Os parâmetros, os controles
de depuração e as medições estão na [documentação da calibração](experiments/calibration/FOREST_CALIBRATED.md).

O HorizontalSlash é a arma automática desse perfil. A simulação registra
seu ciclo de vida e os acertos na telemetria. [Combate do perfil calibrado](experiments/mechanics/HORIZONTAL_SLASH.md)

```powershell
python -m vs_sim.viewer --config config/forest_calibrated.json
```

## Cenário de cinco minutos

O perfil de 300 s usa ondas periódicas e eventos especiais. A variante
de 315 s inclui o cercamento de 05:00. **H** alterna as hitboxes e as
contagens, e **G** mostra o mapa de geração e remoção. [Cenário ampliado e benchmarks](experiments/calibration/FOREST_EXPANDED.md)

```powershell
python -m vs_sim.viewer --config config/forest_calibrated_300s.json
python -m vs_sim.viewer --config config/forest_calibrated_315s.json
```

## Desenvolvimento e validação acelerada

```powershell
python -m vs_sim.viewer --config config/forest_calibrated_315s.json --dev
```

| Tecla | Controle |
|---|---|
| F1 | Alterna invulnerabilidade. Os contatos continuam usando a geometria e os temporizadores do perfil |
| F2 | Alterna a política circular determinística, consultada a cada passo físico |
| F3 | Cicla 1×, 2×, 5× e 10× |
| F4 / F5 | Pausa ou continua. Enquanto pausado, F5 avança exatamente um passo |
| F6 | Reinicia o episódio completo com a mesma seed |
| F7 | Inicia a próxima onda indicada no HUD com relógio no seu começo e arena vazia |
| F8 | Executa o próximo evento indicado no HUD e avança pela lista configurada |
| F9 | Concede 5 XP usando a progressão existente |
| F10 | Exporta um JSON da sessão atual em `dev_reports/` |

No modo isolado, o episódio encerra no fim da onda e os eventos são
acionados por F8. Em um episódio completo, F8 acrescenta uma ocorrência
manual à agenda normal. F6 e F7 iniciam um relatório novo e conservam
invulnerabilidade, movimento automático, velocidade e pausa. Use
`--dev-report-dir` para indicar outro diretório de exportação.
O visualizador executa até 60 passos por quadro para voltar a ler o
teclado durante cargas pesadas. O saldo segue para o próximo quadro.
Pausar ou trocar a velocidade descarta os passos inteiros pendentes.

O JSON identifica o perfil, a seed, o início da sessão e se ela
corresponde ao episódio completo ou a uma onda isolada. As amostras
cobrem o início, cada minuto simulado e o trecho parcial até a
exportação. População e distribuição de sobreposição são observadas
naquele instante. Gerações, mortes, remoções, eventos, dano efetivo e
XP são acumulados na sessão. O XP de F9 aparece em um campo próprio.
O histograma conta todos os pares de inimigos, usando a penetração
dividida pela soma dos raios. Os tempos por intervalo medem apenas
`Simulation.step`, com passo solicitado de 1/60 s, e excluem
renderização, amostragem do relatório e espera da janela.

## Perfil com progressão

`config/forest_progression_315s.json` acrescenta gemas, experiência
cumulativa e escolhas de equipamentos. No modo de desenvolvimento,
**F11** alterna as escolhas automáticas. [Progressão, parâmetros e API](experiments/mechanics/PROGRESSION.md)

## Cenário de pesquisa

O exemplo em [research_demo.json](config/research_demo.json) define uma arena
sintética de 12 segundos com duas ondas. As escolhas de dano, cadência, geometria,
atributos e composição são parâmetros de demonstração em unidades do simulador.
[GAME_SPEC.md](docs/GAME_SPEC.md) reúne as referências públicas para comparação.

```powershell
python -m vs_sim.cli --config config/research_demo.json --seed 1 --seconds 12 --json
python -m vs_sim.viewer --config config/research_demo.json --seed 1
python -m vs_sim.benchmark --config config/research_demo.json --episodes 10 --seconds 12
```

### Campos do cenário

| Seção | Campos e comportamento |
|---|---|
| `weapon` | `mode` seleciona `nearest` ou `directional_area`. `damage` se aplica a cada alvo por ataque, `cooldown` é em segundos e `amount` é o número de ataques instantâneos por ativação. |
| `directional_area` | `range` é o comprimento e `area_width` é a largura total do retângulo. A área parte do centro do jogador na direção do último movimento. O teste usa os centros dos inimigos. |
| `enemy_types` | `behavior` seleciona `chase` (persegue o jogador), `stationary` (mantém posição) ou `linear` (segue um rumo fixo). `heading_degrees` define o rumo linear, com 0 no eixo +X e ângulos positivos em direção a +Y. |
| `waves` | Cada entrada usa `start`, `end`, `spawn_rate`, `max_alive` e `mix`. As ondas cobrem toda a duração. `mix` contém pesos por tipo e `max_alive` é o limite global para novos spawns. |

O jogador começa orientado no eixo +X e conserva a direção quando para.
Vetores de orientação válidos são normalizados e valores inválidos preservam
a última orientação válida.
Os ataques de uma ativação compartilham o cooldown e reavaliam os inimigos
vivos a cada ataque. A orientação está disponível em `player.facing` e no
campo `player_facing` do snapshot no modo direcional.

A configuração legada usa `nearest`, um ataque por ativação e perseguição
por padrão. O ataque em área modela um retângulo instantâneo em unidades
abstratas. Animação, hitboxes de sprites e timings de armas de referência
exigem outra representação e medições específicas.

Os seletores em `weapons.py` retornam tuplas, inclusive quando a seleção é
vazia. O modo por proximidade desempata pelo menor ID, e o modo em área
ordena os alvos por ID. O teste geométrico do retângulo está separado da
aplicação de dano. Novas estratégias podem usar outros testes de interseção
ou combinar várias regiões sem mudar o contrato dos seletores. No modelo
atual, um inimigo cujo centro está fora da área fica fora da seleção mesmo
quando seu raio de contato cruza a borda.

## Interface para integração com aprendizado por reforço

A interface de baixo nível serve para simulação e diagnóstico. Para
treinar ou avaliar políticas destinadas à transferência, use a observação
estruturada e o encoder de `vs_sim.research`. [Contratos Sim-to-Real](docs/PROJECT_CONTEXT.md#contratos-sim-to-real)

```python
from vs_sim.rl import Action, SimulationEnv

env = SimulationEnv(seed=42)
initial = env.reset(seed=42)
east = env.step(Action.EAST)
diagonal = env.step((0.5, -0.5))
```

`SimulationEnv` usa um passo fixo, por padrão de 1/60 s. As ações discretas
são os IDs de `Action`, de 0 a 8, com 0 parado e as oito direções a partir
de leste no sentido horário. `+X` aponta para leste e `+Y` para sul.
A ação contínua tem dois componentes e segue a regra de movimento de
`Simulation.step`, que limita a norma a 1.

`observe()`, `reset()` e `step()` retornam observações imutáveis. A
observação inclui `StepResult`, posição e orientação do jogador, temporizador
da arma, orçamento de spawn e posições de inimigos e orbes relativas ao
jogador. Inimigos são ordenados por ID e orbes por ordem de criação.
As tuplas de entidades têm comprimento variável. Uma integração que exija
tensores de tamanho fixo deve definir sua própria codificação.

`result.done` sinaliza o fim e `result.victory` indica sobrevivência até o
limite. Passos após o fim devolvem a observação terminal. Repetir configuração,
seed, `dt` e ações reproduz a trajetória. A observação não contém o estado
interno do RNG. A interface é opcional e preserva a API de `Simulation`.

## Parâmetros do MVP

O perfil legado usa cinco ondas de 60 s e termina por morte ou ao atingir 300 s.
O jogador começa em `(0, 0)` em um plano aberto. A arma provisória
`nearest_target_proxy` atinge instantaneamente o inimigo mais próximo dentro
do alcance. Os inimigos seguem o jogador em linha reta, com cooldown de
contato individual. O spawn usa orçamento acumulado de `taxa × dt`,
posições radiais ao redor do jogador e sorteio ponderado por onda sob um teto
de vivos. Inimigos mortos deixam orbes imóveis, com coleta por distância e
limiar de XP de `5 + 4 × nível`. Os valores provisórios de atributos, combate,
spawn e coleta estão no perfil. [waves_0_5min.json](config/waves_0_5min.json) · [Bancada inicial](docs/VALIDATION.md#linha-de-base-histórica-do-mvp)

## Estrutura

config/waves_0_5min.json

    Parâmetros calibráveis.

src/vs_sim/config.py

    Leitura e validação da configuração.

src/vs_sim/sim.py

    Núcleo headless.

src/vs_sim/weapons.py

    Estratégias de seleção de alvos.

src/vs_sim/cli.py

    Execução sem gráficos.

src/vs_sim/viewer.py

    Visualizador Pygame.

src/vs_sim/benchmark.py

    Benchmark de velocidade.

tests/test_sim.py

    Testes de determinismo e invariantes.

## Instalação Windows

Não é necessário ativar o ambiente virtual.

Em um checkout novo, crie o ambiente dentro desta pasta. Use Python 3.12.6 para reproduzir a validação da Etapa 5.1. [Versões de referência](docs/VALIDATION.md#testes-locais)



```powershell
py -3.12 --version  # Python 3.12.6
py -3.12 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -e ".[dev]" "pygame==2.6.1" "pytest==8.4.2"
```



Testes

  .\.venv\Scripts\python.exe -m pytest



Rodar headless

  .\.venv\Scripts\python.exe -m vs_sim.cli `
      --seconds 300 `
      --seed 1 `
      --policy circle `
      --json



Abrir Pygame

  .\.venv\Scripts\python.exe -m vs_sim.viewer --seed 1


### Execução no PyCharm

1. Em **File > Open**, abra a raiz do repositório.
2. No seletor de interpretador, abra **Settings > Add Interpreter > Add Local Interpreter**. Selecione o ambiente existente do tipo **Python** usando `.venv\Scripts\python.exe` na raiz do projeto.
3. Em **Run > Edit Configurations**, adicione uma configuração **Python**. Em **Module name**, informe `vs_sim.viewer`. Use o interpretador do projeto e a raiz do repositório como **Working directory**. Deixe **Parameters** vazio.
4. Salve e execute a configuração. O visualizador abre `forest_attributes_315s.json`.

Controles:


WASD ou setas = movimento


ESC = sair


Benchmark

  .\.venv\Scripts\python.exe -m vs_sim.benchmark `
      --episodes 10 `
      --seconds 300

Próximas validações
Antes de utilizar este simulador para treinamento sério, ainda precisamos comparar contra o jogo
original:


      • ondas e eventos;
      • quantidade de inimigos;
      • HP;
      • velocidade;
      • hitboxes;
      • dano de contato;
      • invulnerabilidade;
      • regras de spawn;
      • regras de despawn;
      • arma inicial;
      • targeting;
      • projéteis;
      • gems;
      • coleta;
      • magnetismo;
      • XP;
      • level-up;
      • comportamento da câmera;
      • limites do mapa.

O simulador foi estruturado para que esses ajustes possam ser feitos sem reescrever o projeto inteiro.
