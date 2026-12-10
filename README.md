# Simple Brawl Arena

Ambiente de simulação de batalhas 2D inspirado em Brawl Stars, desenvolvido em Python para o estudo de inteligência artificial e aprendizado por reforço multiagente (MARL).

O objetivo do projeto é permitir que diferentes agentes aprendam a jogar, disputar partidas e desenvolver estratégias em um mesmo ambiente competitivo. A representação gráfica é simplificada para priorizar as mecânicas de combate, a consistência da simulação e o desempenho durante o treinamento.

## Ambiente de combate

- Partidas no formato todos contra todos (FFA), com eliminação definitiva e classificação final.
- Três mapas de referência: 42×42, 54×54 e 60×60 tiles, com configurações de 5, 8 e 10 participantes.
- Paredes destrutíveis, arbustos que ocultam personagens e gás venenoso que reduz a área segura ao longo da partida.
- Sistema de movimentação, colisões, projéteis, munição, recarga, regeneração de vida e escudos.
- Simulação com passo de tempo fixo de 100 Hz, independente da renderização, permitindo partidas reproduzíveis e execução acelerada em modo headless (sem interface gráfica).

## Brawlers implementados

| Brawler | Mecânica principal |
| --- | --- |
| Rico | Rajadas de projéteis com ricochete |
| Stu | Ataques à distância, dashes e rastros de fogo |
| Mortis | Ataques com deslocamento e habilidades de cura |
| Bibi | Ataque em arco, repulsão e bolhas que ricocheteiam |
| Gray | Ataques à distância, puxão e portais de teletransporte |

Os cinco personagens possuem ataques principais, supers, hipercargas e uma configuração padrão de gadgets, poderes de estrela e engrenagens. As mecânicas são adaptações do jogo original, com algumas simplificações e aproximações.

## Aprendizado por reforço

O ambiente foi desenvolvido para que cada agente tome decisões com base em sua própria percepção da partida, sem acesso direto a informações ocultas dos adversários.

A infraestrutura atual inclui:

- Observações individuais com campo de visão limitado, representação numérica do cenário e memória das últimas informações observadas.
- Espaço de ações comum para movimentação, mira, ataque e ativação de habilidades.
- Interface multiagente para iniciar partidas, receber ações e retornar observações, recompensas e informações de término.
- Sistema de recompensas configurável, considerando classificação final, dano causado e recebido, dano ambiental e eliminações.
- Controle de frequência das decisões dos agentes, independente da frequência da simulação física.

## Tecnologias

- **Python** — lógica do ambiente e da simulação.
- **Pygame** — visualização das partidas.
- **NumPy** — representação e processamento das observações dos agentes.

## Como executar

Na pasta raiz do projeto, instale as dependências:

```bash
python -m pip install pygame numpy
```

Para visualizar uma partida competitiva:

```bash
python competitive_playtest.py
```

Para executar uma partida sem interface gráfica:

```bash
python competitive_playtest.py --headless
```

## Organização do projeto

| Caminho | Responsabilidade |
| --- | --- |
| `world.py`, `simulation.py` | Mundo e execução da simulação |
| `maps.py`, `competitive.py` | Mapas, regras e ciclo das partidas |
| `champions/`, `entities/` | Personagens, entidades e física |
| `attacks/`, `supers/`, `gadgets/`, `powers/` | Mecânicas de combate e habilidades |
| `controllers/` | Controle dos personagens |
| `perception/` | Percepção individual dos agentes |
| `rl/` | Observações numéricas, ações, memória, recompensas e interface de RL |
| `config/` | Atributos dos personagens |
| `tests/` | Testes, auditorias e benchmarks |
| `docs/` | Documentação técnica e referências de implementação |

## Estado atual e próximos passos

A base do ambiente de combate e a interface de aprendizado por reforço estão implementadas. A última revisão registrou 404 testes aprovados, abrangendo combate, determinismo, partidas competitivas, percepção e componentes de RL.

As próximas etapas incluem:

- Implementação das redes neurais e do algoritmo PPO.
- Treinamento competitivo dos agentes.
- Avaliação de desempenho, estratégias aprendidas e ajuste das recompensas.

O projeto está em desenvolvimento. O treinamento dos agentes ainda não foi implementado.

## Documentação

- [Arquitetura do projeto](docs/arquitetura.md)
- [Estado da implementação](docs/estado_implementacao.md)
- [Observações dos agentes](docs/rl_observations.md)
- [Ações e interface multiagente](docs/rl_actions_environment.md)
- [Sistema de recompensas](docs/rl_rewards.md)

Projeto independente, desenvolvido para fins de estudo e experimentação, sem afiliação com a Supercell.
