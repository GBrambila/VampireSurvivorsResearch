# Etapa 3 — Cenário de cinco minutos

Os perfis de 300 e 315 s usam os parâmetros aprovados de movimentação,
câmera, colisão e HorizontalSlash. O perfil de 60 s serve de regressão
para as duas primeiras etapas. [Calibração espacial](FOREST_CALIBRATED.md) · [Combate](../mechanics/HORIZONTAL_SLASH.md)

Na raiz do projeto, abra o visualizador com os diagnósticos ativos.

```powershell
& '.\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_calibrated_300s.json --hitboxes --spawn-bounds
& '.\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_calibrated_315s.json --hitboxes --spawn-bounds
```

Para observar o cercamento mesmo com dano letal no percurso, acrescente
`--controlled` à execução de 315 s. O visualizador identifica essa
carga de sobrevivência e usa o mesmo HP em memória do benchmark.

**H** alterna as hitboxes e o diagnóstico de minuto, onda, população,
tipos, próximo evento e contagens acumuladas. **G** alterna o mapa
dos retângulos, com legenda de câmera, região interna, externa e
remoção. O mapa tem escala própria e a câmera de jogo mantém
8,10 × 4,56 unidades de mundo.

## Parâmetros experimentais fornecidos

As velocidades são nominais em unidades de mundo/s. HP usa a escala
interna de combate e ataque é o poder de contato antes da armadura.
Raios estão em unidades de mundo. A versão, a plataforma e o protocolo
de coleta permanecem desconhecidos.

| Tipo | ID | HP interno | Ataque | Velocidade | Raio |
|---|---:|---:|---:|---:|---:|
| FlyingEnemy01 | 0 | 0,1 | 5 | 0,35574 | 0,060–0,076 |
| FlyingEnemy02 | 1 | 0,5 | 5 | 0,35574 | 0,076–0,100 |
| FlyingEnemy03 | 2 | 0,5 | 5 | 0,35574 | 0,096–0,120 |
| EliteEnemy01 | 3 | 15–45 | 10 | 0,35574 | 0,084–0,092 |
| SwarmEnemy01 | 6 | 0,1 | 1 | 1,77870 | 0,060–0,120 |
| GroundEnemy01 | 7 | 1 | 10 | 0,25410 | 0,124–0,136 |
| GroundEnemy02 | 8 | 1,5 | 10 | 0,25410 | 0,112–0,140 |
| FastEnemy01 | 13 | 1 | 5 | 0,50820 | 0,116 |
| EncirclementEnemy01 | 16 | 42 | 1 | 0,05082 | 0,100–0,128 |
| HeavyEnemy01 | 18 | 15 | 10 | 0,25410 | 0,136–0,148 |
| EliteEnemy02 | 53 | 50 | 20 | 0,20328 | 0,192 |

| Janela em segundos | Tipos regulares | Mínimo | Intervalo em segundos |
|---|---|---:|---:|
| 0–60 | FlyingEnemy03 | 15 | 1,00 |
| 60–120 | FlyingEnemy01, GroundEnemy01 | 30 | 1,00 |
| 120–180 | FlyingEnemy01, FlyingEnemy02, FlyingEnemy03 | 50 | 0,50 |
| 180–240 | GroundEnemy02 | 40 | 0,25 |
| 240–300 | GroundEnemy02, FastEnemy01 | 30 | 0,50 |
| 300–315 | HeavyEnemy01 | 10 | 1,00 |

O teto regular fornecido é 300. O parâmetro inicial fornecido
`starting_spawns` vale 10. Os retângulos de referência medem 8,046 ×
5,310 (interno), 8,796 × 6,060 (externo) e 10,2144 × 7,296
(remoção), em unidades de mundo.

## Comportamentos observados

As coletas registraram geração regular acima do mínimo, lotes
maiores abaixo dele, enxames laterais compactos surgindo a cerca
de 5 unidades do jogador e um cercamento simultâneo de 100
entidades com extensão aproximada de 10,5 × 6,6. Houve velocidades
temporárias diferentes das habituais. A tabela usa as velocidades
habituais como intenção de movimento e a projeção física continua
podendo produzir velocidades aplicadas maiores.

| Tempo em segundos | Evento observado | Quantidade |
|---:|---|---:|
| 60 | EliteEnemy01 | 1 |
| 125, 130, 135 | SwarmEnemy01 | 50 por evento |
| 180 | EliteEnemy01 | 1 |
| 245 | SwarmEnemy01 | 50 |
| 300 | EncirclementEnemy01 | 100 |
| 300 | EliteEnemy02 | 1 |

## Aproximações implementadas

- **Geração regular.** A cota inicial de 10 é tentada em
  `encounter.starting_at = 0.25` s. Cada onda regular começa os
  pulsos um intervalo após sua entrada. Para (N) inimigos
  regulares ativos, mínimo (M) e (K) tipos com peso positivo,
  cada tipo recebe `periodic_per_type + ceil(refill_multiplier *
  max(0, M - N) / K)`. Os parâmetros foram definidos como 1 e
  1,0, respectivamente. Os tipos se alternam na ordem configurada
  até o teto. Sobreviventes regulares de janelas anteriores entram
  em (N). A fórmula gera 14 para uma população 2 com mínimo 15
  e 8 por tipo para população 17 com mínimo 30. Para população 32
  com mínimo 50 e três tipos, gera 21. Na coleta esse caso gerou 23.
- **Posições e remoção.** Os centros são sorteados uniformemente
  nas faixas entre os retângulos interno e externo, com margem
  para manter o corpo completamente fora da câmera. As três
  regiões acompanham o jogador. Cruzar com o centro um dos lados
  do retângulo de remoção remove a entidade após o intervalo de
  carência dela. Isso incrementa a contagem de remoções espaciais.
  Mortes em combate seguem a contagem e a coleta legadas.
- **Eventos.** O agendador divide um passo que atravessa um prazo e
  executa cada evento uma vez. Se houver empate, a sequência é
  remoção espacial, geração regular e eventos na ordem configurada.
  O teto regular vale para os spawns regulares. O relógio do cenário
  cobre `[0, duração)` para geração. O perfil de 300 s termina antes
  dos eventos das 05:00, e o de 315 s executa os dois nesse instante.
- **Enxame.** Uma malha de cinco colunas ocupa 0,96 × 2,34 unidades.
  O lado é sorteado por grupo. Todos recebem o mesmo rumo horizontal
  de travessia, com 0,50 s de carência para remoção espacial. A saída
  depende da posição do jogador e do retângulo de remoção.
- **Cercamento.** A formação usa uma elipse de 10,5 × 6,6 unidades,
  ângulos igualmente espaçados e fase sorteada. Cada inimigo segue
  um rumo linear ao centro da criação. A carência de remoção de 15 s
  deixa o grupo observável durante a extensão.
- **Variação individual.** Raios em faixas e o HP de EliteEnemy01
  usam sorteios uniformes pelo RNG da instância. A distribuição
  experimental exata, a trajetória dos grupos e as fases de
  velocidade temporária ainda precisam de medição.

## Verificação e benchmark headless

A suíte passou com 226 testes antes e 248 depois. Os hashes dos resultados por
passo, snapshots finais, eventos de combate e RNG foram iguais nos
cinco perfis preexistentes. O replay de 3.533 atualizações manteve
erro máximo de 0,000082809 e final de 0,000082771 unidades de mundo.
O diagnóstico visual foi exercitado com o driver SDL dummy.

Os benchmarks usaram Windows, Ryzen 5 5600, Python 3.12.6, seed 1,
política circular e passos de 1/60 s. O HP de sobrevivência da
carga controlada é aplicado somente em memória. Os perfis jogáveis
usam 120 HP. Com a política circular e seed 1, a execução jogável
de 315 s terminou aos 36,37 s por morte. A sobrevivência natural
depende da política e da progressão disponível.

| Perfil | Passos | Tempo de parede | ms/passo | Pico ativo | Tempo real |
|---:|---:|---:|---:|---:|---:|
| 300 s | 18.000 | 29,767 s | 1,654 | 214 | 10,08× |
| 315 s | 18.900 | 40,133 s | 2,123 | 246 | 7,85× |

As amostras abaixo mostram a população e os totais acumulados.
O JSON do benchmark inclui as populações por tipo e os eventos
executados em cada episódio.

| Tempo | Perfil | Ativos | Gerados regulares | Gerados especiais | Mortes | Remoções |
|---|---|---:|---:|---:|---:|---:|
| 00:00 | Ambos | 0 | 0 | 0 | 0 | 0 |
| 01:00 | Ambos | 32 | 78 | 1 | 17 | 30 |
| 02:00 | Ambos | 55 | 198 | 1 | 54 | 90 |
| 03:00 | Ambos | 169 | 555 | 152 | 152 | 386 |
| 04:00 | Ambos | 172 | 794 | 152 | 257 | 517 |
| 05:00 | 300 s | 145 | 1.032 | 202 | 427 | 662 |
| 05:00 | 315 s | 246 | 1.032 | 303 | 427 | 662 |
| 05:15 | 315 s | 178 | 1.046 | 303 | 456 | 715 |

```powershell
& '.\.venv\Scripts\python.exe' -m pytest
& '.\.venv\Scripts\python.exe' -m vs_sim.validation movement tests/fixtures/movement_reference_60s.csv
& '.\.venv\Scripts\python.exe' -m vs_sim.validation benchmark --config config/forest_calibrated_300s.json --seed 1 --episodes 1
& '.\.venv\Scripts\python.exe' -m vs_sim.validation benchmark --config config/forest_calibrated_315s.json --seed 1 --episodes 1
```
