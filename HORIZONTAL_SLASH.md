# Etapa 2 — Combate do perfil calibrado

HorizontalSlash é a arma automática de `forest_calibrated.json`. As
referências experimentais desta etapa foram fornecidas com a tarefa.
Build, plataforma e protocolo de coleta seguem desconhecidos.

## Parâmetros da arma

| Campo de `weapon` | Valor | Origem |
|---|---|---|
| `attack.level` | 1 | Nível inicial informado |
| `cooldown` | 1,35 s | Intervalo observado |
| `damage` | 1,0 HP interno por acerto antes de modificadores | Poder interno fornecido |
| `attack.geometry[0].width`, `height` | 1,47 × 0,22 unidades de mundo | Dimensões observadas no spawn |
| `attack.geometry[0].offset_x`, `offset_y_up` | 0,64 com o sinal do disparo e +0,16 no eixo experimental | Deslocamentos observados. O modelo os interpreta como o centro do retângulo e usa −0,16 no eixo Y do núcleo |
| `attack.lifetime` | 0,216 s | Mediana observada usada como duração fixa |
| `attack.geometry` | Um quadro no progresso 0 | Curva constante provisória. Quadros adicionais interpolam linearmente as dimensões e os deslocamentos |
| `attack.follow_player` | `false` | Ancoragem provisória à posição de criação. `true` usa a posição atual do jogador em cada amostra |
| `attack.hit_policy` | `once_per_attack` | Política provisória de um acerto por inimigo e entidade. `interval` permite novos acertos após `attack.repeat_interval` segundos, se houver interseção |
| `amount`, `cycle_when_empty` | 1 entidade por ativação, inclusive sem alvos | Regras provisórias herdadas |

Progresso é a idade dividida pela duração. O primeiro quadro começa em
0 e o último é mantido até a remoção. A orientação da entidade é fixada
na criação pela última direção horizontal válida. Repouso e movimento
vertical preservam a orientação. A primeira ativação ocorre ao fim do
primeiro passo elegível, uma escolha provisória que conserva a cadência
de partida anterior.

O corpo é testado contra o círculo de cada inimigo pela distância ao
ponto mais próximo do retângulo, incluindo tangências. O motor amostra
a interseção na criação e ao fim de cada subpasso físico enquanto a
entidade está ativa. Passos longos processam criações e remoções
intermediárias pelos temporizadores e usam as posições corrigidas
ao fim do subpasso. A varredura contínua do corpo do ataque fica
pendente. A vida tem limite final exclusivo e o fim do episódio
encerra as entidades ainda ativas.

## Dano e contato

O dano da arma e o HP dos inimigos usam a mesma unidade interna
fracionária. O valor de HP posterior tem piso zero e a morte alimenta a
coleta legada. O nível da entidade é definido pela configuração da
arma. Os parâmetros de dano, geometria, duração e cooldown já são
independentes na configuração.

| Campo de `combat` | Valor | Origem |
|---|---|---|
| `contact_cooldown` | 0,13333333333333333 s por inimigo | Intervalo observado aproximadamente para contatos repetidos do mesmo inimigo. Interpretá-lo como temporizador individual é uma hipótese |
| `player_invulnerability` | 0 s | Temporizador global desativado por hipótese. Um valor positivo impõe intervalo entre danos de quaisquer inimigos |
| `minimum_damage` | 1 HP do jogador | Piso provisório herdado |
| `contact_timing` | `inclusive` | Convenção de simulação para liberar o contato no tick da igualdade, com margem numérica de 10⁻¹² s |

Com armadura 1, poderes de contato 5 e 10 retiram 4 e 9 HP do jogador.
As duas janelas de contato são independentes. Para ensaiar apenas a
hipótese global, use `contact_cooldown = 0` e configure
`player_invulnerability`. Quando ambas estão ativas, ambas precisam
estar disponíveis. O modelo aplica até um contato de cada inimigo por
subpasso, com a geometria física existente. A regra experimental
completa dos temporizadores permanece em aberto.

## Eventos e visualização

`Simulation.combat_events` acumula eventos do episódio até `reset`.
Os eventos registram criação e remoção por ID de ataque, interseções
amostradas mesmo quando bloqueadas pela política de acerto, dano
solicitado, HP anterior e posterior, mortes e dano de contato. Em
`contact_damage`, `requested_damage` é o poder nominal antes da
armadura. A telemetria exporta os eventos em JSON.

```powershell
& '..\.venv\Scripts\python.exe' -m vs_sim.validation telemetry --config config/forest_calibrated.json --seed 1
& '..\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_calibrated.json --hitboxes
```

A forma geométrica dourada aponta para o lado do ataque e muda de
cor com a idade da entidade. **H** alterna o contorno retangular do
corpo físico junto com os círculos de depuração. A mesma entidade
headless fornece posição, área e duração ao visualizador.

## Verificação

A suíte passou com 203 testes antes e 226 depois. O replay de 3.533
atualizações reproduziu os erros médio, máximo e final de 0,000030909,
0,000082809 e 0,000082771 unidades de mundo. O máximo e o final
cumpriram o limite de 0,0002. Foram comparados resultados por passo,
snapshots finais e RNG dos quatro perfis legados. No perfil calibrado
sem dano, as posições, os raios e as velocidades dos inimigos também
coincidiram por passo. O teste do visualizador comparou snapshots e
eventos sob cadências diferentes com o driver SDL dummy.

Os benchmarks usaram Windows, Ryzen 5 5600, Python 3.12.6 e
`dt = 1/60 s`. A carga populacional usou seed 1, jogador parado com
HP elevado, dano da arma zerado e 600 passos por população. A medição
inclui interseções e eventos no perfil da etapa 2.

| Inimigos | ms/passo antes → depois | Tempo real antes → depois |
|---:|---:|---:|
| 15 | 0,211 → 0,236 | 78,94× → 70,71× |
| 50 | 0,757 → 0,823 | 22,02× → 20,26× |
| 100 | 1,652 → 1,804 | 10,09× → 9,24× |
| 200 | 3,642 → 3,903 | 4,58× → 4,27× |
| 300 | 6,128 → 6,441 | 2,72× → 2,59× |

A carga jogável usou política circular e seeds 1–10. Em ambos os
perfis, foram 36.000 passos e 600 s simulados. O tempo de parede
passou de 7,059 s para 7,144 s, com 85,0× e 84,0× o tempo real.

```powershell
& '..\.venv\Scripts\python.exe' -m pytest
& '..\.venv\Scripts\python.exe' -m vs_sim.validation movement tests/fixtures/movement_reference_60s.csv
& '..\.venv\Scripts\python.exe' -m vs_sim.validation separation --seed 1 --steps 600
& '..\.venv\Scripts\python.exe' -m vs_sim.benchmark --config config/forest_calibrated.json --episodes 10 --seconds 60
```
