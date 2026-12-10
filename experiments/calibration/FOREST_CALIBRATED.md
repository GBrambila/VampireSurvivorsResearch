# Calibração espacial do primeiro minuto

`forest_calibrated.json` configura um episódio de 60 s com Character01 e
uma onda de FlyingEnemy03. As referências experimentais desta etapa vêm
dos valores fornecidos e do CSV de movimento. A versão, a plataforma e o
protocolo de coleta do experimento seguem desconhecidos. [Trajetória experimental](../../tests/fixtures/movement_reference_60s.csv)

A configuração de combate apresentada aqui registra a Etapa 1. O perfil
jogável atual usa o HorizontalSlash. [Combate e medições da Etapa 2](../mechanics/HORIZONTAL_SLASH.md)

## Execução

Execute os comandos na raiz do projeto com seu ambiente virtual local.

```powershell
& '.\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_calibrated.json
```

WASD ou setas movem Character01. **R** reinicia a mesma seed e **Esc** fecha
a janela. **H** alterna os círculos físicos e suas marcas de centro. **M**
alterna o círculo magnético. Use `--hitboxes` e `--magnet` para abrir o
visualizador com essas opções ativas.

## Escala, câmera e geometria

| Campo | Valor | Classificação |
|---|---|---|
| `viewport.width`, `viewport.height` | 8,10 × 4,56 unidades de mundo | Referência espacial fornecida |
| `viewport.reference_pixels_per_unit` | 100 pixels de referência por unidade de mundo | Referência espacial fornecida. Resolução derivada de 810 × 456 pixels |
| `player.max_hp`, `player.armor` | 120 HP do jogador, 1 ponto de mitigação | Referências experimentais |
| `player.move_speed` | 0,9075 unidade de mundo/s | Medido. Cada componente diagonal vale aproximadamente 0,641699 unidade de mundo/s |
| `player.radius`, `player.magnetic_radius` | 0,09 e 0,30 unidade de mundo | Raios medidos do corpo físico e do corpo magnético |
| `player.visual_radius` | 0,13 unidade de mundo | Provisório. Extensão da geometria desenhada |
| `player.collect_radius` | 0,28 unidade de mundo | Provisório. Coleta imediata legada de orbes estacionários |
| `merchant_marker.offset_x`, `merchant_marker.offset_y`, `merchant_marker.radius` | +3,93, −0,37 e 0,16 unidade de mundo | Referências experimentais relativas ao início no sistema com +Y para cima |

O núcleo e a tela usam +X para a direita e +Y para baixo. A conversão
`(x, y) → (x, −y)` vale para `move_y`, as posições esperadas e o
deslocamento de MerchantMarker. No núcleo esse marcador visual fica
3,93 unidades à direita e 0,37 abaixo do ponto inicial.

A câmera segue o centro do jogador e usa `min(largura_px / 8,10,
altura_px / 4,56)` como escala uniforme. O visualizador recorta a cena
à área útil e preenche as margens quando a janela tem outra proporção.
A janela inicia na resolução de referência. Grade de 0,80 unidade,
orbes desenhados com raio de 0,025 unidade e silhuetas geométricas são
escolhas visuais provisórias. Os círculos de depuração usam os raios
físicos amostrados e a mesma escala da câmera.

O teclado fornece oito direções e repouso. O núcleo limita a norma da
ação a 1 e aplica a direção a cada passo. O visualizador acumula
milissegundos e consome ticks de 1/60 s. O estado do teclado é amostrado
por quadro e mantido nos ticks pendentes desse quadro. O replay usa
diretamente os deltas variáveis do CSV.

## Entidades inimigas

As colunas da tabela são referências experimentais. `radius` e
`radius_max` armazenam os extremos observados. Cada spawn sorteia
uma vez um raio uniforme no intervalo usando o RNG da instância. A
distribuição uniforme é provisória e a distribuição original segue
desconhecida. `experimental_id` identifica o tipo e o motor atribui
um ID sequencial distinto a cada indivíduo.

| Tipo | ID experimental | HP interno | Velocidade (unidade de mundo/s) | Ataque de contato (HP do jogador) | Raio (unidade de mundo) |
|---|---:|---:|---:|---:|---:|
| FlyingEnemy01 | 0 | 0,1 | 0,35574 | 5 | 0,060–0,076 |
| FlyingEnemy02 | 1 | 0,5 | 0,35574 | 5 | 0,076–0,100 |
| FlyingEnemy03 | 2 | 0,5 | 0,35574 | 5 | 0,096–0,120 |
| GroundEnemy01 | 7 | 1 | 0,25410 | 10 | 0,124–0,136 |
| GroundEnemy02 | 8 | 1,5 | 0,25410 | 10 | 0,112–0,140 |

## Separação física

| Campo | Valor | Classificação |
|---|---|---|
| `separation.iterations` | Até 6 iterações por passo | Provisório |
| `separation.relaxation` | 0,85 da penetração excedente por iteração | Provisório, adimensional |
| `separation.allowed_overlap` | 0,01 da soma dos raios | Provisório, adimensional |

O grid tem células com largura igual ao maior diâmetro físico ativo. A
cada iteração, percorre pares de círculos na mesma célula e nas células
vizinhas, em ordem estável, e distribui a correção entre os dois corpos.
Centros coincidentes usam uma direção cardinal determinada pelos IDs.
O jogador é cinemático e a correção de um contato com ele move apenas o
inimigo. O contato legado considera o segmento entre o início e o fim do
deslocamento corrigido. A ausência da seção `separation` seleciona o
comportamento legado.

`enemy.desired_velocity` guarda o vetor de intenção em unidades de
mundo/s. `enemy.applied_velocity` é o deslocamento corrigido dividido
pelo `dt` do subpasso. O segundo vetor pode incluir deslocamento induzido
por outros corpos. Ambos são registrados quando a separação está ativa.

A sobreposição relativa é a penetração dividida pela soma dos raios.
Na coleta experimental, ela normalmente ficou abaixo de 2% em grupos
pequenos e a primeira coleta com 10–39 inimigos registrou até 5%. Na
carga estacionária de seed 1, amostras a 1 Hz nos primeiros 10 s deram
máximos entre pares de 1,15% com 9 inimigos, 3,96% com 39 e 18,94% com
300. O orçamento finito de iterações e a densidade de uma célula afetam
o custo e a penetração residual. O algoritmo experimental continua
desconhecido e esta projeção é uma aproximação calibrável.

## Geração, combate e progressão legados na Etapa 1

| Campo | Valor | Classificação |
|---|---|---|
| `meta.window_seconds`, `waves[].start/end` | 0–60 s | Recorte desta etapa |
| `spawn.initial_count`, `waves[].min_alive`, `waves[].max_alive`, `waves[].refill_interval` | 10, 15, 300 entidades e 1 s | Referências fornecidas. O simulador usa 300 como teto de vivos e tenta repor até o mínimo a cada intervalo |
| `waves[].mix`, `waves[].spawn_rate` | Peso 1 apenas para FlyingEnemy03, 0 spawns/s contínuos | Provisório. Composição exclusiva e reposição pontual |
| `spawn.initial_radius` | 0,70–1,60 unidade de mundo | Provisório, escalado da faixa legada |
| `spawn.min_radius/max_radius` | 4,85–5,25 unidades de mundo | Provisório, ajustado para repor além da diagonal da câmera na posição de spawn |
| `weapon.range`, `weapon.area_width` | 1,04 × 0,44 unidade de mundo | Provisório. Retângulo horizontal legado escalado |
| `weapon.damage` | 1,0 HP interno do inimigo por acerto | Provisório. Mantém o dano base do perfil anterior em duas vezes o HP do tipo predominante |
| `weapon.cooldown`, `weapon.amount`, `weapon.cycle_when_empty` | 1,35 s, 1 ataque por ativação, ciclo mesmo sem alvos | Herança legada provisória neste perfil |
| `combat.contact_cooldown`, `combat.player_invulnerability`, `combat.minimum_damage` | 0,55 s, 0,50 s, piso de 1 HP do jogador | Herança legada provisória neste perfil |
| `player.might_per_10_levels`, `player.might_bonus_cap` | 0,1 a cada 10 níveis, teto de 0,5 | Multiplicadores legados provisórios |
| `enemy_types.*.xp`, `xp.initial_thresholds`, `xp.base_to_next`, `xp.growth_per_level` | 1 XP por orbe, limiares iniciais de 5 e 15 XP, fallback de 5 + 5 × nível | Progressão legada provisória |

Os spawns mantêm o sorteio uniforme de distância e ângulo do modelo
legado. O ataque de Equipment01 usa a escala do HP interno dos
inimigos. O contato usa a escala do HP de Character01. A validação
experimental de combate e de densidade de spawn fica para outra
etapa. O círculo magnético e MerchantMarker são referências visuais.

## Verificação reproduzível

```powershell
& '.\.venv\Scripts\python.exe' -m pytest
& '.\.venv\Scripts\python.exe' -m vs_sim.validation movement tests/fixtures/movement_reference_60s.csv
& '.\.venv\Scripts\python.exe' -m vs_sim.validation separation --seed 1 --steps 600
```

O replay isolado passa 3.533 ações com seus deltas a `Simulation.step`,
compara a posição resultante após cada passo e cobre 59,983866 s pela
soma dos deltas. A coluna `game_time_s` dá contexto temporal à coleta.

| Erro euclidiano | Unidades de mundo |
|---|---:|
| Médio | 0,000030909 |
| Máximo | 0,000082809 |
| Final | 0,000082771 |

O máximo e o final cumprem o limite de 0,0002 unidade de mundo. O teste de
recursos empacotados verifica igualdade byte a byte dos JSONs e simula
o carregamento fora do checkout.

O benchmark headless usou Windows, Ryzen 5 5600, Python 3.12.6, seed 1
e 600 passos de 1/60 s por população, com 10 s simulados em cada carga.
O jogador ficou parado, com HP elevado e dano da arma zerado. A reposição
foi desligada para manter todos os inimigos ativos durante a medição. Os
tempos incluem a chamada de passo completa e excluem a inicialização.

| Inimigos ativos | Tempo de parede (s) | ms por passo | Fator de tempo real |
|---:|---:|---:|---:|
| 15 | 0,153 | 0,256 | 65,19× |
| 50 | 0,518 | 0,864 | 19,30× |
| 100 | 1,065 | 1,775 | 9,39× |
| 200 | 2,329 | 3,882 | 4,29× |
| 300 | 3,916 | 6,527 | 2,55× |

A suíte passou com 157 testes antes e 203 depois da mudança. A comparação
de regressão usou seed 1, política circular, HP elevado e passos de 1/60 s.
Resultados por passo, snapshot final e estado do RNG coincidiram antes e
depois nos quatro perfis anteriores. O visualizador foi exercitado com
o driver SDL dummy em proporções e cadências controladas.
