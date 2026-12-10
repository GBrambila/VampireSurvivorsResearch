# Etapa 5 — Combate multiarmas

O perfil desta etapa está disponível em `--config config/forest_multiweapon_315s.json`.
O padrão atual está documentado no [modelo de atributos](../../docs/ATTRIBUTE_MODEL.md).
O perfil anterior continua disponível em `--config config/forest_progression_315s.json`.

```powershell
& '.\.venv\Scripts\python.exe' -m vs_sim.viewer --config config/forest_multiweapon_315s.json --dev
```

**F12** abre o painel e suspende o avanço automático. **↑/↓** seleciona
o equipamento, **←/→** ajusta o nível, **Enter** concede, **End** maximiza
e **Del** remove. **I** deixa apenas o equipamento selecionado.
**H** alterna sua hitbox individual. Com o painel fechado, **H** mantém
o controle global das hitboxes. Em uma configuração antiga aberta com
`--dev`, **F12**, depois **P**, abre o perfil multiarmas. F1–F11 mantêm
suas funções. F10 inclui contadores por arma e edições do inventário
datadas pelo relógio de jogo. Para testar trajetórias, use F4 e F5.

## Medições da gravação

Foram lidos `events.jsonl`, `entities.jsonl` e `input-replay.jsonl`
da sessão `20261125-224131-866f3382c979449dad7e960df9a6dff5`.
Os rodapés indicam `game_exit`, com 22.248 frames de replay,
3.408 amostras de entidades e 16.215 registros de eventos. O relógio
chegou a 343,053 s. Os eventos foram unidos ao replay por partida
e frame Unity. As cadências e vidas abaixo usam o tempo de jogo.
As estatísticas completas incluem relógio de parede em coluna própria.
[Extração por arma e nível](../../WEAPON_TELEMETRY.json)

| ID / arma | Nível | Disparos | Cadência mediana (s) | Poder configurado | Projetéis por disparo | Vida mediana (s) | Dano solicitado / perda de HP registrada |
|---|---:|---:|---:|---:|---|---:|---|
| 3 HorizontalSlash | 1 | 65 | 1,350 | 1 | 1 | 0,217 | 1 / 1 |
| 3 HorizontalSlash | 2 | 46 | 1,350 | 1 | 2 | 0,200 | 1 / 1 |
| 3 HorizontalSlash | 3 | 19 | 1,350 | 1,5 | 2 | 0,200 | 1,5 / 1,5 |
| 3 HorizontalSlash | 4 | 64 | 1,350 | 2 | 2 | 0,200 | 2–2,2 / 2–2,2 |
| 3 HorizontalSlash | 5 | 56 | 1,350 | 2,5 | 1–3, moda 3 | 0,200 | 2,75 / 2,75 |
| 3 HorizontalSlash | 6 | 7 | 1,350 | 3 | 3 em seis disparos, 5 em um | 0,183 | 3,3 / 3,3 |
| 14 OrbitalProjectile | 1 | 19 | 6,000 | 1 | 1 | 3,500 | 1 / 1 |
| 14 OrbitalProjectile | 2 | 27 | 6,000 | 1 | 2 | 3,500 | 1–1,1 / 1–1,1 |
| 14 OrbitalProjectile | 3 | 9 | 6,000 | 1 | 3 | 3,500 | 1,1 / 1,1 |
| 18 DamageAura | 1 | 70 | 1,300 | 0,5 | 1 | 1,300 | 0,5 / 0,5 |
| 18 DamageAura | 2 | 157 | 1,300 | 0,7 | 1 | 1,300 | 0,7–0,77 / 0,7–0,77 |
| 11 BouncingProjectile | 1 | 48 | 3,000 | 1 | 1 | 2,350 | 1–1,1 / 1–1,1 por inferência |
| 11 BouncingProjectile | 2 | 40 | 3,000 | 1,5 | 1 em 22, 2 em 18 | 2,350 | 1,65 / 1,65 por inferência |

As contagens ligam cada spawn ao último disparo do mesmo nível na
partida, incluindo o mesmo frame. Há contagens incompletas e um
agrupamento atípico no nível 6. A margem superior dos intervalos
reflete também quantização de frames. Para o tipo 11, os 312 hits
vieram sem ID de projétil e nível. A inferência associa hits ao único
nível com vida de projétil observada naquele instante (149 no nível 1,
163 no nível 2). A perda de HP da gravação pode incluir excedente
abaixo de zero. Os contadores do simulador medem a perda limitada
ao HP restante.

- **HorizontalSlash.** O deslocamento do projétil em Y experimental foi
  aproximadamente +0,16, +0,32 e +0,48 por ordem. O segundo golpe foi
  oposto em 155 de 191 amostras, com 35 indeterminadas e uma no mesmo
  lado pelo critério de deslocamento horizontal mínimo de 0,01.
  O atraso mediano foi de 0,10 s. O terceiro
  apareceu cerca de 0,20 s após o disparo. A dimensão de spawn modal
  foi 1,47 × 0,22 nos níveis 1–3, 1,617 × 0,242 nos níveis 4–5 e
  1,764 × 0,264 no nível 6. A largura observada em overlap variou
  dentro da vida do ataque. Os offsets de corpo armazenados em
  spawn e as posições dos projéteis foram mantidos em campos próprios.
- **OrbitalProjectile.** A distância aparente da órbita ao jogador
  em overlap teve mediana de aproximadamente 0,50, 0,50 e 0,625
  por nível. Os raios estabilizados do corpo foram 0,104, 0,104 e
  0,110. O centro físico observado ficou até cerca de +0,0275 em X
  em relação à referência do sprite. O raio cresceu nas amostras
  iniciais e diminuiu em torno da remoção. Diferenças de ângulo em
  overlaps próximos deram medianas de aproximadamente −2,19,
  −2,20 e −2,84 rad/s no eixo experimental. O campo bruto de
  intervalo da arma registrou 3.000 nos três níveis, com cadência
  efetiva de cerca de 6 s. Foram registrados poucos reacertos
  do mesmo projétil no mesmo alvo, incluindo 0,033 s no nível 2.
- **DamageAura.** O corpo circular ficou centrado no jogador durante
  overlaps, com raios de 0,32 e 0,448. Os intervalos medianos entre
  danos atribuídos ao mesmo alvo no nível foram 0,783 e 0,817 s.
  Esses intervalos incluem trocas de projétil. Os registros
  vinculam um dano por par de corpo da aura e alvo.
- **BouncingProjectile.** Raio físico de 0,08 e velocidade inicial
  de 1,815 e 2,178 unidades/s. Os segundos spawns atribuídos ao
  nível 2 apareceram cerca de 0,20 s depois. A posição de referência
  do sprite no spawn ficou próxima à do jogador. Para o tipo 11,
  a captura da geometria e da velocidade se limita ao spawn.
  O coletor registrou falha de leitura de `hard_bounds` e os
  limites de ricochete seguem indeterminados.

## Hipóteses do perfil

HorizontalSlash no nível 1 mantém o modelo aprovado de uma
entidade, geometria constante e vida de 0,216 s. Os níveis 2–6
usam os poderes e multiplicadores de dimensões medidos, vida
provisória de 0,20 s e golpes fixos em 0,00/0,10/0,20 s conforme
o nível. O lado fica vinculado à orientação no início da sequência.
A posição usa o jogador na emissão de cada golpe. As dimensões
ficam constantes até o fim de cada entidade.

A órbita usa fase inicial alinhada à orientação e os corpos
igualmente espaçados. O eixo do simulador inverte o sinal da
velocidade angular. O raio físico cresce e diminui linearmente ao
longo de 0,50 s em cada extremidade. O reacerto individual de
0,10 s é uma aproximação. A aura se renova a cada ativação e usa
1,30 s de intervalo por alvo dentro da mesma entidade. Uma
ativação antecipada substitui o corpo anterior.

O ricochete usa reflexão especular em um retângulo provisório de
8,60 × 5,40 unidades, centrado na posição de emissão e fixo no
mundo durante a vida do projétil. A direção inicial é sorteada
por arma e seed. O nível 2 emite dois disparos e o reacerto por
projétil usa 0,38 s. A câmera mantém 8,10 × 4,56 unidades.
As colisões de armas são amostradas em subpassos físicos.

Cada equipamento ativo possui sua fila de disparos e temporizador.
Os IDs de ataque são locais ao equipamento e a atribuição usa o
par de IDs. Os acertos no mesmo subpasso seguem a ordem do
inventário. A arma que zera o HP recebe a morte. Os passivos
combinam multiplicadores por produto. A oferta é ponderada sem
reposição e os pesos são 1,3 para OrbitalProjectile e DamageAura,
1,15 para BouncingProjectile e 1 para os demais disponíveis.
Esses pesos são provisórios.

## Comparação controlada

Três modos e três seeds, com movimento circular, `dt = 1/60 s`,
18.900 passos por execução e HP elevado somente em memória. O
modo HorizontalSlash permite passivos e a progressão natural dessa
arma. O modo natural começa com HorizontalSlash e adquire armas
pelas escolhas. O modo controlado começa com os quatro ativos
nos níveis 6/3/2/2 e aplica as escolhas automáticas de passivos.
As nove execuções usaram 0 XP concedido. Três processos rodaram
em paralelo no Windows, com Ryzen 5 5600 e Python 3.12.6. Os
números de CPU por passo excluem tempo em fila.

| Modo | Seed | Pico ativo | Mortes | Nível | XP coletado | XP no mundo | CPU ms/passo | Fator de parede |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HorizontalSlash | 1 | 159 | 566 | 8 | 312 | 600 | 0,725 | 22,78× |
| HorizontalSlash | 2 | 174 | 616 | 8 | 301 | 696 | 1,300 | 12,63× |
| HorizontalSlash | 3 | 151 | 644 | 9 | 350 | 689 | 0,599 | 27,43× |
| Natural | 1 | 169 | 567 | 9 | 362 | 567 | 0,957 | 17,16× |
| Natural | 2 | 149 | 637 | 10 | 423 | 589 | 0,871 | 18,73× |
| Natural | 3 | 151 | 726 | 9 | 375 | 750 | 0,546 | 30,22× |
| Níveis controlados | 1 | 131 | 1.315 | 7 | 230 | 1.844 | 0,422 | 39,09× |
| Níveis controlados | 2 | 127 | 1.243 | 7 | 241 | 1.725 | 0,432 | 37,98× |
| Níveis controlados | 3 | 137 | 1.298 | 7 | 240 | 1.811 | 0,416 | 39,69× |

Todas as execuções completaram 315 s e conservaram XP. O JSON inclui
população total e por tipo, mortes, dano e mortes por arma e o XP
restante dentro do nível e no mundo em cada minuto e aos 315 s.
[Benchmark bruto](../../MULTIWEAPON_BENCHMARK.json)

```powershell
& '.\.venv\Scripts\python.exe' -m vs_sim.weapon_telemetry '<diretório da sessão>'
& '.\.venv\Scripts\python.exe' -m vs_sim.multiweapon_validation --seeds 1 2 3 --workers 3
```

## Pendências

- Investigar a sobreposição máxima de 32,17% na amostra dos 300 s.
- Investigar a redução do cercamento de 100 para 55 entre 300 s e 315 s.
- Caracterizar a população regular elevada.
- Ampliar o registro cronológico para mudanças em todos os controles
  de desenvolvimento. O relatório atual data as edições de equipamento.
