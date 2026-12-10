# Etapa 5.1 — Atributos, passivos e níveis de armas

`forest_attributes_315s.json` é o perfil padrão do visualizador. Os perfis das etapas anteriores continuam disponíveis por `--config`. Os arquivos da pasta `config` e do pacote `vs_sim/data` contêm a mesma configuração do perfil novo.

```powershell
python -m vs_sim.viewer
python -m vs_sim.viewer --dev
python -m vs_sim.viewer --config config/forest_multiweapon_315s.json
```

## Auditoria inicial

| Arquivo | Implementação encontrada | Lacuna abordada nesta etapa |
|---|---|---|
| `attacks.py` | Retângulos, níveis 1–6 e fila determinística de golpes com um registro de acerto por ataque | Quantidade própria e bônus externos, orientação por emissão, níveis 7–8 e crescimento das dimensões nos níveis superiores |
| `circular_weapons.py` | Órbita aderente ao jogador, aura renovada em cada ativação, reflexão especular em retângulo de emissão | Parâmetros intrínsecos separados da recarga e da vida efetiva, níveis 1–8 e reacerto persistente por alvo da aura |
| `progression.py`, `sim.py` | XP cumulativo, seleção headless, pausa de level-up, Might intrínseco e dois passivos de multiplicadores fixos | Fontes de atributos, inventários de seis ativos e seis passivos, doze passivos e balanço separado de Growth |
| `config.py`, `viewer.py` | Definições parciais por nível e painel de edição de equipamentos | Modelo por nível validado, ofertas com prévia efetiva e edição de todos os atributos durante a partida |
| [`WEAPON_TELEMETRY.json`](../experiments/mechanics/data/WEAPON_TELEMETRY.json), [`MULTIWEAPON.md`](../experiments/mechanics/MULTIWEAPON.md), [`MULTIWEAPON_BENCHMARK.json`](../experiments/mechanics/data/MULTIWEAPON_BENCHMARK.json) | Extração experimental e comparação da Etapa 5 | Comparação das mesmas seeds com o perfil de atributos e cruzamentos adicionais de seleções, geometria e limites |

### Sessão de referência

Os arquivos `events.jsonl`, `entities.jsonl` e `input-replay.jsonl` da sessão `20261125-224131-866f3382c979449dad7e960df9a6dff5` têm esquema 1, 16.215 registros de eventos, 3.408 amostras de entidades e 22.248 frames de replay. A plataforma da coleta local é Windows. Os cabeçalhos registram a versão do esquema e a build do jogo permanece desconhecida. O cruzamento por partida e frame Unity usa o relógio de jogo, que chegou a 343,053 s. [Telemetria por nível](../experiments/mechanics/data/WEAPON_TELEMETRY.json) · [Cruzamentos da Etapa 5.1](../experiments/mechanics/data/ATTRIBUTE_VALIDATION.json)

- O jogador iniciou com 120 HP máximos, armadura 1, `magnet_radius_raw = 30` e fatores brutos de área, cooldown, duração e movimento iguais a 1. `power_ups` listou os IDs 26, 24 e 28 no nível 10 e 21 no nível 5, com a lista `disabled` vazia. A correspondência desses IDs com bônus efetivos ficou indeterminada. A configuração parte dos atributos efetivamente observados e deixa a fonte `permanent` vazia.
- A seleção do tipo 57 ocorreu em 210,902 s. A armadura passou de 1 para 2 na amostra de 210,935 s. Antes da seleção do tipo 55 em 288,219 s, o HorizontalSlash nível 5 gerou dois golpes em 21 ativações. Depois, 34 ativações geraram três e uma teve amostragem incompleta. No mesmo corte, o BouncingProjectile nível 2 passou de 21 ativações com um projétil para 18 com dois e uma com um. Isso sustenta inferir um bônus externo de Amount. As nove ativações orbitais de nível 3 com três projéteis ocorreram após essa seleção.
- Em 88,101 s, 149,518 s, 174,168 s e 259,902 s, o novo nível de HorizontalSlash disparou no mesmo instante de jogo da seleção. O mesmo ocorreu para OrbitalProjectile em 131,135 s e 290,219 s e para BouncingProjectile em 225,785 s. A política de rearmar a arma escolhida no primeiro passo físico retomado segue essa evidência. A fase de disparo inicial ao adquirir uma arma permanece provisória.
- Para HorizontalSlash, os lags medianos por ordem foram aproximadamente 0,00, 0,10 e 0,20 s. As posições de referência dos projéteis apareceram a +0,16, +0,32 e +0,48 no eixo Y experimental. A posição do projétil, o centro físico e a origem do corpo são campos distintos. A mediana da largura física nas amostras de overlap ficou próxima de 0%, 17%, 33% e 50% das dimensões plenas nos primeiros quatro instantes, alcançando 100% em cerca de seis passos. A origem foi ancorada ao jogador em cada emissão. A inversão de lado com mudança de orientação é sustentada pela documentação pública. A captura isolou poucos casos com mudança de lado entre duas emissões. [HorizontalSlash, referência pública](https://vampire.survivors.wiki/w/Whip)

## Composição dos atributos

`PlayerStats` reúne o valor efetivo de 16 atributos. A configuração `progression.player_stats` separa bases, melhorias permanentes e limites opcionais. A progressão acrescenta o bônus intrínseco por nível, os efeitos de cada passivo e as fontes temporárias nomeadas. Dados próprios de arma ficam em `WeaponDefinition` e nas linhas `WeaponLevelDelta`. `EffectiveWeaponStats` é o resultado usado pelo runtime de cada arma.

| Operação de configuração | Regra |
|---|---|
| `flat` | Soma quantidade ou unidade absoluta à base |
| `percent` | Soma incrementos em relação à base ajustada e aplica o fator `1 + soma` |
| `multiply` | Multiplica o resultado pelos fatores acumulados |
| `set` | Aplica um valor absoluto. Com vários valores absolutos, prevalece o último na ordem das fontes |
| `bounds` | Aplica os limites explícitos ao valor efetivo. O perfil usa somente o teto intrínseco de Might e o domínio de cada atributo |

Com os modificadores normais, o resultado é `(base + soma_flat) × (1 + soma_percent) × produto_multiply`. A ordem das fontes para `set` é intrínseca, permanente, inventário e temporária. Amount e Revival usam contagens inteiras. Might, Area, ProjectileSpeed, Duration, Cooldown e Growth têm fator neutro 1. MaxHealth e Armor usam HP, Recovery usa HP/s, MoveSpeed usa unidades de mundo/s e Magnet usa unidades de mundo. A base medida contém 120 HP, armadura 1, movimento de 0,9075 e raio magnético de 0,30. Luck, Curse, Greed e Revival estão reservados para efeitos futuros. Curse fica fora do cálculo de dano.

Character01 recebe `min(0.50, 0.10 × piso(nível / 10))` de Might intrínseco, somado ao bônus percentual de DamageCharm. Com DamageCharm 3 e nível 10 do personagem, Might vale 1,40. CooldownCharm 5 produz 0,60, AmountCharm 2 acrescenta dois projéteis e ProjectileSpeedCharm 5 e DurationCharm 5 produzem 1,50 cada. [Bônus intrínseco documentado](https://vampire.survivors.wiki/w/Antonio_Belpaese) · [Tabela dos doze passivos](../experiments/mechanics/data/PASSIVE_LEVELS.json)

HealthCharm usa `1,2^nível`, chegando a 298,5984 HP máximos com a base de 120. Aumentar o máximo conserva o HP atual. Reduzir o máximo limita o HP atual ao novo máximo. Recovery soma sua taxa por passo físico e respeita o limite de HP. Armor reduz o dano de contato de acordo com o piso do perfil. MoveSpeed alimenta o deslocamento do núcleo. [Comportamento documentado do máximo de HP](https://vampire.survivors.wiki/w/Hollow_Heart)

MagnetCharm aplica seu fator acumulado ao raio magnético após os bônus fixos e percentuais do personagem. No nível 5 o raio de 0,30 passa a 1,1940075 unidade. A atração usa o índice existente e o raio de coleta física segue a geometria do jogador e da gema. A composição com fontes adicionais é uma aproximação configurável. [Multiplicadores documentados](https://vampire.survivors.wiki/w/Attractorb)

Growth credita `XP bruto coletado × (Growth − 1)` como bônus separado. O cálculo cumulativo conserva a parte fracionária e aplica os limiares `5 × (nível − 1)²`. O relatório mantém dois balanços independentes:

```text
xp_generated = xp_collected + xp_available
xp_total = xp_collected + xp_growth_bonus + xp_granted
```

`xp_collected` contém o valor físico coletado, `xp_available` o saldo de gemas e `xp_granted` a concessão artificial. O bônus afeta novas coletas. [Bônus documentado de Growth](https://vampire.survivors.wiki/w/Crown)

## Equipamentos ativos

Cada linha configurada define poder interno, quantidade própria, área, velocidade relativa, duração e recarga. As colunas de poder exibido são referências documentais. A conversão para a escala interna divide a potência exibida por 10, derivada dos pares observados nos níveis iniciais. A proveniência por campo e nível está nas tabelas. [Valores dos oito níveis](../experiments/mechanics/data/WEAPON_LEVELS.json) · [Matriz aplicada](../experiments/mechanics/data/WEAPON_STAT_COMPATIBILITY.json)

Somente os atributos compatíveis entram nas fórmulas. Para as quatro armas, `dano = poder_interno × Might` e `escala_linear = área_própria × Area`. A quantidade de Slash, Orbit e Bounce soma a quantidade própria a Amount. A velocidade da órbita e do projétil ricocheteante multiplica a velocidade de referência pelo fator acumulado da arma e por ProjectileSpeed. O fator por nível de velocidade é aditivo dentro da tabela, por exemplo 100%, 130%, 160% para a órbita. O produto que combina o nível e o atributo externo permanece uma aproximação.

| Arma | Geometria, ciclo e reacerto efetivos |
|---|---|
| HorizontalSlash | Nível 1 usa 1,47 × 0,22 unidade, offsets físicos ±0,64 e −0,16 e vida de 0,216 s. As larguras e alturas multiplicam pela escala de área. Os offsets mantêm a escala medida, com −0,16 unidade adicional de Y por ordem de golpe. A partir do nível 2 o retângulo cresce linearmente até a dimensão plena em 0,10 s. Cada disparo agenda golpes em `i × 0,10 s`. Os lados alternam tomando a orientação horizontal no passo da emissão. O retângulo permanece ancorado no ponto de cada emissão e o acerto é individual por golpe. Duas ativações podem coexistir. O ciclo é `1,35 × Cooldown` e a cadência do agendador tem resolução mínima de 1/60 s. O modo normal usa dano direto sem crítico. |
| OrbitalProjectile | As posições se distribuem em ângulos igualmente espaçados, com raio orbital `0,50 × escala_linear` e velocidade angular de referência de 2,19 rad/s no eixo do simulador. O raio físico estabiliza em `0,104 + 0,024 × (escala_linear − 1)`, ajuste provisório aos raios 0,104 e 0,110 observados em área 1 e 1,25. A posição segue o jogador. A vida efetiva é `duração_própria × Duration + 0,50 s` e o ciclo é `duração_própria + 3,0 s × Cooldown`, o que reproduz 3,5 s de vida e 6,0 s de ciclo no nível 1 neutro. Pode haver duas gerações simultâneas quando a vida supera o ciclo. Reacerto nominal de 1,7 s por projétil e alvo, conforme a referência pública. |
| DamageAura | Corpo contínuo centrado no jogador, com raio `0,32 × escala_linear`, equivalente a 0,448 no nível 2 neutro. O primeiro contato pode causar dano imediatamente. Cada alvo ganha um prazo com `recarga_própria × Cooldown` a partir do acerto. Sair da área conserva o prazo já iniciado. O nível e os atributos atuais alimentam o próximo acerto. |
| BouncingProjectile | Raio `0,08 × escala_linear`, velocidade de referência 1,815 unidade/s e 2,178 no nível 2 neutro. Vida efetiva `duração_própria × Duration + 0,10 s`. Emissões escalonadas em 0,20 s e ciclo de `3,0 × Cooldown`. Cada projétil perfura alvos e rastreia reacertos de 0,50 s separadamente. A reflexão especular usa o retângulo configurável de 8,60 × 5,40 unidades preso à origem de emissão durante a vida do projétil. |

As extensões de vida de 0,50 e 0,10 s são ajustes provisórios com base na diferença medida entre configuração e remoção. O crescimento orbital em 0,50 s nas extremidades da vida e o deslocamento lateral do seu círculo de 0,026 unidade usam o modelo anterior como ponto de partida. O reacerto orbital amostrado incluiu 0,033 s no nível 2 e mediana de 1,95 s no nível 3. A relação entre esses reacertos curtos, a colisão e eventuais limpezas de temporizadores exige mais amostras. [Ciclo, níveis e reacerto documentados da órbita](https://vampire.survivors.wiki/w/King_Bible)

A telemetria da aura mede raio e poder nos níveis 1–2. Os níveis superiores usam os valores de dano derivados da escala interna. O modelo contínuo segue a documentação de reacerto individual. A regra de resistência a knockback e congelamento permanece pendente de calibração e depende de efeitos ausentes neste perfil. [Níveis e comportamento documentados da aura](https://vampire.survivors.wiki/w/Garlic)

Na comparação de ricochete, 105 emissões tinham remoção e velocidade inicial associáveis. Projetando trajetórias sem reflexão a partir da posição do jogador no replay, 84 cruzariam o retângulo de emissão atual, 98 cruzariam um retângulo com as dimensões da câmera fixado na emissão, e 93 cruzariam os limites de uma câmera móvel. A sessão tem zero amostras de overlap do tipo 11 e a leitura de `hard_bounds` falhou. Essas contagens distinguem as hipóteses geométricas e deixam a fronteira física indeterminada. A regra simulada conserva o retângulo provisório e o reacerto nominal documentado. Interação com obstáculos e reinícios coletivos de reacerto por ricochete ficam pendentes. [Comportamento documentado do ricochete](https://vampire.survivors.wiki/w/Runetracer)

## Inventário, pausa e ferramentas

O inventário permite até seis ativos e seis passivos. Opções válidas consideram capacidade por categoria, nível máximo, `requires`, `unlock_level` e disponibilidade da implementação. Ofertas são amostradas sem reposição com o RNG da progressão. Os pesos provisórios são 1,30 para Orbit e Aura, 1,15 para Bounce e 1,00 para os demais. `choose_upgrade` conserva a API headless. `preview_upgrade` compara o antes e o depois sem consumir RNG. A política automática usa a primeira opção sorteada.

Durante uma escolha pendente o relógio, as emissões e os reacertos ficam pausados. A melhoria natural de uma arma temporizada rearma a arma selecionada para o primeiro passo retomado. Projéteis ativos e emissões já enfileiradas preservam os parâmetros capturados. Os prazos dos outros equipamentos seguem a agenda em curso. Os passivos e os ajustes de desenvolvimento afetam as próximas ativações, e a aura atualiza geometria e poder no passo seguinte. Prazos de reacerto já definidos pela aura conservam o instante original. A preservação das entidades e filas em curso é uma política provisória.

No modo de desenvolvimento, **F12** abre equipamentos e **Tab** alterna entre equipamentos e atributos. No inventário, **↑↓** seleciona, **←→** muda o nível, **Enter** concede, **End** maximiza, **Del** remove, **I** isola a arma mantendo os passivos e **H** alterna sua hitbox. O painel mostra a quantidade efetiva e o tempo restante para disparo, emissão adicional e os reacertos mais próximos por ataque/alvo. Na tabela de atributos, **↑↓** seleciona o campo e **Enter** edita seu valor absoluto. A entrada aceita vírgula ou ponto decimal. **R** restaura os valores calculados pelas fontes do perfil e do inventário. **F4** e **F5** permitem inspecionar mudanças com ataques em curso. O relatório de **F10** data as edições pelo relógio de jogo.

## Reproduzir a validação

Na raiz do projeto, com o ambiente Python já configurado:

```powershell
python -m pytest -o addopts= -q
python -m vs_sim.attribute_validation --seeds 1 2 3 --recording '<diretório da sessão>' --output comparacao.json
```

As execuções comparáveis usam movimento circular, passo de 1/60 s, escolha automática da primeira opção e 0 XP artificial. O HP controlado pertence à bancada e permite medir as seis ondas em 18.900 passos. O relatório também inclui as tentativas com HP normal do perfil de atributos. As tabelas registram população e composição por minuto, mortes, dano atribuído por arma, nível, inventário, XP bruto, bônus de Growth, saldo de gemas e tempo de CPU e parede. [Relatório quantitativo](../experiments/mechanics/data/ATTRIBUTE_VALIDATION.json)

| Perfil | Seed | Pico | Mortes | Nível | XP bruto | Growth | XP no mundo | CPU ms/passo | Fator de parede |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Multiarmas | 1 | 169 | 567 | 9 | 362 | 0 | 567 | 0,875 | 18,93× |
| Atributos | 1 | 205 | 564 | 8 | 297 | 22,08 | 624 | 1,274 | 12,99× |
| Multiarmas | 2 | 149 | 637 | 10 | 423 | 0 | 589 | 0,790 | 20,91× |
| Atributos | 2 | 185 | 586 | 12 | 571 | 39,52 | 368 | 1,055 | 15,73× |
| Multiarmas | 3 | 151 | 726 | 9 | 375 | 0 | 750 | 0,499 | 33,26× |
| Atributos | 3 | 151 | 591 | 8 | 242 | 12,96 | 675 | 0,696 | 23,66× |

As seis execuções controladas completaram 315 s com ambos os balanços de XP corretos. Em Windows 11 com Python 3.12.6, o custo médio de CPU da comparação passou de 0,721 para 1,008 ms/passo. O novo catálogo muda as ofertas feitas pela política, o que também altera a composição do inventário e a carga por passo. Com HP normal, as três seeds do perfil de atributos encerraram em 36,37, 41,25 e 59,38 s com a mesma política.

A suíte passou de 302 para 424 testes aprovados. No replay isolado com 3.533 atualizações, os perfis calibrado e de atributos produziram erro médio de 0,00003091, máximo de 0,00008281 e final de 0,00008277 unidade de mundo.

As lacunas experimentais concentram-se nos efeitos combinados de Area, ProjectileSpeed e Duration, no primeiro disparo de cada aquisição, na evolução dos offsets do centro físico, nos limites de ricochete e na resistência a status. A formação, a travessia e a remoção de SwarmEnemy01 têm calibração própria no perfil de atributos e no RL. Os demais desvios de formação, remoção e população da Etapa 5 seguem registrados para investigação. [Calibração das hordas](../experiments/calibration/SWARM_CALIBRATION.md) · [Pendências da Etapa 5](../experiments/mechanics/MULTIWEAPON.md#pendências)
