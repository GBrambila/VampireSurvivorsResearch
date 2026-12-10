# Referências de mecânicas do jogo original

As primeiras comparações usaram Mad Forest em modo Normal, com Antonio Belpaese e seu Chicote inicial, sem modificadores opcionais. Para calibrar uma regra, registre a plataforma e o build em que foi medida. Os dados abaixo reúnem referências documentais para comparar com o motor. O perfil MVP preserva seus valores provisórios. [Configuração legada](../config/waves_0_5min.json) · [Contexto do projeto](PROJECT_CONTEXT.md)

## Personagem e arma

- Antonio começa com 120 de HP máximo, +1 de armadura e o Chicote. Seu bônus de Might aumenta 10% a cada 10 níveis, limitado a 50%. São atributos próprios do personagem. [Antonio Belpaese, wiki oficial](https://vampire.survivors.wiki/w/Antonio_Belpaese)
- O Chicote tem dano base 10 e cooldown base de 1,35 s. O ataque horizontal afeta inimigos na área e ignora modificadores de Speed e Duration. A wiki condiciona críticos do Chicote à Arcana Slash. [Chicote, wiki oficial](https://vampire.survivors.wiki/w/Whip)
- Bloody Tear é a evolução do Chicote com Hollow Heart. O nível máximo do Chicote é 8, e a evolução por baú depende de sua elegibilidade. Essa progressão fica fora da primeira comparação de combate. [Chicote](https://vampire.survivors.wiki/w/Whip) · [Evoluções, wiki oficial](https://vampire.survivors.wiki/w/Evolution)

## Fase, inimigos e experiência

- A fase Normal lista 10 inimigos iniciais e duração de 30:00. A tabela da wiki distingue quantidade mínima de inimigos, intervalo de spawn e eventos. No simulador, `max_alive` funciona como teto. Preserve a distinção entre esse teto e o mínimo ao calibrar cada onda. [Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest) · [Inimigos, wiki oficial](https://vampire.survivors.wiki/w/Enemy)
- A ficha do Pipeestrello pequeno (`BAT1`) registra 1 HP e Power 5. A abertura da fase Normal lista outra variante. Preserve a identificação da variante ao comparar telemetria. [Pipeestrello](https://vampire.survivors.wiki/w/Pipeestrello) · [Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest)
- As fichas do bestiário registram Zombie com 10 HP e Power 10, Skeleton com 15 HP e Power 10 e Ghost com 10 HP e Power 5. São valores das fichas, sem afirmar que os três aparecem a 00:00 ou que todas as variantes têm os mesmos atributos. Power é o dano de contato antes de modificadores, como armadura. [Zombie](https://vampire.survivors.wiki/w/Zombie) · [Skeleton](https://vampire.survivors.wiki/w/Skeleton) · [Ghost](https://vampire.survivors.wiki/w/Ghost) · [Inimigos](https://vampire.survivors.wiki/w/Enemy)
- A wiki registra 5 XP do nível 1 ao 2 e 15 XP do nível 2 ao 3. Os 50 XP citados no rascunho correspondem a uma gema obtida de fonte luminosa. As gemas podem ser atraídas pelo jogador, e a subida de nível normalmente abre uma escolha de melhoria. [Subida de nível](https://vampire.survivors.wiki/w/Level_up) · [Gemas de experiência, wiki oficial](https://vampire.survivors.wiki/w/Experience_Gem)

## Dados a validar

- Geometria das hitboxes, alcance absoluto do ataque, intervalos efetivos de contato, conversão de unidades de velocidade, distância de spawn e despawn e raio de atração. Registre como desconhecido o que ainda não foi medido. A forma e o diâmetro do sprite, isoladamente, não medem a hitbox.
- Confirme build, modos habilitados e regras nas transições de onda do recorte medido. A transição em 05:00 foi um dos alvos da calibração inicial. O JustGameGuides atribui seus dados à build 25016043. A documentação consultada emprega `Enemy minimum` na wiki e `alive` no guia, então valide a semântica e as condições da medição antes de comparar com o simulador. [Guia de Mad Forest](https://justgameguides.com/game/vampire-survivors/stages/mad-forest) · [Wiki de Mad Forest](https://vampire.survivors.wiki/w/Mad_Forest)
