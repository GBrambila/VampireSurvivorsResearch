# Calibração da extensão de Mad Forest

O recorte experimental termina em **487 s de tempo ativo**. O perfil tem capacidade física até 488 s, dentro da onda documentada de 480–540 s. Esse segundo adicional permite ao Gymnasium sinalizar truncamento a 487 s e entregar ao SB3 a última observação viva. Morte nesse mesmo tick tem precedência. O enxame seguinte, aos 495 s, fica fora do recorte.

## Fontes e cobertura

- O manifesto Steam local de `1794680` registra a build **25984009**. O arquivo `globalgamemanagers` identifica a versão **1.16.111**. Os registros `FOREST` em `STAGE_DATA` e as fichas em `ENEMY_DATA` foram conferidos diretamente no `resources.assets` local, somente para leitura. Os parâmetros das quatro ondas coincidem com a tabela HypeGeiger para 1.16.111. O JustGameGuides indica a build **25016043** e corrobora as populações mínimas. [HypeGeiger](https://hypegeiger.com/vampire-survivors/stages/mad-forest/) · [JustGameGuides](https://justgameguides.com/game/vampire-survivors/stages/mad-forest) · [Notas oficiais da versão](https://store.steampowered.com/news/app/1794680/view/675134162359815492)
- A captura humana `20261129-232911-15700c47fdee44539c15ac853ace40e0-r000001` cobre **456,070574 s**, com Antonio e Whip como única arma. No mesmo PC, a captura JEV `20261127-010144-a94929d457004d66a824705d68a60efb-r000003`, em `BepInEx/recordings`, estende a observação até **565,838143 s**. A segunda partida também tinha Knife e King Bible aos 487 s. Ambas fecharam e drenaram as filas de eventos e entidades sem descartes registrados. A primeira serve de referência de composição e combate com Whip. A segunda confirma as gerações e os atributos da onda dos 480 s em outra trajetória. O build de cada gravação é desconhecido. [Auditoria anterior da partida humana](../../../../../../reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md)
- Os eventos de spawn foram cruzados por frame Unity com o relógio ativo de `input-replay.jsonl`. A primeira amostra de um corpo em `entities.jsonl` pode chegar depois do evento. O chefe de 480 s, por exemplo, nasceu às **480,004078 s** e apareceu na primeira amostra às **480,037412 s**. As identidades e os hashes usados estão em [calibration-sources.json](../../../reports/g5-long-horizon-v1/calibration-sources.json).

## Ondas e formações

| Tempo | Composição estática e IDs JEV | Mínimo | Período nominal | Evidência aplicada |
| --- | --- | ---: | ---: | --- |
| 300–360 s | Green Mudman, 18 | 10 | 1 s | 59 e 58 nascimentos nas duas capturas. O perfil histórico cobre 300–315 s. O trecho 315–360 s retoma seus pulsos a partir de 316 s |
| 360–420 s | Zombie e Green Mudman, 7 e 18 | 20 | 0,5 s | As duas capturas registram 118 e 119 nascimentos por espécie, respectivamente. No regime de população suficiente, nasce um de cada por pulso |
| 420–480 s | BAT2, BAT3 e Gray Mudman, 1, 2 e 17 | 80 | 0,5 s | A captura até 565 s registra 160, 160 e 158 nascimentos. As duas variantes de morcego têm os mesmos HP, velocidade e Power, com tamanhos distintos |
| 480–487 s | Zombie, 7, e um Giant Bat | 100 | 1,5 s | Pulsos aos 481,504, 483,004, 484,504 e 486,004 s. Foram registrados lotes de 2, 2, 2 e 6 zumbis |

O mínimo aciona reposição. A geração e a reposição por pulsos usam o código já calibrado, com 300 como teto técnico de inimigos comuns e os mesmos retângulos periféricos. Aos 481,5 e 486 s, por exemplo, o contador nativo estava em 99 e 95 para o mínimo 100. Os lotes de 2 e 6 são compatíveis com um inimigo periódico mais a reposição do déficit. A comparação de contadores depende de quais especiais e entidades distantes entram na contagem nativa. Os nascimentos na captura longa entre 360 e 487 s foram observados até aproximadamente ±4,5 u em X e ±3,1 u em Y relativos ao jogador. O simulador conserva a aproximação espacial anterior.

- **Cerco dos 300 s.** As duas gravações têm 100 flores e um Mantichana. O HP inicial observado das flores foi 30 com jogador no nível 10 e 12 no nível 4, seguindo Contact Fidelity V1. Os sinais de morte das flores concentram-se entre 330,019 e 331,503 s. Os respectivos fluxos de gemas ficaram sem publicação de XP entre 329 e 332 s. O simulador mantém o cerco ativo até 330 s e retira os sobreviventes pela duração do evento. Janelas internas de animação podem retardar a remoção no original.
- **Enxames.** Cada formação observada tem 50 indivíduos do tipo 6. Aos 425, 430 e 435 s houve disparos nas duas capturas. A partida com Whip também teve um lote a 440 s. A mais longa teve um lote a 445 s. A chance nominal de 10% no minuto 6 e de 80% no minuto 7 vem da tabela local. A repetição é interpretada como tentativas adicionais em passos de cinco segundos. A leitura tem apoio na onda de 480 s, em que `repeat=2` gerou lotes aos 495, 510 e 525 s. Assim, o perfil oferece duas tentativas entre 365 e 370 s e seis entre 425 e 450 s, usando o RNG da simulação. A probabilidade efetiva com sorte e a ordem exata dos sorteios continuam aproximadas. [Referência de parâmetros de eventos](https://teemo.dev/game-design/vampire-survivors/systems/stages-and-enemies-reference/)
- **Chefes tardios.** Glowing Bat nasceu com 20 e 60 HP nos níveis 4 e 12, confirmando o multiplicador 5 do `BAT4` na onda de 420 s. Giant Bat corresponde ao tipo 51, com **27 HP**, Power 10 e velocidade nominal medida de **0,35574 u/s**. Esses valores resolvem a diferença de escala em relação aos 270 HP publicados. Os chefes tardios persistem fora do retângulo de remoção durante o recorte. Essa aproximação é apoiada pelo Glowing Bat das duas capturas, inclusive amostras além do retângulo, e pela persistência do Giant Bat na captura longa após a transição dos 480 s. Os eventos de 60, 180 e 300 s mantêm suas regras históricas.

## Geometria e experiência

O tipo 17 tem 7 HP, Power 10, velocidade 0,25410 u/s e raios observados de 0,136, 0,140 e 0,148 u. O tipo 51 tem corpo circular, com raio de 0,150 u na entrada do chefe e de 0,153 u em exemplares posteriores do mesmo tipo. Os offsets do perfil são representantes observados por tamanho. Variações de pose continuam aproximadas. A geometria v3 aplica a mesma escala de DR aos raios e offsets. Glowing Bat mantém centro aproximado para evitar introduzir uma tabela de offsets no tipo 3 que também alteraria seus exemplares históricos.

As fichas locais registram XP 2,5 para Gray Mudman e Giant Bat, e XP 30 para Glowing Bat. A projeção inteira usa 2 para os dois primeiros e o valor estático 30 para Glowing Bat. Para Gray Mudman, a associação local de gemas aos óbitos na captura humana encontrou cinco valores 2 e três valores 3. O arredondamento exato e os drops dos dois chefes tardios ainda exigem observação direta. As espécies herdadas mantêm as regras de drop do G5. A oferta de upgrades preserva um ativo, Whip, e os passivos do perfil de origem. Baús, obstáculos e outros itens do mapa ficam fora deste modelo.

O encoder mantém seus 6.200 campos. Os tipos 17 e 51 entram na categoria existente `type_other`. O tipo 51 é prioritário e o tipo 17 é comum. Os atributos físicos, as máscaras e o censo continuam disponíveis. A geometria de contato permanece Contact Fidelity V1.

## Limites para a próxima calibração

Há evidência local de composição, geração e atributos até 487 s suficiente para a continuação **experimental**. A comparação em condições idênticas de equipamento ainda depende de uma captura Normal com Antonio e apenas Whip que atravesse pelo menos 500 s. Três campos ajudariam a resolver as aproximações restantes.

1. Tempo, minuto, índice e resultado de **cada tentativa** de enxame em 360–450 s, com sorte e modos ativos, incluindo falhas do sorteio. Os spawns bem-sucedidos já estão publicados.
2. ID do inimigo de origem no drop dos tipos 3, 17 e 51, com XP bruto antes da conversão e valor inteiro criado. Os eventos atuais registram o valor da gema e o óbito separadamente.
3. Motivo de remoção dos tipos 16, 3, 51 e 53, com instante de perda da colisão. Isso separa tempo ativo de animação e saída espacial.

O perfil dá continuidade à calibração anterior a 315 s. A vida estendida do cerco começa a ter efeito na fronteira de 315 s, que no cenário histórico já encerra a partida. O comparativo usa suas ações, RNG e tempo até esse corte.
