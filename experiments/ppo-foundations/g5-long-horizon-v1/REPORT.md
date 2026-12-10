# G5-long-horizon-v1

A etapa parte do G5-final em **5.788.160 transições**, das quais 2.998.272 são posteriores a F-best. A meta é adicionar **2.998.272** e atingir **8.786.432**. O checkpoint publicado da origem permanece válido com os mesmos hashes. A execução de produção aguarda acionamento manual. [Plano vinculado à origem](../../../reports/g5-long-horizon-v1/training-plan.json)

O perfil estende Mad Forest até o truncamento externo de **487 s** com Contact Fidelity V1. As tabelas locais da versão 1.16.111 e uma captura JEV que ultrapassa o novo horizonte sustentam a composição e os encontros tardios. A captura mais longa usou armas adicionais. As chances efetivas de enxame e alguns drops de XP ficam como aproximações. [Calibração e próximas medições](../../calibration/g5-long-horizon-v1/CALIBRATION.md) · [Fontes e hashes](../../../reports/g5-long-horizon-v1/calibration-sources.json) · [Quadros do simulador](../../../reports/g5-long-horizon-v1/ondas-simuladas.png)

## Recompensa defensiva V1

A cada decisão, a recompensa conta **+0,10/s ativo**, **+0,05 por XP bruto coletado**, **−2 em morte** e **0,9998 × Φ(HP final) − Φ(HP inicial)**. A função usa a fração de HP limitada a [0, 1], com potencial 0 em HP zero, 0,47 em 70% e 0,5 em 100%. A amostra final incorpora as mudanças de HP máximo aplicadas durante a transição. O termo de HP em HP constante é `(gamma − 1) × Φ`. Os quatro componentes são publicados separadamente.

Em um terminal verdadeiro, o potencial final é zero. No truncamento, o Gymnasium entrega a observação final real antes do reset e o SB3 adiciona `gamma × V(observação final)` ao alvo. O valor de continuação após 487 s ainda depende do aprendizado do crítico. Com o mesmo desconto no shaping e no objetivo-base, a soma descontada dos termos de potencial se reduz a uma constante inicial e ao termo de fronteira compensado pela terminação ou pelo bootstrap coerente. Sob essas condições, a política ótima do **novo objetivo-base** é preservada. Um ciclo de dano e cura com o mesmo HP inicial e final tem a mesma contribuição descontada de potencial que a permanência no HP inicial pelo mesmo número de decisões. A aproximação do crítico e o horizonte das amostras podem afetar a dinâmica de aprendizado.

## Continuação e monitoramento

| Parâmetro | Valor efetivo |
| --- | --- |
| Arquitetura | Deep Sets V2-G, 268.698 parâmetros |
| Encoder | Defensivo v3, 6.200 entradas, sem mudança de layout |
| Ações e relógio | Nove ações, 4 ticks por decisão, 60 Hz |
| Paralelismo e rollout | Oito ambientes, 2.048 transições e 256 decisões por ambiente |
| Otimização | Adam preservado, LR constante 0,00005, minibatch 256, quatro épocas |
| Desconto e regularização | Gamma 0,9998, GAE 0,95, entropia 0,01, clip 0,20, valor 0,50, norma máxima 0,50 |
| DR | Seed 41280927, 50% originais, velocidade e raio independentes em [0,8, 1,2] |
| Desenvolvimento | Seeds 2001–2005, física nominal e inferência determinística |
| Painel independente | Seeds 2101–2120, física nominal, ambos os modos |

Na transferência, **ator, crítico, 68 estados do Adam e cursores dos oito ambientes** são preservados. O processo abre novos episódios a partir dos cursores herdados. O modelo e o buffer passam a usar o desconto 0,9998. A recompensa de XP e o desconto modificam os alvos do crítico. Os valores iniciais ainda representam o objetivo anterior, e a escala de valor pode variar durante a adaptação. As amostras de treinamento registram critic loss, explained variance, KL, entropia, clip fraction, normas de gradiente, valor anterior, alvos e vantagens. [Configuração PPO](../../../config/rl_ppo_487s_defensive_v1.json)

O runner publica checkpoints a cada cinco minutos ativos, avalia a cada dez minutos ativos e nos marcos publicados. A avaliação inicial ocorre antes da primeira otimização. `development.jsonl` guarda os episódios e agregados, inclusive cauda da sobrevivência, mortes prematuras, alcance de 240 a 487 s, XP/min, HP por marco e onda, HP perdido e contatos por minuto de exposição. O HP incondicional contabiliza a morte anterior como zero. O HP entre sobreviventes aparece em separado. Contatos físicos incluem os bloqueados pela trava e são discriminados dos contatos com dano. Exposição zero produz taxa indisponível. As seeds finais 3001–3010 permanecem reservadas.

## Referência congelada no perfil de 487 s

| Modo | Partidas | Mínimo | P05 | P10 | Mediana | Média | Máximo | XP médio | Alcance de 315 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Determinístico | 20 | 123,87 s | 132,32 s | 133,82 s | 262,44 s | 244,97 s | 355,82 s | 341,50 | 15% |
| Estocástico | 20 | 128,87 s | 176,32 s | 195,38 s | 276,11 s | 261,89 s | 314,23 s | 277,05 | 0% |

As 40 partidas alcançaram 120 s e terminaram antes de 360 s. Nas 37 mortes anteriores a 315 s, tempo, XP, dano recebido e contagem de ações coincidiram com o painel histórico por seed e modo. Cortar os tempos restantes em 315 s reproduziu exatamente os 40 tempos de sobrevivência arquivados. A referência determinística de desenvolvimento teve 300,71 s e 459,6 XP em média nas cinco seeds. [Episódios independentes](../../../reports/g5-long-horizon-v1/g5-final-487s-independent.json) · [Avaliação inicial do smoke](../../../reports/g5-long-horizon-v1/transfer-validation.json)

## Transferência e retomada verificadas

Os tensores de pesos e o Adam inteiro tiveram hashes iguais na origem e no checkpoint inicial da nova etapa. Probabilidades, logits, valor do crítico, entropia e argmax permaneceram iguais bit a bit em **4.733 observações**. O total inclui 4.096 estados e 557 variantes com a geometria arquivada, mais 80 observações geradas no encoder v3. Os painéis arquivados conservam seus rótulos e servem para medir deriva, com semântica geométrica da coleta original.

| Checkpoint do smoke | Novas transições | Passo do Adam | Cursor total de seeds |
| --- | ---: | ---: | ---: |
| `step-05788160` | 0 | 134.032 | 2.719 |
| `step-05790208` | 2.048 | 134.064 | 2.727 |
| `step-05792256` após retomada | 4.096 | 134.096 | 2.735 |

O primeiro smoke identificou incompatibilidade do carregador do painel congelado com uma origem v3. O leitor passou a reconstruir os vetores no layout v2 arquivado, de mesmo tamanho. A recuperação validou o plano salvo e abriu a mesma pasta descartável, de onde os dois rollouts foram publicados. A retomada carregou a política atualizada, avançou os oito cursores e executou mais 32 passos de Adam. Modelo e buffer confirmaram 0,9998 nas três publicações. O pico térmico nos dois rollouts e suas avaliações foi 74,6 °C. [Pesos, hashes e métricas PPO de cada sessão](../../../reports/g5-long-horizon-v1/transfer-validation.json)

Os testes cobrem o prefixo de 315 s, morte na fronteira, HP máximo variável, telescopagem, truncamento e o bootstrap do SB3 com uma observação terminal de 40% de HP seguida de reset com 100%. O perfil nominal e um extremo de DR atingiram 487 s com **29.220 ticks**, observações finitas e sem encerramento natural concorrente em cargas isoladas de HP controlado. [Medições headless](../../../reports/g5-long-horizon-v1/physics-validation.json) · [Testes específicos](../../../tests/test_g5_long_horizon.py)

A suíte integral passou de **708 para 717 testes aprovados** em Python 3.12.6 e SB3 2.7.1. A execução final levou 167,16 s e preservou os seis hashes de regressão de física, RNG, recompensa e encoder. Dois casos foram pulados pela ausência dos MLPs históricos no caminho relativo do worktree. Os checkpoints `step-06085120` e `step-06999040` carregaram e produziram a ação 6 ao serem executados separadamente a partir de seus caminhos originais, ambos na seed 2001. A reprodução do novo checkpoint foi exercitada headless, incluindo horizonte, ação e potencial de HP no HUD.

## Desempenho e operação

G5 histórico sustentou **278,9 transições/s ativas e 256,0/s de parede**, incluindo avaliações. Os dois rollouts do smoke mediram 574,9 e 606,8/s ativos em inícios curtos de episódio. A carga de física com ações fixas até 487 s mediu 644 e 608 decisões/s em processo único, com picos de 185 e 187 inimigos. O custo de PPO e a exposição às ondas tardias tornam essas taxas de validação inadequadas como projeção direta. Para planejar a etapa, use **180–250 transições/s de parede** como faixa provisória. A 2.998.272 transições, isso corresponde a cerca de **3h20–4h38**. A taxa histórica de G5 corresponderia a 3h15. A cadência de avaliações e o aumento da proporção de episódios densos podem alterar a previsão.

O novo treino e sua extensão usam o mesmo protocolo de avaliação. Compare sobrevivência, HP e XP em recortes de 315 s e 487 s. Retornos brutos de recompensas diferentes têm escalas distintas. [Comandos de operação](OPERACAO.md)
