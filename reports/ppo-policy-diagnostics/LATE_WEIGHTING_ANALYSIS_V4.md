# PPO V4 — conclusão da ponderação tardia e viabilidade do currículo

**Decisão.** Encerrar a ponderação 2× como intervenção de refinamento e usar os estados arquivados para preparar um piloto de currículo. Com ponderação, a exposição a partir de 300 s aumentou no stream 7123 e caiu no 7124. Os dois streams juntos passaram de 4,92% para 5,72% de decisões tardias, que receberam 9,96% da soma dos pesos. Houve ganhos de sobrevivência em avaliações pareadas, com perda média de XP/min e ausência de refinamento progressivo pelos critérios prévios. O banco tem diversidade suficiente para um piloto modesto. O suporte acima de 360 s é de 23 seeds, oito nominais. [JSON consolidado](late-weighting-analysis-v4/results.json) · [Critérios prévios](LATE_EXPERIENCE_WEIGHTING_V4.md#avaliações-e-critérios-prévios)

## Treinamento arquivado

Foram conferidos **512 rollouts ponderados e 512 de controle**, com 2.048 decisões por rollout, e 480 partidas já publicadas de A1, A2, C1 e C2 nos marcos 128 e 256. Os marcos de origem e critérios de refinamento vêm da consolidação anterior. O inventário também usa as fronteiras publicadas de B1 e B2. Os dois prefixos de oito rollouts foram verificados contra os controles. A primeira divergência no conteúdo comparável dos logs de atualização coincide com a primeira elegibilidade, no rollout 18 em C1 e no 25 em C2. [Avaliação arquivada](../../runs/ppo-experiments/v4-late-experience-weighting-256/evaluation/REPORT.md)

### Exposição natural

As porcentagens usam a onda inicial da decisão com a tolerância histórica de 10⁻⁸ s. A contagem de 300 s coincide em todos os 512 rollouts de C com o relógio pré-ação exato. Nos controles, a classificação por onda é o registro disponível. As quatro épocas conferem a cobertura do buffer e cada decisão é contada uma vez.

| Braço | 1–41 ≥300 / ≥315 / ≥360 | 42–128 | 129–256 | Total | Rollouts ≥300 / ≥315 / ≥360 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 4,43 / 3,15 / 2,27% | 4,09 / 2,52 / 0,90% | 5,22 / 3,36 / 1,41% | 4,71 / 3,04 / 1,38% | 115 / 78 / 38 |
| C1 | 5,09 / 3,75 / 1,88% | 9,17 / 6,89 / 3,27% | 7,92 / 5,49 / 2,76% | 7,89 / 5,69 / 2,79% | 155 / 123 / 68 |
| A2 | 2,26 / 1,76 / 0,96% | 4,73 / 2,79 / 1,10% | 6,31 / 4,11 / 2,10% | 5,13 / 3,29 / 1,58% | 121 / 80 / 40 |
| C2 | 1,26 / 0,81 / 0,00% | 2,62 / 0,64 / 0,11% | 4,93 / 2,77 / 1,12% | 3,56 / 1,73 / 0,60% | 103 / 55 / 18 |

**Confirmado.** C1 acumulou 41.370 decisões a partir de 300 s e C2, 18.645. A diferença frente ao controle foi de +3,18 pp e −1,57 pp, respectivamente. A partir de 315 s, o agregado subiu de 3,16% para 3,71%. A partir de 360 s, de 1,48% para 1,70%. Entre 0 e 120 s, os braços dedicaram de 44,62% a 46,87% das decisões. A maior redistribuição ocorreu em C1, com 2,89% em 315–360 s e 2,02% em 360–420 s, ante 1,66% e 1,04% em A1. C2 teve 1,13% e 0,48% nessas mesmas ondas. Os totais por onda e por intervalo, inclusive 420–480 e 480–487 s, estão no JSON.

| Braço | Decisões randomizadas | ≥300 dentro do domínio nominal | ≥300 dentro do domínio randomizado |
| --- | ---: | ---: | ---: |
| A1 | 48,71% | 4,61% | 4,81% |
| C1 | 50,14% | 7,72% | 8,06% |
| A2 | 49,78% | 3,58% | 6,68% |
| C2 | 50,18% | 2,56% | 4,55% |

As duas direções de exposição aparecem em ambos os domínios. A parcela do peso em decisões randomizadas ficou em 50,21% em C1 e 50,67% em C2. A ponderação ampliou a influência escalar das experiências disponíveis nos dois streams. O aumento de exposição natural ficou restrito a C1 no contraste pareado.

### Peso, vantagens e aprendizado

| Braço e rollouts | Rollouts elegíveis / total | Episódios tardios distintos | Peso tardio | Parcela absoluta dos termos da loss | Vantagem bruta positiva antes / a partir de 300 s | Média da vantagem normalizada tardia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 1–41 | 16 / 41 | 5 | 8,88% | 12,57% | 56,3 / 68,5% | +0,335 |
| C1 42–128 | 58 / 87 | 20 | 15,59% | 25,45% | 60,1 / 60,6% | +0,124 |
| C1 129–256 | 81 / 128 | 32 | 13,64% | 22,08% | 59,6 / 57,9% | +0,032 |
| C2 1–41 | 5 / 41 | 2 | 2,26% | 4,83% | 60,0 / 70,1% | +0,851 |
| C2 42–128 | 32 / 87 | 20 | 4,76% | 7,63% | 60,7 / 49,0% | −0,115 |
| C2 129–256 | 66 / 128 | 30 | 8,81% | 14,45% | 59,7 / 53,4% | −0,021 |

C1 teve 101 rollouts vazios de decisões tardias, 57 episódios tardios e 13,54% de peso tardio, com 21,69% da soma absoluta dos termos da loss. C2 teve 153 vazios, 52 episódios e 6,39% de peso tardio, com 10,57% dessa soma. Os cinco episódios mais frequentes concentraram 30,85% das decisões tardias em C1 e 41,06% em C2. O maior worker concentrou 21,84% e 30,02%. Nos primeiros 41 rollouts de C2, um episódio sozinho respondeu por 85% dessas decisões. Episódios podem atravessar os intervalos.

O termo tardio assinado médio foi de −0,00864 com peso unitário para −0,01415 com peso aplicado em C1. Em C2, os valores foram −0,00059 e −0,00048. No trecho 42–128 de C2, o termo foi positivo e passou de +0,00273 para +0,00538. O cálculo unitário usa as mesmas razões e vantagens observadas durante as atualizações ponderadas. As somas absolutas evitam cancelamento de sinais. Normas por estrato exigiriam gradientes separados, ausentes dos logs. A distinção estrita entre vantagens negativas e iguais a zero está indisponível. O JSON traz as contagens positivas e não positivas e os momentos por onda, domínio e elegibilidade. Os controles têm métricas de minibatch e censo da coleta, com granularidade insuficiente para recuperar os sinais das vantagens por onda.

| Braço | Norma do ator pré 1–41 / 42–128 / 129–256 | Norma do crítico pré | Fator de clipping | KL aproximada × 10³ |
| --- | ---: | ---: | ---: | ---: |
| A1 | 0,726 / 0,704 / 0,727 | 8,87 / 7,90 / 10,16 | 0,056 / 0,063 / 0,049 | 1,76 / 2,06 / 1,61 |
| C1 | 0,745 / 0,795 / 0,776 | 9,49 / 9,02 / 9,59 | 0,052 / 0,055 / 0,052 | 1,21 / 1,91 / 1,65 |
| A2 | 0,690 / 0,730 / 0,739 | 7,87 / 8,82 / 7,93 | 0,063 / 0,056 / 0,063 | 1,38 / 1,74 / 1,75 |
| C2 | 0,725 / 0,730 / 0,770 | 6,83 / 8,75 / 8,48 | 0,073 / 0,057 / 0,059 | 1,41 / 1,54 / 2,02 |

As células são medianas. Houve clipping global em todos os 32.768 minibatches. A norma conjunta pós-clipping ficou próxima de 0,5. As medianas pós-clipping do ator foram 0,0398 em A1, 0,0427 em C1, 0,0449 em A2 e 0,0460 em C2. A contribuição mediana do ator à norma quadrática global antes do clipping foi de 0,73% em C1 e 0,85% em C2. A KL variou com a etapa, com direção oposta entre streams na última janela. Esses registros descrevem gradientes globais e mudanças de política. A contribuição das decisões tardias ao gradiente ou ao Adam permanece indeterminada.

## Comportamento nos painéis

No rollout 256, as médias de sobrevivência de C excederam as de A nas quatro combinações de painel e modo. No painel principal, o contraste foi de **+21,30 s** no determinístico (IC95% −11,29 a +56,38) e **+9,93 s** no estocástico (−13,28 a +33,29). Neste último, o alcance de 315 s subiu 25 pp (+12,5 a +37,5) e o de 360 s, 10 pp (+2,5 a +20). XP/min caiu 3,03 (−6,29 a −0,09). Em determinístico, o alcance de 315 s caiu 2,5 pp em média. A origem ainda supera C2 nos retornos médios do painel principal. A comparação de refinamento considera 0, 128 e 256 e falhou para C1 e C2. As duas repetições são os streams. Os intervalos são pareados por seed dentro de cada painel e modo.

| Painel e modo no rollout 256 | Sobrev. C1 / C2 | P10 C1 / C2 | XP/min C1 / C2 | Abates/min C1 / C2 | Alcance C1 / C2 em 300, 315 e 360 s, n/20 |
| --- | ---: | ---: | ---: | ---: | --- |
| Principal determinístico | 263,98 / 238,43 s | 115,36 / 162,45 s | 62,05 / 44,25 | 68,31 / 62,04 | 9/5, 4/1, 3/1 |
| Principal estocástico | 253,30 / 286,40 s | 136,89 / 169,01 s | 57,15 / 48,71 | 69,79 / 65,03 | 8/14, 5/11, 2/2 |
| Complementar determinístico | 226,95 / 273,95 s | 109,10 / 169,10 s | 57,84 / 47,90 | 66,91 / 61,81 | 7/11, 3/8, 2/1 |
| Complementar estocástico | 256,04 / 273,06 s | 161,39 / 172,13 s | 54,62 / 43,14 | 68,46 / 61,78 | 6/9, 2/4, 2/2 |

C2 teve P10 mais alto nas quatro células e sobrevivência média maior em três. Todos os IC95% de C2 − C1 para a média de sobrevivência no rollout 256 incluem zero. A diferença de XP/min é negativa nas quatro células, com IC95% abaixo de zero em todas. No marco 128 estocástico principal, C2 chegou a 298,43 s e 57,54 XP/min, acima de C1 em sobrevivência e na média de XP/min. No mesmo painel, o C2 final recuou para 286,40 s e 48,71 XP/min.

No painel principal estocástico final, C2 teve 91,5 HP incondicionais a 120 s (96,4 entre 19 sobreviventes), contra 77,5 em C1 (86,1 entre 18). A 300 s, foram 43,4 HP (61,9 entre 14) e 15,6 (39,0 entre oito). A 360 s, restaram duas partidas de cada política. O dano de C2 por minuto exposto foi menor nas primeiras cinco ondas. Em 300–315 s, subiu de 124,8 HP/min em C1 para 151,6 em C2. Em 315–360 s, de 49,7 para 94,2. A persistência da vantagem de HP nessa faixa tem suporte limitado. Em determinístico principal, C2 chegou a 300 s com menos HP incondicional, 9,1 contra 20,3. O JSON conserva cobertura, HP condicionado e incondicional e dano por exposição em cada onda e painel.

| Painel principal estocástico final | 0–120 s | 120–300 s | 300–487 s |
| --- | ---: | ---: | ---: |
| C1, XP / abates por min exposto | 43,8 / 54,8 | 69,2 / 84,5 | 122,7 / 99,4 |
| C2, XP / abates por min exposto | 35,7 / 46,0 | 56,8 / 76,6 | 80,8 / 94,8 |
| Episódios expostos C1 / C2 | 20 / 20 | 18 / 19 | 8 / 14 |

**Indicativo.** O perfil final de C2 combina melhor proteção inicial no painel estocástico principal, maior deslocamento líquido médio (84,0 u contra 58,5 u) e eficiência ofensiva menor inclusive nas fases iniciais. Os bloqueios por 100 comandos, agrupando a exposição dos episódios, foram de 2,38 em C2 e 1,75 em C1 nessa célula. No determinístico principal foram 4,76 e 2,95. O efeito de C2 sobre XP/min tardio também aparece entre os sobreviventes expostos. As taxas tardias agregam ondas diferentes e refletem oportunidades condicionadas à sobrevivência. Atribuir o resultado a evasão excessiva requer medir posição do jogador, inimigos e gemas no instante das decisões, além da disponibilidade de golpes e oportunidades de coleta. Os agregados sustentam uma troca ofensiva e defensiva em parte dos painéis. A causa comportamental permanece inconclusiva. As avaliações arquivadas de A têm XP e abates totais, com decomposição por etapa indisponível.

## Inventário de estados autênticos

Foram validados **204 checkpoints**, 34 por braço, cada um com oito estados pré-ação. O horizonte é de 487 s. As faixas são semiabertas. Cada episódio local é identificado por braço, worker, origem e cursor, e cada grupo relacionado entre braços compartilha seed e identificação de episódio. Há 885 estados a partir de 120 s, de 640 episódios locais e 146 seeds. São 859 assinaturas distintas de tempo, episódio, observação e RNG físico e de upgrades nessa faixa. A assinatura sinaliza duplicações para a seleção, com validação da restauração em cada fonte pelo manifesto.

| Tempo | Estados | Episódios locais | Seeds distintas (nominais / variados) | Estados nominal / DR | HP mín. / med. / máx. | XP bruto mín. / med. / máx. | Whip | Inimigos totais mín. / med. / máx. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 120–180 s | 345 | 341 | 135 (70 / 65) | 180 / 165 | 2 / 70 / 120 | 37 / 112 / 192 | Nv. 3–7 | 40 / 135 / 241 |
| 180–240 s | 251 | 243 | 118 (62 / 56) | 124 / 127 | 2 / 57 / 112 | 85 / 164 / 273 | Nv. 5–8 | 45 / 102 / 250 |
| 240–300 s | 220 | 213 | 116 (63 / 53) | 114 / 106 | 2 / 41,5 / 107 | 158 / 251 / 359 | Nv. 6–8 | 48 / 102,5 / 231 |
| 300–360 s | 43 | 43 | 36 (15 / 21) | 18 / 25 | 2 / 26 / 80 | 156 / 327 / 535 | 42 no Nv. 8, um no Nv. 6 | 15 / 140 / 223 |
| 360–487 s | 26 | 25 | 23 (8 / 15) | 9 / 17 | 5 / 20,5 / 52 | 261 / 446,5 / 757 | 26 no Nv. 8 | 29 / 71,5 / 194 |

Na ordem A1, A2, B1, B2, C1 e C2, as contagens em 300–360 s são **8, 8, 9, 7, 6 e 5**. A partir de 360 s, são **6, 3, 4, 4, 7 e 2**. Somente quatro estados chegam a 420 s e o último está em 479,15 s. Entre estados de um mesmo episódio, o intervalo mediano de captura foi de 136,45 s e o mínimo de 16,98 s. Agrupar pelo episódio e pela seed evita dividir snapshots vizinhos ou ramos pareados entre partições. Nos 885 candidatos, 245 são capturas adicionais de episódios já observados em outra fronteira. A faixa avançada concentra estados de HP baixo e Whip completo. Fase, progressão e sobrevivência estão correlacionadas. A diversidade de geometria local também foi medida contando inimigos no raio de 1 u.

**Integridade confirmada.** O leitor oficial conferiu a configuração e os hashes do cenário, modelo e continuidade descritos em cada manifesto. Foi conferida a correspondência dos **1.632 vetores V4** recodificados com a fronteira do modelo, os indicadores de início de episódio, as partições, os cursores e o sorteio de domínio. Os RNGs do pai, dos workers, da física e dos upgrades foram decodificados em cópias locais. Em 36 casos, um por braço e faixa, a restauração em outro objeto de ambiente com a mesma identidade lógica reproduziu observação, estado e RNG. A conferência foi estática, com zero passos de simulação. A equivalência de continuidade sob ações futuras já tem evidência no diagnóstico limitado e nas retomadas publicadas. [Implementação da continuidade](../../scripts/ppo_progressive_training.py) · [Validação anterior](LATE_EXPERIENCE_WEIGHTING_V4.md#coleta-congelada-e-verificação-numérica)

## Piloto recomendado

**Mistura inicial de 80% de resets em 0 s e 20% de resets a partir do banco.** Dentro do banco, distribuir 20% em 120–180 s, 20% em 180–240 s, 25% em 240–300 s, 25% em 300–360 s e 10% em 360–487 s. Essa alocação dá 7% de todos os resets diretamente às faixas a partir de 300 s. A cota pequena acima de 360 s limita a repetição num estrato escasso. Equilibrar nominal e DR dentro de cada faixa, aproximando a proporção de episódios do controle. Manter cada multiplicador registrado durante o sufixo. Fixar uma amostra estratificada por seed, HP e densidade antes do treino, com um snapshot por trajetória na primeira passagem, alternância de braços de origem e limite de repetições por seed. Reservar seeds inteiras para validar a generalização dos sufixos e manter a avaliação principal sempre em partidas naturais. Os painéis independentes e as seeds finais 3001–3010 ficam fora do banco.

A infraestrutura oferece restauração por worker para retomar o mesmo experimento. O método existente restaura o `Monitor` e o `TrainingSeeds` completos e exige o mesmo rank e partição. Para o piloto, o ponto de extensão é `ResearchEnv.reset`. Em um reset, um novo worker pode carregar uma cópia independente do `Episode` autêntico com relógio, cenário, progressão, entidades, RNG da física e dos upgrades. Manter os cursores, os contadores do monitor, o RNG de ações e o RNG de seleção do destino independentes do episódio arquivado. Registrar origem e faixa no diagnóstico. Conferir o tensor recém-codificado com o da fronteira antes da primeira ação. [Restauração corrente](../../scripts/ppo_progressive_training.py) · [Reset dos ambientes](../../src/vs_sim/research/env.py) · [Partições e cursores](../../src/vs_sim/research/training_env.py)

O retorno monitorado deve começar no reset do sufixo. Usar diferenças dos contadores de XP, abates e HP a partir dos valores restaurados e distinguir tempo absoluto da fase de tempo vivenciado. Métricas relativas a instantes anteriores ao início ficam sem cobertura. O potencial de HP começa com o HP restaurado e cada termo de recompensa vem das ações novas. O primeiro vetor recebe `episode_starts=True`. Em morte, finalizar com valor futuro zero. No limite de 487 s, entregar `terminal_observation` no truncamento com o bootstrap normal do SB3. Na fronteira do rollout, usar o valor do próximo estado segundo a política atual. Um teste de reset misto deverá confirmar que nenhuma GAE atravessa a troca de episódio e que o encoder V4 entrega o mesmo vetor na restauração. [Terminais e recompensa](../../src/vs_sim/research/episode.py) · [Teste offline de bootstrap](../../tests/test_ppo_learning_dynamics.py)

O PPO continua on-policy sob a distribuição de resets definida para o piloto. Cada ação, log-probabilidade, recompensa e transição posterior será coletada pela política atual. A escolha de estados condicionados a uma faixa altera a ocupação e o objetivo de treino sob essa mistura. Por isso, medir competência principalmente com resets naturais nas seeds 2101–2120 e confirmar nas 42001–42020, com os dois modos e pareamento. A métrica do piloto é ganho consistente de alcance de 315 e 360 s, sobrevivência e XP/min, com guardas de morte precoce, HP a 60 e 120 s, dano inicial e desempenho ofensivo. Reaplicar o critério histórico de refinamento em 0/128/256. XP/min por etapa requer a mesma cobertura de eventos nas duas políticas.

Partir de `15368704` com o mesmo Adam, V4, clipping global 0,5, PPO e DR do controle. Usar a recompensa original de treino (+0,10/s, +0,20 por XP bruto, morte com coeficiente zero e potencial de HP) e a recompensa histórica do painel para avaliação. A loss usa pesos unitários. Testar um braço misto por stream, 7123 e 7124, com **256 rollouts e 524.288 decisões por braço**. Reusar A1 e A2 se uma execução de teste com a mistura desativada conferir a primeira coleta, atualização, hashes e cursores dos controles. Verificar ainda resets independentes, compatibilidade do cenário, isolamento do banco e retomada exata do sorteio de resets antes de expor a mistura ao experimento. Esses são critérios do piloto futuro. O trabalho atual produz o inventário e as verificações estáticas.

### Custo estimado

A proporção de transições é ponderada pela duração dos episódios. Para 20% de resets autênticos, duração natural de cerca de 260 s e dois cenários de planejamento de sufixos de 75–100 s (30–65 s deles a partir de 300), o banco corresponderia a **6,7–8,8% das transições**. Com o controle observado em 4,92%, a exposição tardia total ficaria entre **7,3% e 10,2%**, com cerca de 31 resets autênticos por braço. São projeções para dimensionar o teste. A duração real dos sufixos, especialmente os de HP baixo, será medida no piloto.

A1/A2 e C1/C2 registraram de 313 a 339 decisões/s. Dois braços de 524.288 decisões custariam 52–56 min nessa faixa. Reservar **55–70 min** de treino para maior densidade e resets restaurados. A bateria anterior de 240 partidas levou 19,7 min com quatro processos. O mesmo orçamento de avaliação permite prever 20–25 min. Os 204 arquivos de continuidade já ocupam 77,3 MiB. Um banco por referências usa esses mesmos arquivos. Uma seleção exportada e os novos checkpoints podem usar até cerca de 0,6 GiB no total, conforme a cadência dos experimentos anteriores. O custo de restauração em produção e de exposição às ondas densas segue por medir.

## Reprodução e visualização manual

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'

& $Py -B -X utf8 -m scripts.diagnose_ppo_late_analysis --hwinfo-csv $Sensor --output 'reports/ppo-policy-diagnostics/late-weighting-analysis-v4/repro.json'
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_late_analysis.py tests/test_ppo_learning_dynamics.py
```

Os quatro comandos abaixo usam a seed **2101**, política determinística do visualizador, velocidade 1×, física nominal e o mesmo cenário Fidelity V2 embutido nos manifestos. O digest do cenário comum é `8f95d4cb345709bf614e2889d6022fa7e79f6ca54eecf63413ddd2147ee4cab1`. Abra um agente por vez. O visualizador mostra a recompensa de treino publicada. Os retornos da análise vêm da recompensa de avaliação. [CLI do visualizador](../../src/vs_sim/viewer.py) · [Reprodução PPO](../../src/vs_sim/research/playback.py)

```powershell
& $Py -B -X utf8 -m vs_sim.viewer --checkpoint 'runs/ppo-experiments/g5-obstacles-v4-7m/checkpoints/step-15368704' --seed 2101 --enemy-physics 1 1 --playback-speed 1
& $Py -B -X utf8 -m vs_sim.viewer --checkpoint 'runs/ppo-experiments/v4-progressive-clipping-256/B2/checkpoints/step-15892992' --seed 2101 --enemy-physics 1 1 --playback-speed 1
& $Py -B -X utf8 -m vs_sim.viewer --checkpoint 'runs/ppo-experiments/v4-late-experience-weighting-256/C1/checkpoints/step-15892992' --seed 2101 --enemy-physics 1 1 --playback-speed 1
& $Py -B -X utf8 -m vs_sim.viewer --checkpoint 'runs/ppo-experiments/v4-late-experience-weighting-256/C2/checkpoints/step-15892992' --seed 2101 --enemy-physics 1 1 --playback-speed 1
```

A execução offline levou **22,3 s**, com pico de **61,9 °C**, HWiNFO estrito e os locks compartilhados. Conferiu **1.114 hashes de fontes** antes e depois, com zero partidas, rollouts ou atualizações novas. Os **16 testes offline** passaram em 2,80 s. Os quatro checkpoints de visualização também passaram pelo carregador do visualizador e produziram ações válidas sobre observações arquivadas, com zero passos de simulação. [Resultado e hashes](late-weighting-analysis-v4/results.json) · [Análise](../../scripts/diagnose_ppo_late_analysis.py) · [Inventário](../../scripts/ppo_continuation_inventory.py) · [Testes](../../tests/test_ppo_late_analysis.py)
