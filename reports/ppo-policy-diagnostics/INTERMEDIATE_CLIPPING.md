# PPO V4 com limite de 0,15 no ator

O limite intermediário elevou a sobrevivência média nas quatro comparações com o clipping independente de 0,5 por ramo. Os ICs ainda incluem zero. O P10 subiu nos dois streams estocásticos. O XP/min permaneceu acima do controle global nos dois streams e modos e ficou abaixo do outro regime independente em três das quatro comparações.

## Protocolo

Os dois treinos partem do checkpoint `15368704` de `g5-obstacles-v4-7m`, com todos os pesos e estados do Adam restaurados. Cada braço tem **41 rollouts e 83.968 transições novas**. Os dois ramos continuam integralmente treináveis. No tratamento novo, o clipping opera separadamente com limite L2 de **0,15 no ator e 0,5 no crítico**. O limite conjunto é `sqrt(0,15² + 0,5²)`, aproximadamente **0,5220**. Os limites dos braços arquivados são **0,5 global** e **0,7071 conjunto** com 0,5 por ramo. O contraste entre os dois tratamentos independentes mede a redução do limite do ator, incluindo sua contribuição para a norma conjunta.

| Stream | Controle global | Independente 0,5 / 0,5 | Independente 0,15 / 0,5 |
| --- | --- | --- | --- |
| 7123, RNG nativo do checkpoint | `s1-global` arquivado | `s1-independent` arquivado | `s1-intermediate` |
| 7124, RNG Torch dedicado à coleta | `s2-global` arquivado | `s2-independent` arquivado | `s2-intermediate` |

A configuração mantém cenário Fidelity V2, horizonte de 487 s, encoder V4, Domain Randomization, partições de seeds e cursores do checkpoint. O PPO usa oito ambientes, rollout de 2.048 transições, batch 256, quatro épocas, LR constante de 0,000025, gamma 0,9998, GAE 0,95, entropia de 0,01, coeficiente de valor de 0,5 e clip do PPO de 0,2. As duas repetições reutilizam os streams de ação do piloto anterior. Os oito tensores do primeiro rollout e os dados e gradientes do primeiro minibatch são conferidos antes da primeira atualização. Os estados visitados podem divergir depois que os pesos começam a mudar. [Plano e hashes](clipping-actor015-20261203/plan.json) · [Protocolo anterior](INDEPENDENT_CLIPPING.md)

O verificador compara a configuração efetiva, o modelo, o Adam, os hashes, as seeds, a proveniência do checkpoint e o contrato de avaliação dos quatro braços de referência. O painel `42001–42020` utiliza física nominal e o mesmo pareamento de seeds nos modos determinístico e estocástico. A comparação inclui a política de origem. Das 280 partidas do painel consolidado, **200 são reaproveitadas e 80 são novas**. As seeds finais 3001–3010 ficam reservadas. O retorno diagnóstico usa 0,1 por segundo, 0,1 por XP, penalidade de 2 na morte e potencial de HP. A medição de bloqueios usa os contatos físicos com obstáculos e separa comandos de movimento de inatividade.

Os IC95% resultam de 10.000 reamostragens pareadas de seeds por modo. O agregado dá peso igual aos dois pares de treinamento e usa o mesmo sorteio de seeds de avaliação nos dois pares. P10 é calculado por braço em cada stream, antes de agregar as diferenças. As duas repetições de treinamento têm a mesma origem e diferem no stream de coleta. Os ICs quantificam a incerteza entre as partidas destes checkpoints.

## Primeiro minibatch

| Stream | Limite | L2 pós-clipping do ator | L2 pós-clipping do crítico | Δ L2 dos pesos do ator | Δ L2 dos pesos do crítico |
| --- | --- | ---: | ---: | ---: | ---: |
| 7123 | Global 0,5 | 0,451305 | 0,215229 | 0,005914 | 0,003680 |
| 7123 | Independente 0,5 / 0,5 | 0,499999 | 0,281960 | 0,006304 | 0,003890 |
| 7123 | Independente 0,15 / 0,5 | 0,150000 | 0,281960 | 0,003315 | 0,003890 |
| 7124 | Global 0,5 | 0,481379 | 0,135183 | 0,006082 | 0,003534 |
| 7124 | Independente 0,5 / 0,5 | 0,500000 | 0,235378 | 0,006226 | 0,003908 |
| 7124 | Independente 0,15 / 0,5 | 0,150000 | 0,235378 | 0,003330 | 0,003908 |

Em cada stream, os três braços receberam os mesmos dados e gradientes pré-clipping no primeiro minibatch. Reduzir o limite independente do ator diminuiu em 70% a norma de seu gradiente pós-clipping. O deslocamento dos pesos do ator diminuiu **47,4% no stream 7123 e 46,5% no 7124**. Os momentos herdados do Adam participam do cálculo desse deslocamento. Entre os dois tratamentos independentes, o gradiente pós-clipping, os pesos resultantes e o estado do Adam do crítico coincidem bit a bit no primeiro passo. [Hashes, fatores e verificação numérica do Adam](clipping-actor015-20261203/optimization.json)

## Dinâmica das atualizações

| Stream | Regime | L2 do ator pré → pós | L2 do crítico pré → pós | L2 conjunta pós | Fator do ator / crítico | KL aproximada | Entropia |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7123 | Global | 0,7259 → 0,0406 | 8,8676 → 0,4983 | 0,5000 | 0,0562 / 0,0562 | 0,001758 | 1,2811 |
| 7123 | Indep. 0,5 / 0,5 | 0,6940 → 0,5000 | 6,4066 → 0,5000 | 0,7071 | 0,7204 / 0,0780 | 0,003868 | 1,2398 |
| 7123 | Indep. 0,15 / 0,5 | 0,6822 → 0,1500 | 8,6205 → 0,5000 | 0,5220 | 0,2199 / 0,0580 | 0,003315 | 1,2420 |
| 7124 | Global | 0,6899 → 0,0454 | 7,8743 → 0,4979 | 0,5000 | 0,0633 / 0,0633 | 0,001377 | 1,2379 |
| 7124 | Indep. 0,5 / 0,5 | 0,6749 → 0,5000 | 7,7169 → 0,5000 | 0,7071 | 0,7408 / 0,0648 | 0,004149 | 1,2677 |
| 7124 | Indep. 0,15 / 0,5 | 0,6897 → 0,1500 | 8,5400 → 0,5000 | 0,5220 | 0,2175 / 0,0585 | 0,003415 | 1,2248 |

As entradas da tabela são medianas. Normas e fatores são medidos por minibatch. KL e entropia são registradas por rollout na otimização do PPO. Nos novos braços, o ator foi cortado nos 1.312 minibatches. O crítico foi cortado em 1.299 e 1.294. A norma conjunta permaneceu dentro de 0,5220 à precisão numérica medida. A KL mediana caiu **14,3% e 17,7%** frente ao regime independente de 0,5 por ramo. A mudança líquida L2 da `policy_net` foi **0,6393 e 0,6238**, entre os valores dos controles globais (0,4346 e 0,4346) e dos outros braços independentes (0,7901 e 0,8079). A mudança líquida da `action_net` foi 0,0709 e 0,0740. No primeiro stream, ela supera a do regime de 0,5 (0,0695), mesmo com a redução da norma do ator. Após o primeiro minibatch, as medidas incluem diferenças de trajetória e de estado do Adam. [Normas por onda e situação, métricas PPO e deltas de pesos](clipping-actor015-20261203/optimization.json)

## Painel de avaliação

| Modo | Stream | Regime | Retorno médio | Sobrevivência média / mediana, s | Mín. / P05 / P10, s | XP | XP/min | Abates | Mortes <120 s | Bloqueios / 100 movimentos |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Determinístico | — | Origem | 39,44 | 211,55 / 213,95 | 49,82 / 58,07 / 75,19 | 210,40 | 55,80 | 261,20 | 3 | 6,66 |
| Determinístico | 7123 | Global | 45,21 | 257,64 / 249,86 | 135,02 / 173,49 / 177,75 | 222,65 | 49,82 | 302,15 | 0 | 2,87 |
| Determinístico | 7123 | 0,5 / 0,5 | 41,91 | 215,78 / 186,48 | 33,20 / 114,90 / 128,82 | 231,05 | 59,46 | 261,85 | 2 | 5,33 |
| Determinístico | 7123 | 0,15 / 0,5 | 48,30 | 256,82 / 278,77 | 26,93 / 86,21 / 122,92 | 254,50 | 55,44 | 303,25 | 2 | 5,62 |
| Determinístico | 7124 | Global | 32,49 | 194,57 / 187,11 | 16,93 / 59,41 / 67,35 | 157,80 | 41,06 | 203,25 | 6 | 8,79 |
| Determinístico | 7124 | 0,5 / 0,5 | 47,25 | 241,98 / 282,97 | 56,47 / 58,65 / 105,99 | 258,45 | 59,22 | 283,35 | 4 | 5,61 |
| Determinístico | 7124 | 0,15 / 0,5 | 47,20 | 252,96 / 289,40 | 51,82 / 64,37 / 129,46 | 247,00 | 55,89 | 313,60 | 2 | 5,27 |
| Estocástico | — | Origem | 41,57 | 230,46 / 250,90 | 111,17 / 119,86 / 124,38 | 212,95 | 53,51 | 268,15 | 1 | 2,46 |
| Estocástico | 7123 | Global | 46,81 | 260,07 / 286,80 | 56,60 / 130,67 / 138,06 | 236,25 | 53,99 | 315,20 | 1 | 3,87 |
| Estocástico | 7123 | 0,5 / 0,5 | 51,21 | 261,54 / 277,03 | 140,13 / 160,78 / 171,14 | 278,60 | 61,64 | 333,85 | 0 | 1,36 |
| Estocástico | 7123 | 0,15 / 0,5 | 53,94 | 287,66 / 300,34 | 40,98 / 162,05 / 234,27 | 280,15 | 56,23 | 351,35 | 1 | 2,51 |
| Estocástico | 7124 | Global | 49,79 | 278,74 / 313,01 | 90,28 / 128,58 / 147,45 | 247,75 | 51,02 | 331,35 | 1 | 2,91 |
| Estocástico | 7124 | 0,5 / 0,5 | 47,53 | 256,25 / 295,26 | 109,02 / 125,82 / 129,60 | 247,25 | 55,42 | 297,15 | 1 | 3,00 |
| Estocástico | 7124 | 0,15 / 0,5 | 54,87 | 286,86 / 313,17 | 139,05 / 180,34 / 185,19 | 289,40 | 58,10 | 361,65 | 0 | 1,98 |

Cada linha representa 20 partidas. A política de origem é comum aos dois streams. XP, XP/min, abates e bloqueios por 100 movimentos são médias por episódio. O braço 7124 intermediário alcançou o horizonte de 487 s na seed estocástica 42013, com 655 XP. As outras 279 partidas terminaram em morte. [Resultados por episódio](clipping-actor015-20261203/evaluation/episodes.json)

### Diferenças pareadas

| Modo | Stream | Δ sobrevivência média, s [IC95%] | Δ P10, s [IC95%] | Δ retorno [IC95%] | Δ XP/min [IC95%] |
| --- | --- | ---: | ---: | ---: | ---: |
| Determinístico | 7123 | +41,04 [−26,62 a +111,10] | −5,90 [−102,95 a +107,91] | +6,39 [−9,39 a +22,57] | −4,02 [−12,13 a +4,19] |
| Determinístico | 7124 | +10,97 [−29,69 a +57,25] | +23,47 [−64,41 a +182,22] | −0,05 [−10,16 a +11,31] | −3,33 [−11,52 a +4,60] |
| Determinístico | Agregado | +26,00 [−19,27 a +71,53] | +8,79 [−54,84 a +109,29] | +3,17 [−7,74 a +13,98] | −3,67 [−10,82 a +3,00] |
| Estocástico | 7123 | +26,12 [−30,36 a +80,25] | +63,13 [−137,02 a +112,96] | +2,73 [−9,82 a +15,01] | −5,41 [−12,61 a +1,92] |
| Estocástico | 7124 | +30,61 [−9,30 a +72,40] | +55,59 [−26,16 a +136,03] | +7,34 [−2,82 a +17,80] | +2,68 [−4,06 a +9,17] |
| Estocástico | Agregado | +28,36 [−9,02 a +61,75] | +59,36 [−63,57 a +104,86] | +5,04 [−3,50 a +13,23] | −1,37 [−6,46 a +3,89] |

A tabela mede 0,15 / 0,5 menos 0,5 / 0,5. No stream 7123 estocástico, o P10 subiu. O mínimo caiu de 140,13 para 40,98 s e houve uma morte antes de 120 s. No 7124 estocástico, P05, P10 e mínimo subiram juntos e nenhuma partida terminou antes de 120 s. As duas repetições dão sinais diferentes sobre o pior caso. [Contrastes individuais, caudas e ICs completos](clipping-actor015-20261203/evaluation/results.json)

| Modo | Referência | Δ sobrevivência média, s [IC95%] | Δ P10, s [IC95%] | Δ retorno [IC95%] | Δ XP/min [IC95%] |
| --- | --- | ---: | ---: | ---: | ---: |
| Determinístico | Global | +28,78 [−8,57 a +64,62] | +3,64 [−56,59 a +68,94] | +8,90 [+0,76 a +16,68] | +10,23 [+5,71 a +14,75] |
| Determinístico | Origem | +43,34 [−12,72 a +99,07] | +50,99 [−64,29 a +136,45] | +8,31 [−3,99 a +20,61] | −0,13 [−5,39 a +5,39] |
| Estocástico | Global | +17,85 [−23,50 a +54,51] | +66,97 [−59,22 a +126,86] | +6,10 [−2,37 a +13,57] | +4,66 [+0,02 a +9,62] |
| Estocástico | Origem | +56,80 [+26,57 a +88,01] | +85,35 [−9,51 a +123,77] | +12,84 [+5,49 a +20,45] | +3,65 [−1,64 a +9,56] |

O ganho de XP/min sobre o global apareceu nos dois modos. A diferença estocástica ficou perto de zero no limite inferior do IC. Preservar integralmente o ganho do limite de 0,5 por ramo segue inconclusivo. Frente à origem, o intermediário elevou a sobrevivência e o retorno estocásticos nos dois streams individualmente. Os ICs para sobrevivência e retorno em comparação com o outro limite independente incluem zero. No agregado, os ICs de bloqueios contra ambos os regimes arquivados também incluem zero. O painel oferece evidência de melhora estocástica desde a origem e uma estimativa ainda imprecisa do ganho de sobrevivência devido à redução do limite do ator.

## Integridade e duração

Cada braço publicou sete checkpoints nos rollouts **0, 8, 16, 24, 32, 40 e 41**. Os 14 foram carregados e os contadores do Adam conferidos. Todos os parâmetros chegaram a 285.040 passos do Adam no checkpoint acumulado `15452672`. Os hashes dos arquivos de origem e referência conferiram, assim como as 200 partidas reaproveitadas. [Verificação independente dos artefatos](clipping-actor015-20261203/integrity.json)

Os treinos duraram 259,29 e 273,65 s. A avaliação durou 500,26 s e a sessão, 1.077,57 s. A proteção térmica estrita e os locks foram mantidos durante a execução. O HWiNFO registrou pico de **66,1 °C durante os treinos e 71,9 °C na sessão**. [Estado final e publicação](clipping-actor015-20261203/results.json)

## Testes

A suíte completa passou com **822 aprovados e 3 pulados** em 192,98 s. Os testes cobrem os limites separados e conjunto, o primeiro passo pareado, a identidade do crítico entre os dois tratamentos independentes, a carga dos checkpoints e a cadência de publicação. A fixture verifica também que salvar os checkpoints preserva os RNGs de Python, NumPy e Torch. A agregação dos três regimes foi testada com diferenças conhecidas por par.

## Reprodução

No worktree `ppo-experiments-v1`, use o HWiNFO ativo e um diretório de saída novo. O comando executa os dois braços em sequência e avalia os dois checkpoints finais. Para retomar somente uma avaliação interrompida, repita com o mesmo destino e acrescente `--evaluate-only`.

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/clipping-actor015-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.run_ppo_clipping_experiment `
  --project ../../.. --require-thermal --jobs 6 `
  --intermediate-from 'reports/ppo-policy-diagnostics/clipping-by-branch-20261203' --output $destino
```

No mesmo worktree e ambiente Python, os testes do clipping podem ser executados com o comando abaixo.

```powershell
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_clipping_experiment.py
```
