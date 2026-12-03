# PPO V4 com clipping separado para ator e crítico

Separar o clipping aumentou as atualizações do ator e a KL nos dois pares. O efeito sobre a sobrevivência mudou de sinal entre os streams determinísticos. XP/min subiu nos dois pares e modos. Os intervalos agregados de sobrevivência, P10 e retorno cruzaram zero.

## Protocolo

Cada braço parte do checkpoint `15368704` de `g5-obstacles-v4-7m` e mantém todos os parâmetros treináveis. O controle limita a L2 global do gradiente a **0,5**. A intervenção aplica o mesmo clipping nativo do PyTorch uma vez ao ator completo e uma vez ao crítico completo, incluindo os extratores em seus respectivos ramos. Os dois conjuntos são disjuntos e cobrem todos os parâmetros do Adam. A norma conjunta pode chegar a **0,7071**. A comparação mede o efeito conjunto da separação dos ramos e do novo limite combinado.

Cada execução tem **41 rollouts, 83.968 transições novas, 164 épocas e 1.312 passos do Adam**. O passo final acumulado é `15452672`. Os pesos e o Adam partem da origem aprovada. O contador do Adam começa em 283.728 para todos os parâmetros. Mantivemos oito ambientes, rollout de 2.048 transições, batch de 256, quatro épocas por rollout, LR constante de 0,000025, gamma 0,9998, GAE 0,95, entropia de 0,01, clip do PPO de 0,2 e coeficiente de valor de 0,5. O cenário Fidelity V2 de 487 s, encoder V4, recompensa e Domain Randomization são os da origem. Os cursores iniciais por worker são `[624, 632, 639, 644, 646, 655, 638, 655]`. [Plano e hashes](clipping-by-branch-20261203/plan.json)

| Repetição | Stream de ações na coleta | Controle | Intervenção |
| --- | --- | --- | --- |
| 1 | Stream nativo do checkpoint, seed PPO 7123 | Braço A arquivado | `s1-independent` |
| 2 | Gerador Torch dedicado à coleta, seed 7124 | `s2-global` | `s2-independent` |

A seed 7124 foi definida antes do piloto e altera somente os sorteios da política na coleta. O stream é mantido entre rollouts e o RNG Torch da sessão é restaurado ao fim de cada coleta. As seeds de cenário, os cursores, a regra de Domain Randomization e o RNG NumPy dos minibatches são comuns aos braços de cada par. As duas repetições começam nos mesmos estados físicos e diferem na amostragem de ações. Depois da primeira atualização, as trajetórias podem divergir entre os braços.

O reaproveitamento do braço A exige a coincidência do plano, configuração efetiva, pesos, Adam, seeds, cenário, publicação final e contadores de treino com o protocolo. O primeiro rollout arquivado também coincide com a coleta do piloto de equivalência. As normas e o fator do primeiro minibatch coincidem com os registros daquele piloto à precisão do somatório. O valor em float64 da norma pós-clipping do ator difere em uma ULP pela ordem das somas. Os novos braços de intervenção verificam, antes do primeiro passo do Adam, hashes idênticos para o rollout, os índices e demais tensores do minibatch e todos os gradientes pré-clipping do respectivo controle. [Controle original](SELECTIVE_LEARNING.md) · [Equivalência com SB3](UPDATE_EQUIVALENCE.md)

O piloto usa coleta, buffer, otimização, Adam e publicação do simulador. A instrumentação substitui a chamada de clipping somente durante a otimização dos braços diagnósticos e identifica o modo nos manifestos. A avaliação começa após os treinos. O lock compartilhado e o lock da run de origem ficam ativos até o fim. A proteção exige leitura recente do HWiNFO, interrompe a 90 °C em uma leitura ou com 85 °C sustentados por 30 s, e preserva o último checkpoint completo em caso de interrupção.

Na execução medida, o callback de instrumentação omitiu a chamada que publica checkpoints a cada oito rollouts. Os novos braços mantiveram a publicação inicial e a final, com 41 rollouts e logs completos. Corrigimos a chamada e incluímos uma verificação da cadência. Uma nova execução com o código entregue publica nos rollouts 0, 8, 16, 24, 32, 40 e 41. A execução medida foi preservada dentro do orçamento.

## Métodos de medição

- O primeiro passo registra hashes dos gradientes pós-clipping, pesos e tensores do Adam. A referência float64 calcula a atualização dos dois momentos, a correção de viés e o deslocamento com o LR e epsilon efetivos do Adam. A tolerância de oito epsilons float32 é aplicada à escala local dos operandos, inclusive os termos que podem se cancelar. O deslocamento medido usa os pesos efetivamente gravados pelo Adam em float32.
- Os logs dos novos treinos registram normas antes e depois de cada minibatch, fatores, deltas líquidos por camada ao final de cada rollout, contadores do Adam e métricas do SB3. KL é a estimativa em relação à política da coleta. A entropia reportada é o negativo do `entropy_loss`. A estratificação descreve minibatches inteiros por onda majoritária (>50%) e pela presença de perda de HP, coleta de XP ou abates em suas transições. As normas de um lote misto incluem todos os seus exemplos. Os registros anteriores de A incluem normas e fatores por minibatch e deltas por componente ao longo do treino.
- O painel **42001–42020** usa física nominal, os dois modos de inferência e a mesma seed de amostragem de ações em cada par. O retorno diagnóstico usa 0,1 por segundo, 0,1 por XP, penalidade de 2 na morte e potencial de HP. Reaproveitamos as partidas da origem e do controle arquivado, 80 episódios. O painel completo tem 200 episódios, 120 novos. As seeds 3001–3010 ficaram reservadas. Os bloqueios vêm da instrumentação física e as taxas por comando excluem decisões sem comando de movimento.
- Os IC95% usam 10.000 reamostragens pareadas por seed em cada modo. No agregado, a diferença de cada par tem peso de 1/2. O bootstrap usa o mesmo sorteio de seeds nos dois pares, e as diferenças de P10 são calculadas por par antes da média. Os intervalos descrevem a variação entre episódios para estes checkpoints. A variação entre execuções de treino tem apenas duas observações pareadas.

## Primeiro minibatch pareado

| Repetição | Ramo | L2 pré-clipping comum | L2 pós-clipping global → independente | Δ L2 dos pesos no passo global → independente | Aumento no gradiente / no passo |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Ator | 0,591231 | 0,451305 → 0,499999 | 0,005914 → 0,006304 | +10,8% / +6,6% |
| 1 | Crítico | 0,281960 | 0,215229 → 0,281960 | 0,003680 → 0,003890 | +31,0% / +5,7% |
| 2 | Ator | 0,838169 | 0,481379 → 0,500000 | 0,006082 → 0,006226 | +3,9% / +2,4% |
| 2 | Crítico | 0,235378 | 0,135183 → 0,235378 | 0,003534 → 0,003908 | +74,1% / +10,6% |

No primeiro minibatch, a norma bruta do ator supera a do crítico nos dois streams. O controle reduz o gradiente do crítico mesmo abaixo de 0,5. O clipping por ramo aplica fator 1 ao crítico e eleva a L2 conjunta pós-clipping de cerca de 0,5000 para 0,5740 e 0,5526, respectivamente. Entre os braços de cada par, o primeiro passo produziu diferenças nos 68 tensores de parâmetros e nos 136 tensores de momentos. A referência float64 dos passos instrumentados apresentou erro absoluto máximo de 2,98 × 10⁻⁸ nos pesos. Os fatores de clipping modificam a entrada do Adam, cuja atualização depende também dos momentos herdados. [Primeiros minibatches, fatores, alterações por camada e hashes](clipping-by-branch-20261203/optimization.json)

## Dinâmica ao longo do treino

| Braço | Ator pré → pós | Crítico pré → pós | L2 conjunta pós | Fator ator / crítico | Minibatches cortados ator / crítico |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 global | 0,7259 → 0,0406 | 8,8676 → 0,4983 | 0,5000 | 0,0562 / 0,0562 | 1.312 / 1.312 |
| 1 independente | 0,6940 → 0,5000 | 6,4066 → 0,5000 | 0,7071 | 0,7204 / 0,0780 | 1.217 / 1.303 |
| 2 global | 0,6899 → 0,0454 | 7,8743 → 0,4979 | 0,5000 | 0,0633 / 0,0633 | 1.312 / 1.312 |
| 2 independente | 0,6749 → 0,5000 | 7,7169 → 0,5000 | 0,7071 | 0,7408 / 0,0648 | 1.189 / 1.297 |

As normas e fatores são medianas dos minibatches completos. Em ambos os controles, o crítico dominou a norma antes do clipping nesse recorte. Com clipping por ramo, a mediana pós-clipping do ator aumentou **12,3× e 11,0×**. A mediana pós-clipping do crítico permaneceu próxima de 0,5. Esses números incluem trajetórias diferentes após a primeira atualização.

| Braço | KL aproximado | Entropia, nats | Policy loss | Value loss | Clip fraction do PPO | Δ L2 da `policy_net` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 global | 0,001758 | 1,2811 | −0,002698 | 0,2551 | 0,002686 | 0,4346 |
| 1 independente | 0,003868 | 1,2398 | −0,006353 | 0,2242 | 0,021240 | 0,7901 |
| 2 global | 0,001377 | 1,2379 | −0,002835 | 0,2556 | 0,001587 | 0,4346 |
| 2 independente | 0,004149 | 1,2677 | −0,006132 | 0,2205 | 0,017578 | 0,8079 |

As métricas do SB3 são medianas dos rollouts. A última coluna é a mudança líquida dos pesos desde a origem. A intervenção elevou a KL mediana em **2,20× e 3,01×** e o deslocamento da `policy_net` em **1,82× e 1,86×**. O deslocamento do extrator do ator também aumentou, de 0,200 para 0,324 no primeiro par e de 0,177 para 0,249 no segundo. A `value_loss` foi calculada sobre as amostras de cada braço, com distribuições diferentes de estados, retornos e vantagens. [Deltas por camada, métricas e segmentos](clipping-by-branch-20261203/optimization.json)

No segundo par, a mediana da norma pré-clipping do crítico passou de **2,81 na primeira onda (176 lotes) para 12,80 na terceira (96)** no controle. Na intervenção, passou de **2,90 (192) para 12,67 (96)**. O subconjunto de lotes sem perda de HP apresentou mediana de 6,13 no controle e 5,98 na intervenção. Nos lotes com perda de HP, as medianas foram 8,56 e 8,36. Onda, exposição e progressão variam juntas nesse recorte. O JSON inclui também categorias com poucos casos, como minibatches sem XP ou sem abate. Essas categorias têm precisão limitada.

## Avaliação pareada

| Modo | Braço | Retorno mín / méd / máx | Sobrevivência média / mediana / P10, s | XP | XP/min | Abates | Decisões bloqueadas / 100 movimentos | Mortes antes de 60 / 90 / 120 / 180 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Determinístico | Origem | 6,02 / 39,44 / 70,75 | 211,55 / 213,95 / 75,19 | 210,40 | 55,80 | 261,20 | 6,66 | 2 / 3 / 3 / 9 |
| Determinístico | 1 global | 20,81 / 45,21 / 85,30 | 257,64 / 249,86 / 177,75 | 222,65 | 49,82 | 302,15 | 2,87 | 0 / 0 / 0 / 3 |
| Determinístico | 1 independente | 2,17 / 41,91 / 91,99 | 215,78 / 186,48 / 128,82 | 231,05 | 59,46 | 261,85 | 5,33 | 1 / 1 / 2 / 8 |
| Determinístico | 2 global | −0,33 / 32,49 / 75,50 | 194,57 / 187,11 / 67,35 | 157,80 | 41,06 | 203,25 | 8,79 | 1 / 4 / 6 / 10 |
| Determinístico | 2 independente | 5,19 / 47,25 / 85,55 | 241,98 / 282,97 / 105,99 | 258,45 | 59,22 | 283,35 | 5,61 | 2 / 2 / 4 / 6 |
| Estocástico | Origem | 16,07 / 41,57 / 69,65 | 230,46 / 250,90 / 124,38 | 212,95 | 53,51 | 268,15 | 2,46 | 0 / 0 / 1 / 4 |
| Estocástico | 1 global | 8,89 / 46,81 / 79,57 | 260,07 / 286,80 / 138,06 | 236,25 | 53,99 | 315,20 | 3,87 | 1 / 1 / 1 / 6 |
| Estocástico | 1 independente | 25,12 / 51,21 / 98,84 | 261,54 / 277,03 / 171,14 | 278,60 | 61,64 | 333,85 | 1,36 | 0 / 0 / 0 / 4 |
| Estocástico | 2 global | 8,60 / 49,80 / 77,50 | 278,74 / 313,01 / 147,45 | 247,75 | 51,02 | 331,35 | 2,91 | 0 / 0 / 1 / 3 |
| Estocástico | 2 independente | 17,25 / 47,53 / 71,95 | 256,25 / 295,26 / 129,60 | 247,25 | 55,42 | 297,15 | 3,00 | 0 / 0 / 1 / 4 |

| Modo | Par | Δ sobrevivência média, s [IC95%] | Δ P10, s [IC95%] | Δ retorno [IC95%] | Δ XP/min [IC95%] |
| --- | --- | ---: | ---: | ---: | ---: |
| Determinístico | 1 | −41,86 [−92,20 a +6,76] | −48,94 [−159,05 a −1,18] | −3,30 [−15,13 a +8,54] | +9,64 [+2,28 a +17,81] |
| Determinístico | 2 | +47,41 [−26,82 a +120,24] | +38,64 [−52,86 a +160,83] | +14,76 [−1,43 a +30,84] | +18,16 [+6,80 a +30,14] |
| Determinístico | Média dos pares | +2,78 [−39,44 a +44,12] | −5,15 [−76,92 a +45,94] | +5,73 [−4,06 a +15,71] | +13,90 [+6,91 a +21,37] |
| Estocástico | 1 | +1,46 [−40,54 a +45,07] | +33,07 [−63,21 a +120,82] | +4,40 [−5,42 a +13,84] | +7,65 [−0,03 a +15,96] |
| Estocástico | 2 | −22,49 [−66,77 a +24,10] | −17,85 [−118,45 a +87,10] | −2,26 [−12,42 a +8,23] | +4,40 [−3,59 a +12,42] |
| Estocástico | Média dos pares | −10,51 [−44,16 a +25,06] | +7,61 [−58,87 a +73,56] | +1,07 [−6,30 a +8,74] | +6,03 [+0,24 a +11,85] |

As diferenças são intervenção menos controle. No determinístico, por 100 comandos de movimento, a intervenção mudou a taxa de decisões bloqueadas em **+2,47 [1,01 a 4,07]** no par 1 e **−3,18 [−8,96 a 2,26]** no par 2. No estocástico, as diferenças foram **−2,51 [−5,01 a −0,78]** e **+0,09 [−1,17 a 1,46]**. Os ICs agregados cruzaram zero para bloqueios, mortes precoces, XP total e abates nos dois modos. O JSON contém as taxas de bloqueios totais e parciais, a exposição por onda e os resultados por seed. [Estatísticas e pares](clipping-by-branch-20261203/evaluation/results.json) · [Episódios](clipping-by-branch-20261203/evaluation/episodes.json)

O conjunto aponta para coleta de XP mais rápida neste painel. No primeiro par determinístico, a taxa maior coincidiu com menor sobrevivência e pior P10. No segundo, veio acompanhada de **+100,65 XP por episódio** no determinístico (IC95% +10,54 a +191,35). A direção do efeito sobre a capacidade defensiva dependeu do stream. Com dois pares, a intervenção de 0,5 por ramo ainda tem evidência insuficiente de melhora de estabilidade ou desempenho geral. Seus efeitos incluem a ampliação da norma conjunta possível.

## Integridade e execução

Os quatro braços terminaram no passo 15.452.672 com todos os contadores do Adam em 285.040. Os **13 checkpoints** do conjunto foram carregados e seus pesos, contadores e metadados conferidos. A origem e os artefatos reaproveitados preservaram seus hashes. [Verificação de integridade e deltas finais por camada](clipping-by-branch-20261203/integrity.json)

Os três treinos novos usaram 262,38 s, 255,13 s e 227,41 s, respectivamente. A avaliação durou 568,05 s e o piloto completo, 1.378,44 s. Todos os episódios terminaram em morte antes do horizonte de 487 s. O HWiNFO registrou **48,5 °C** no início, pico de **65,6 °C** até o fim dos treinos e **72,0 °C** na sessão. [Estado final da execução](clipping-by-branch-20261203/results.json)

## Testes

A suíte passou com **820 aprovados e 3 pulados** em 190,83 s. Os testes novos cobrem o limite por ramo e a norma conjunta, a igualdade do controle com o fluxo anterior, o pareamento do rollout e dos gradientes, a diferença efetiva produzida pelo Adam, a rejeição de um primeiro minibatch divergente, a integridade após carregamento, a referência float64, a cadência de checkpoints e a agregação por pares de treino. O pico térmico da suíte foi 64,4 °C.

## Reprodução

No worktree `ppo-experiments-v1`, use o HWiNFO ativo e um destino novo. O comando reaproveita o controle arquivado e treina os três braços restantes em sequência. Se a execução for interrompida durante a avaliação, acrescente `--evaluate-only` e repita com o mesmo destino para validar os quatro checkpoints finais e coletar apenas os episódios faltantes. Checkpoints intermediários ficam disponíveis para inspeção.

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/clipping-by-branch-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.run_ppo_clipping_experiment `
  --project ../../.. --require-thermal --jobs 6 --output $destino
```

Para rodar os testes específicos a partir do mesmo worktree, use o mesmo interpretador e `PYTHONPATH`.

```powershell
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_clipping_experiment.py
```
