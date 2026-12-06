# Parte 3.5 — Retenção seletiva de competências por KL na V4

E1 e E2 partem, respectivamente, de D1 e D2 no rollout 128, em `step-15630848`. D2 apresenta a evidência mais direta de perda defensiva inicial. D1 permite medir se a intervenção restringe os ganhos da continuação natural. Cada braço acrescentará 128 rollouts e 262.144 decisões até o rollout absoluto 256, em `step-15892992`. [Análise da Parte 3.4](CURRICULUM_ANALYSIS_V4.md)

| Braço | Stream | Ator de referência | Controle arquivado |
| --- | ---: | --- | --- |
| E1 | 7123 | D1 no rollout 128 | D1 no rollout 256 |
| E2 | 7124 | D2 no rollout 128 | D2 no rollout 256 |

## Intervenção e continuidade

A intervenção acrescenta à loss do ator `0,01 × Σ_i 1(t_i < 120 s) KL(π_ref(·|s_i) || π_atual(·|s_i)) / B`, onde `B` é o tamanho do minibatch inteiro. O relógio é lido no simulador imediatamente antes da ação. Cada uma das nove log-probabilidades da referência é obtida uma vez por observação elegível. A referência é reconstruída do mesmo checkpoint de origem a cada retomada, verificada por hash e mantida em modo de inferência, sem gradientes. O cache indexa as mesmas linhas do buffer nas quatro épocas.

Para distribuições categóricas, a derivada do termo em relação aos logits atuais é `0,01 × máscara × (p_atual − p_ref) / B`. O adaptador adiciona essa derivada aos logits no backward nativo. O cálculo das log-probabilidades usa log-softmax em float64. A loss substituta original, a loss de valor e a entropia seguem o SB3 2.7.1. O clipping global de 0,5 recebe a soma dos gradientes. A contribuição da KL pode mudar o fator de clipping e, por essa via, a atualização efetiva do crítico. O PPO mantém pesos unitários por amostra. [Implementação](../../scripts/ppo_retention_update.py)

O fork publica uma nova fronteira atômica com os pesos, Adam, observações V4, flags de início de episódio, os oito monitores, estados físicos, RNGs globais, locais e de ações, cursores naturais, sorteios, histórico e fila de estados do currículo. As janelas de coleta e o prefixo publicado de 128 rollouts continuam a contagem original de D. O manifesto identifica o checkpoint de ramo e o orçamento adicional. O monitor da fila mostra somente o progresso novo de E. O monitor interno e os logs por braço mantêm a contagem absoluta de rollout. Durante o treino usa-se a mesma recompensa, as mesmas partições, a mesma física Fidelity V2, o mesmo banco e Domain Randomization do currículo. A referência usa exclusivamente as observações da coleta on-policy corrente. [Publicação e validação](../../scripts/ppo_retention_protocol.py)

O log `updates.jsonl` registra cobertura por onda e domínio, KL em relação à referência, valor da penalização, KL usual do PPO, entropia, normas pré e pós-clipping, métricas ofensivas e defensivas, exposição natural e restaurada e tempos adicionais. A sondagem de gradientes usa um minibatch elegível no primeiro rollout novo e a cada oito rollouts. Ela mede L2 da loss PPO do ator, que inclui entropia, L2 da penalização e cosseno entre ambos antes do clipping. O restante dos minibatches usa somente o backward normal acrescido da derivada nos logits.

## Prova neutra e validação matemática

A prova consumiu **32.768 decisões**, 16.384 por stream entre os rollouts 128 e 136. Em ambos, os hashes dos pesos e de Adam coincidiram com os controles após 256 passos do otimizador. Coincidiram os estados físicos, as observações de fronteira, as flags de episódio, os RNGs, as janelas de coleta, os sorteios e históricos do currículo e os contadores. Os oito registros de atualização de cada stream concordaram, descontados os campos de duração de parede. A prova registra hashes das ações, observações, recompensas, valores e vantagens reconstruídos. Os arquivos históricos guardam agregados de coleta e fronteiras, sem fita de ações por decisão nesse trecho. A equivalência da coleta é sustentada pelos agregados, pelo estado final e pela atualização bit a bit. [Prova neutra](selective-kl-retention-v4/neutral-equivalence.json)

No primeiro ensaio, o subprocesso do SB3 enviou metadados vazios até seu primeiro reset após a restauração. O executor passou a preservar os últimos metadados válidos enquanto o episódio continua. A verificação estrutural confirmou a igualdade dos campos físicos mesmo nos workers cujos bytes do pickle divergiram. A fronteira E1 já coletada foi reaproveitada. E2 validou o executor com a preservação dos metadados ativa. A sondagem matemática também detectou um conflito entre o atributo do ator congelado e o registro de referência do observador de clipping. A separação desses campos foi verificada sobre o buffer preservado. Uma tentativa de remover um diretório temporário vazio teve `WinError 5`. As evidências foram mantidas e a limpeza ficou registrada separadamente.

| Verificação | E1 | E2 |
| --- | ---: | ---: |
| Tempo da prova neutra, com workers e publicação | 67,6 s | 68,1 s |
| Resets reproduzidos | 5 | 8 |
| Fração elegível média na prova | 44,09% | 34,64% |
| L2 do PPO do ator no primeiro minibatch pareado | 1,0790 | 1,0165 |
| L2 da KL no mesmo minibatch | 0,001492 | 0,000968 |
| KL / PPO e cosseno entre gradientes | 0,138% / +0,077 | 0,095% / −0,222 |
| Tensores com pesos diferentes após o primeiro Adam, ator / crítico | 27 / 0 | 23 / 0 |
| Custo adicional medido na atualização descartável | 0,031 s | 0,047 s |

Os testes matemáticos verificaram a direção da KL, gradiente zero na identidade, fronteira de 120 s, minibatches vazios de elegíveis e alinhamento no embaralhamento. A comparação pareada usou o primeiro rollout neutro de E2, com 144 de 2.048 decisões elegíveis, em cópias dos dois modelos do rollout 256. O gradiente bruto do crítico e o fator de clipping coincidiram no primeiro minibatch. Em ambos os braços, pelo menos um peso do ator já divergiu no primeiro passo e o hash final dos pesos divergiu após a atualização descartável. A penalização é operacional e teve magnitude pequena nessa amostra. As normas do crítico estavam elevadas nessa comparação entre o buffer de 128 e os modelos de 256, o que limita sua interpretação como medida de uma atualização típica do piloto.

Em 64 observações arquivadas selecionadas por divergência, a L2 do gradiente da penalização foi 0,03484 em E1 e 0,01221 em E2. O cosseno entre o passo de descida da penalização e o deslocamento de parâmetros em direção à referência foi +0,247 e +0,193, respectivamente. Essas observações serviram somente à sondagem. Ao repetir uma atualização de 32 passos depois de recarregar pesos e Adam, coincidiram o primeiro passo, os registros dos minibatches, o estado final e os RNGs. O coeficiente permanece 0,01. [Validação matemática](selective-kl-retention-v4/mathematical-validation.json)

O pico térmico observado nas provas foi **64,5 °C**. Passaram **28 testes dirigidos** de KL, máscara e cache, continuidade do currículo, locks e proteção térmica, avaliação e consolidação. A consolidação em memória foi conferida com as 400 partidas arquivadas e 160 cópias de teste. Os 844 hashes das fontes do plano foram reconferidos. A bateria de 160 partidas e os braços de produção ficam para execução manual.

## Avaliação e critérios congelados

Os dois checkpoints finais terão 160 partidas novas. Cada braço será avaliado com 20 seeds por modo no painel principal, 2101–2120, e no complementar, 42001–42020. Cada partida começa em 0 s na física nominal Fidelity V2, com a recompensa histórica de avaliação. O executor reaproveita as 400 partidas verificadas da origem, D1-128, D2-128, D1-256 e D2-256. O avaliador publica um arquivo por partida e usa quatro processos. As seeds 3001–3010 e a reserva de sufixos ficam fora da seleção e avaliação.

A direção prioritária em E2 exige preservar ou melhorar HP60, HP120 e P10, preservar ou reduzir mortes precoces e melhorar estritamente HP120, P10 ou mortes antes de 120 s contra D2-256. E1 testa preservação. O plano validado tem SHA-256 `75ffdc2cc1ac4a940077af4ffaa4e8f038f709175f59972b05e6f215b68faf45`. As guardas seguintes valem para cada E contra seu D-128 e D-256, separadamente em cada painel e modo.

| Guarda | Margem pré-especificada |
| --- | --- |
| HP incondicional aos 60 e 120 s | Queda de até 6 HP |
| Mortes antes de 60 e 120 s | Aumento de até 5 pontos percentuais |
| Sobrevivência média e P10 | Queda de até 10 s |
| Alcance de 315 e 360 s | Queda de até 5 pontos percentuais |
| Retorno médio | Queda de até 2 |
| XP/min e abates/min globais, antes de 120 s e a partir de 300 s | Queda de até 5% da média de referência nas seeds pareadas com cobertura |
| Dano/min antes e depois de 120 s | Aumento de até 5 HP/min |

Uma seed entre 20 corresponde a cinco pontos percentuais. Seis HP correspondem a 5% do HP inicial de referência. As taxas condicionadas à exposição exigem pelo menos dez pares observados. Guardas com cobertura histórica parcial ficam em aberto. A conclusão é emitida por modo e exige concordância nos dois painéis; perdas acima das margens impedem classificar o resultado como sucesso completo. O IC95% usa bootstrap de seeds pareadas, com os dois streams de treinamento tratados separadamente. O agregado dá peso igual a cada stream. O critério histórico de refinamento é reaplicado à série origem, 128 e 256. [Critérios e consolidação](../../scripts/ppo_retention_evaluation.py)

## Execução manual no PowerShell 5.1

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
$env:NUMEXPR_NUM_THREADS = '1'

& $Py -B -X utf8 -m scripts.run_ppo_retention validate --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_retention train --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_retention evaluate --hwinfo-csv $Sensor
& $Py -B -X utf8 -m scripts.run_ppo_retention consolidate --hwinfo-csv $Sensor
```

Execute cada etapa após o sucesso da anterior. `validate` verifica plano, arquivos, checkpoints, espaço, locks e leituras recentes do HWiNFO. `train` executa E1 e depois E2. Ctrl+C solicita parada controlada. Execute o mesmo comando para retomar da última fronteira publicada, com cadência de oito rollouts. As decisões posteriores à última fronteira serão refeitas em caso de interrupção. Braços concluídos e validados são pulados. Falha de integridade ou proteção térmica interrompe a fila. O sensor é obrigatório, com limite instantâneo de 90 °C ou 85 °C sustentados por 30 s.

Os artefatos novos ficam em `runs/ppo-experiments/v4-selective-kl-retention-128/`. Para acompanhar, leia `training-status.json` ou `E1/monitor.json` e `E2/monitor.json`. Os checkpoints ficam em `E1/checkpoints/` e `E2/checkpoints/`. Durante a avaliação, acompanhe `evaluation/status.json`. Execute novamente `evaluate` para completar partidas pendentes. A consolidação gera `evaluation/REPORT.md`, `summary.json` e `learning-curves.png`. [Plano de treinamento](../../runs/ppo-experiments/v4-selective-kl-retention-128/plan.json)

Reserve 27–33 min para o treino e 23–28 min para as avaliações. As continuações D1 e D2 somaram 1.634 s para 524.288 decisões, cerca de 321 decisões/s. A referência e o termo KL levaram cerca de 16 ms no rollout congelado com 7% de elegíveis. A sondagem de gradientes acrescentou cerca de 24 ms naquele rollout. Extrapolar para 35–44% de elegíveis sugere uma ordem de grandeza de 1% de custo no treino, ainda sem medição sustentada. O cache ocupa até 144 KiB de log-probabilidades por rollout. São 17 publicações por braço, incluindo a fronteira inicial. Reserve 0,2–0,3 GiB para checkpoints e logs, com um mínimo operacional de 2 GiB livres na validação. A duração efetiva depende da sobrevivência, da carga de fundo e da temperatura.
