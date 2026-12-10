# Parte 4.1 — Preferências contrafactuais V4

O painel passou no critério de suporte. O plano F1/F2 foi congelado com escala auxiliar **0,021277266275029294**. A prova preparatória reproduziu os controles e a retomada exata. A hipótese de transferência para partidas naturais será testada na execução manual.

No painel comum da Parte 3.5, a KL abaixo de 120 s caiu de 0,1555 para 0,0586 nats no stream 1, enquanto a defesa piorou. No stream 2, subiu de 0,0401 para 0,0877 nats, com recuperação parcial da defesa. Esses resultados encerram o piloto de KL 0,01 e fundamentam a escolha de um alvo supervisionado específico. [Painel comum](../../reports/ppo-policy-diagnostics/retention-analysis-v4/painel-comum.md) · [Resultados](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json) · [Retenção](../03-progressive-learning/RETENTION_ANALYSIS_V4.md) · [Síntese e hipótese](../../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md)

## Suporte dos rótulos

Os 4.608 resultados das nove ações registram perda de HP, XP, acertos, abates e ticks de bloqueio completo e parcial. Conferimos os hashes do painel publicado e de cada tensor V4. Um par exige HP perdido na ação dominada, zero perda na alternativa, XP, acertos e abates pelo menos iguais e zero ticks de bloqueio na alternativa. A regra de parede é conservadora porque o arquivo guarda contagens, sem alinhamento temporal dos bloqueios entre ações. Ela excluiu nove pares que passariam pela regra de apenas limitar as contagens aos valores da ação dominada. [Proveniência dos rótulos](../../reports/ppo-policy-diagnostics/DECODING_V4.md#protocolo) · [Suporte](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/data-support.json) · [Manifesto de pares](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/pairs.json)

| Partição | Estados úteis / total | Trajetórias e seeds úteis | Pares válidos | Estados com par ofensivo | Pares com XP, acertos e abates iguais a zero em ambas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ajuste | 68 / 256 | 16 | 920 | 9 | 832 |
| Validação | 36 / 128 | 8 | 524 | 6 | 456 |
| Teste | 44 / 128 | 8 | 529 | 13 | 416 |

Ajuste e teste superam os mínimos de 32 estados de oito trajetórias e 16 de quatro. As 32 seeds originais permanecem isoladas por trajetória. Os estados com pelo menos um par de XP, acertos e abates zerados em ambas as ações somam 62, 32 e 33, respectivamente. As duas categorias podem coexistir no mesmo estado. Todas as nove ações aparecem como favorecidas e dominadas no ajuste. Nordeste tem 146 preferências e norte é a ação dominada mais frequente, com 157 pares. Os pares congelados incluem repouso quando ele atende aos mesmos critérios.

| Partição | Estados úteis por onda | HP ≤30% / ≥70% | Inimigo mais próximo ≤0,25 u | Amostra de risco | Maior participação de uma trajetória |
| --- | --- | ---: | ---: | ---: | ---: |
| Ajuste | 1→30, 2→15, 3→19, 4→3, 5→1 | 2 / 54 | 58 | 68/68 | 11,8% |
| Validação | 1→17, 2→4, 3→14, 4→1 | 3 / 22 | 33 | 35/36 | 22,2% |
| Teste | 1→18, 2→10, 3→13, 4→1, 6→2 | 6 / 21 | 34 | 42/44 | 18,2% |

Todos os estados úteis têm inimigo a até 0,50 u. A concentração em ameaça próxima, HP alto e física nominal limita o teste de generalização. Há 34 pares de teste com quantidade de ticks diferente, incluindo 31 em que a ação dominada termina em morte. A janela termina no máximo após quatro ticks. Os rótulos comparam resultados medidos nessa janela e informam pouco sobre oportunidades ofensivas posteriores.

Os 512 tensores possuem hashes distintos. Entre estados de outra trajetória na mesma onda, a menor distância RMS por canal foi 0,1367, acima do limiar diagnóstico de 0,01. A amostra carece de vizinhos suficientemente próximos para estimar ambiguidade por observabilidade parcial. Validação e teste já foram usados em diagnósticos anteriores e continuam sendo partições diagnósticas arquivadas. O ator recebe somente o tensor V4. HP perdido, bloqueios e eventos futuros servem à construção dos pares. [Distribuições por seed, onda, ação e checkpoint](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/data-support.json)

## Objetivo e configuração congelada

Para cada par, a perda é `softplus(logit_dominado − logit_favorecido)`. O minibatch auxiliar calcula a média dos pares de cada estado e depois a média dos estados. A união das ações dominadas por pelo menos um par define a massa dominada. Massa segura soma as ações com perda de HP zero. Empates contam como meia preferência correta. Medimos as nove massas marginais, a frequência do argmax e a concentração de direção.

O ator faz um forward auxiliar de 16 estados de ajuste por época. O gradiente escalado é somado ao gradiente bruto do ator depois do backward nativo, antes do clipping global. Isso equivale à diferenciação da soma das perdas até a precisão de ponto flutuante. Os minibatches **1, 9, 17 e 25** são os primeiros de cada época. Cada seleção usa amostragem sem reposição dentro do lote e RNG dedicado, indexado pela chave `20261208`, stream, rollout e época. A chave é recuperável da fronteira publicada sem consumir RNG do PPO.

A calibração usou as normas brutas do ator nos 32 minibatches da primeira fita de A1, com mediana de **0,644443**, e quatro lotes de ajuste no ator inicial, com mediana auxiliar sem escala de **1,514392**. A razão inicial calibrada é 5%. A primeira passagem ativa pela mesma fita mediu, nos quatro passos, razões de **4,87%, 7,94%, 6,22% e 6,46%**. A média das razões foi 6,37% nos passos ativos e 0,80% nos 32 passos, atribuindo zero aos 28 sem supervisão. Essa média de razões não estima o efeito acumulado de Adam. A intensidade permanece fixa para ambos os streams. [Normas e impressões digitais](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/preparatory-validation.json)

| Braço | Stream | Controle | Rollouts | Novas transições | Passos do Adam |
| --- | ---: | --- | ---: | ---: | ---: |
| F1 | 7123 | A1-41 | 41 | 83.968 | 1.312 |
| F2 | 7124 | A2-41 | 41 | 83.968 | 1.312 |

Ambos partem de `step-15368704`, preservando pesos, Adam e cursores. O objetivo auxiliar é a única intervenção sobre o PPO dos controles. O plano mantém encoder V4, Fidelity V2, oito ambientes, 2.048 transições por rollout, minibatch 256, quatro épocas, LR 0,000025, γ 0,9998, λ 0,95, clipping de gradientes global 0,5 e Domain Randomization. O treino preserva XP 0,20, sobrevivência 0,10/s, potencial de HP e penalidade de morte zero. A avaliação usa a recompensa histórica de XP 0,10 e penalidade de morte 2, com o mesmo potencial e peso de sobrevivência. A publicação final ocorre em `step-15452672`. [Plano congelado](../../runs/ppo-experiments/v4-counterfactual-preference-41/plan.json)

## Validação preparatória

- Em A1, os oito campos do buffer arquivado e a ordem dos 32 minibatches foram conferidos. O coeficiente zero reproduziu os fingerprints do primeiro passo e o resumo numérico dos 32 passos. Um rollout novo de A2 reproduziu os mesmos tipos de evidência frente ao controle correspondente.
- Em duas cópias sobre a mesma fita A1, os valores do crítico, log-probabilidades e entropia do primeiro forward coincidiram. Os gradientes brutos dos 34 tensores do crítico foram idênticos. A alteração do ator mudou o fator global de 0,763331 para 0,762452 e os gradientes do crítico após o clipping. Pesos e momentos do Adam divergiram após a atualização ativa. Em uma sonda isolada, um pequeno passo auxiliar aumentou a margem de um par real de 3,298352 para 3,299512. A sonda testa a direção da atualização.
- A retomada do smoke ativo após o primeiro rollout reproduziu bit a bit os oito arrays da coleta seguinte, as normas de gradiente registradas, as escolhas supervisionadas, pesos e Adam. Também conferimos os oito workers, estado físico, RNGs, cursores, flags de fronteira, monitores e histórico de coleta. Foram usadas 8.192 decisões preparatórias no total, contando o rollout neutro de A2, dois rollouts ativos descartáveis de F1 e a repetição do segundo a partir da publicação. A fita de A1 foi reutilizada offline. [Prova de retomada e integridade](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/preparatory-validation.json)
- Passaram **39 testes dirigidos em 47,57 s**, incluindo seis novos casos e as suítes das infraestruturas progressiva, temporal e KL. Os novos testes cobrem rótulos ausentes, exigências de ofensiva e bloqueio, pesos iguais por estado, direção do gradiente, estabilidade da perda, isolamento do RNG, seleção do painel principal e consolidação pareada.

A validação dinâmica durou cerca de **112 s**, com pico HWiNFO de **74,8 °C** e média de 70,1 °C. A instrumentação e o gradiente auxiliar custaram 34–39 ms por rollout no smoke ativo, cerca de 0,7% da duração ativa medida nessa carga inicial. A estimativa para a fila usa os 325–336 transições/s históricos dos prefixos A1/A2 e margem para variação de trajetória. A 300–335 transições/s, os dois braços somam **8,4–9,3 min ativos**, além de aproximadamente um minuto de inicialização. As 80 partidas com quatro processos devem levar **7–11 min**, pela cadência das baterias anteriores. A publicação foi de aproximadamente 4,1 MB por fronteira no smoke. Estimamos **60–75 MB** para 14 publicações, logs e resultados, com pré-verificação de 1 GiB livre. [Medições do smoke](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/preparatory-validation.json)

## Avaliação e decisão

O plano prevê F1-41 e F2-41 nas 20 seeds 2101–2120, nos modos determinístico e estocástico, em partidas naturais na física nominal de 487 s. São 80 partidas novas previstas e 120 partidas da origem e controles reaproveitadas por identidade de cenário, configuração, seed, modo e checkpoint. O painel complementar, o holdout final e a reserva de sufixos ficam reservados. A validação e o teste de preferência serão medidos por inferência congelada na consolidação, após a publicação dos checkpoints finais.

| Critério frente ao controle do mesmo stream | Limiar |
| --- | --- |
| Massa dominada no teste arquivado | Queda de pelo menos 5 pp nos dois streams |
| HP incondicional aos 120 s | Delta positivo nos quatro recortes stream × modo e ganho ≥6 por stream, com peso igual entre modos |
| Mortes antes de 120 s | Aumento máximo de 5 pp em cada recorte |
| XP/min e abates/min | Pelo menos 95% dos respectivos valores de controle em cada recorte |
| P10 de sobrevivência | Queda máxima de 10 s em cada recorte |
| Alcance de 315 s | Queda máxima de 5 pp em cada recorte |
| Retorno médio | Queda máxima de dois pontos em cada recorte |

Mortos contribuem com zero para HP incondicional. HP condicionado usa os pares com ambos vivos. O resumo inclui HP60, dano por onda, bloqueios, XP, abates e alcance de 360 s. Os IC95% reamostram seeds pareadas dentro de cada modo. Na média dos modos, a mesma seed é reamostrada nos dois. A análise mantém os dois streams como as unidades de replicação do aprendizado e explicita a cobertura para métricas ausentes nos controles. Falha de transferência, deterioração ofensiva sistemática ou discordância entre streams encerra este piloto sem ampliação automática.

## Execução manual em PowerShell

Inicialize a sessão no worktree do experimento com o HWiNFO registrando o CSV.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
$Run = 'runs\ppo-experiments\v4-counterfactual-preference-41'
```

Execute as etapas abaixo conforme o progresso. A validação confere a prova publicada e o plano, sem repetir a coleta preparatória.

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_preference validate --hwinfo-csv $Sensor
```

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_preference train --hwinfo-csv $Sensor
```

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_preference evaluate --hwinfo-csv $Sensor
```

```powershell
& $Py -B -X utf8 -m scripts.run_ppo_preference consolidate --hwinfo-csv $Sensor
```

O executor serializa F1 e F2 sob locks, verifica leituras recentes e crescentes do HWiNFO e aplica os cortes de 90 °C em uma leitura ou 85 °C sustentados por 30 s. Use `Ctrl+C` e aguarde o encerramento. Após liberar o lock e verificar a temperatura, repita `train` para aproveitar braços concluídos e retomar da última publicação válida em 0, 8, 16, 24, 32, 40 ou 41. Rollouts posteriores à fronteira publicada são refeitos com a continuidade gravada. `--restart-arm F1` ou `--restart-arm F2` arquiva explicitamente uma tentativa incompleta e começa da origem. Use essa opção só após inspecionar uma tentativa sem fronteira utilizável. Repetir `evaluate` retoma os episódios ainda pendentes.

```powershell
Get-Content -LiteralPath (Join-Path $Run 'training-status.json') -Raw
Get-Content -LiteralPath (Join-Path $Run 'evaluation\status.json') -Raw
& $Py -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_preference.py tests/test_ppo_progressive.py tests/test_ppo_late_weighting.py tests/test_ppo_retention.py
```

Os checkpoints e a instrumentação ficam em `$Run\F1` e `$Run\F2`, nos arquivos `monitor.json`, `training.json`, `updates.jsonl`, `first-rollout.json`, `first-minibatch.json` e no diretório `checkpoints`. O avaliador publica `evaluation/episodes/*.json`, `summary.json` e `REPORT.md` em etapas separadas. A única publicação no destino de produção durante a preparação foi o plano e seu arquivo de lock. Seu SHA-256 é `87430267c71270d9e8bba362b427f39e3e2671238f42f2b9de0bf4cb2d6c8ac8`.
