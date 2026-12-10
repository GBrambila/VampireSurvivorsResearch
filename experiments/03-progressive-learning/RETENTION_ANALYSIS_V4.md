# Parte 3.5 · Retenção seletiva de competências na V4

**A regularização produziu gradientes mensuráveis. O piloto ficou aquém do critério de retenção.** E1 perdeu HP inicial nos quatro recortes frente a D1-256. E2 recuperou parte da defesa no painel principal, com melhora de cauda nos dois modos. No complementar, o P10 subiu com incerteza ampla e o HP inicial teve resultados mistos. Nenhum E recuperou integralmente a defesa do próprio D-128. [Critérios congelados](../../reports/ppo-policy-diagnostics/SELECTIVE_KL_RETENTION_V4.md) · [Consolidação oficial](../../runs/ppo-experiments/v4-selective-kl-retention-128/evaluation/REPORT.md)

## Distância até a política de referência

O painel aprovado mantém 614 posições na ordem original, com 512 observações nominais rotuladas nas nove ações e 102 snapshots do banco de treino. As quatro faixas têm 204, 105, 263 e 42 estados, respectivamente. Os 309 estados abaixo de 120 s são todos nominais. No total, são 563 nominais e 51 variados. Há 152 estados com ações seguras e inseguras, dos quais 97 antes de 120 s e dois a partir de 300 s. As 32 trajetórias rotuladas incluem amostragem enriquecida por risco. Os estados do banco enriquecem o conjunto de observações tardias e carecem de rótulos para as nove ações. [Painel original](../../reports/ppo-policy-diagnostics/decoding-v4-20261204-panel/panel.json) · [Análise anterior](../../reports/ppo-policy-diagnostics/CURRICULUM_ANALYSIS_V4.md#políticas-sobre-os-mesmos-estados)

As quatro saídas D já arquivadas foram conferidas pelo hash do painel aprovado. A leitura térmica do HWiNFO deixou de avançar às 00h39 de 06/12/2026. A etapa seguinte retornou `sensor_unavailable` antes de carregar os atores E. **Permanece pendente a comparação D/E nas 614 observações e nos rótulos contrafactuais.** A KL dos logs abaixo usa os estados coletados por cada braço durante o treino. A redução de afastamento exige medir D e E nas mesmas entradas.

| Tempo absoluto | Estados | D1-128 → D1-256, KL / TV / trocas | D2-128 → D2-256, KL / TV / trocas |
| --- | ---: | ---: | ---: |
| [0, 60) | 204 | 0,132 / 0,187 / 31,9% | 0,034 / 0,098 / 18,1% |
| [60, 120) | 105 | 0,201 / 0,234 / 42,9% | 0,051 / 0,112 / 10,5% |
| [120, 300) | 263 | 0,331 / 0,284 / 42,6% | 0,069 / 0,119 / 14,8% |
| ≥300 | 42 | 0,291 / 0,261 / 38,1% | 0,053 / 0,107 / 16,7% |

Nos 97 estados mistos iniciais, a massa segura de D1 foi 87,2% → 86,4%, com argmax seguro em 85 dos 97 nos dois marcos. D2 foi de 88,6% → 87,7%, com argmax seguro em 86 → 85 estados. A evolução em quatro ticks teve pouca capacidade de distinguir a deterioração de HP que D2 registrou em partidas completas. O resultado restringe a interpretação desse painel a alternativas imediatas nas situações cobertas. O JSON preserva também JS, entropia, margens, valor, HP, proximidade a ameaças e folgas de `Walls` e `PlayerWall`. [Comparações e segurança](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json)

## Intensidade e atualização

As 256 atualizações E e as 256 correspondentes de D foram conferidas com os logs comprometidos nos checkpoints. A KL de referência amostrada abaixo é a média entre visitas elegíveis nas quatro épocas. A penalização inclui as demais observações no denominador. A razão e o cosseno usam um minibatch sondado no início e a cada oito rollouts, sem backpropagação diagnóstica nos demais.

| Braço / rollouts | Elegíveis | KL elegível, nats | Penalização média ×10⁴ | `L2(KL)/L2(PPO ator)` mediana | Cosseno mediano |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 / 129–160 | 38,8% | 0,011 | 0,43 | 0,32% | +0,101 |
| E1 / 161–192 | 36,5% | 0,072 | 2,61 | 0,65% | +0,002 |
| E1 / 193–224 | 43,3% | 0,136 | 5,89 | 0,91% | −0,169 |
| E1 / 225–256 | 35,5% | 0,101 | 3,60 | 0,68% | −0,045 |
| E2 / 129–160 | 41,8% | 0,032 | 1,33 | 0,29% | −0,271 |
| E2 / 161–192 | 34,8% | 0,043 | 1,51 | 0,26% | −0,088 |
| E2 / 193–224 | 53,2% | 0,073 | 3,89 | 0,81% | +0,009 |
| E2 / 225–256 | 45,9% | 0,105 | 4,84 | 0,69% | +0,025 |

Em E1/E2, 38,54%/43,93% das decisões eram elegíveis. O mesmo recorte nas ondas 1 e 2 dos controles corresponde a 40,13%/42,07%. Em E, as contagens por onda conferiram com a máscara temporal nos quatro intervalos. A norma auxiliar mediana foi 0,00440/0,00350, equivalente a **0,62%/0,44%** do gradiente PPO do ator, já com entropia. A maior razão observada foi 1,52%. Em cada braço, a sondagem inicial deu norma zero com ator e referência iguais. Entre as 16 com direção definida, 8/6 tiveram cosseno positivo. E1 teve KL elegível de 0,065/0,085 na primeira onda nominal/variada e 0,078/0,099 na segunda. Em E2, as mesmas células foram 0,041/0,038 e 0,093/0,093. Esses valores descrevem ocupação e atualizações diferentes dentro de cada treino. [Telemetria por onda, domínio e intervalo](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json)

| Braço | Ator / crítico pré-clipping L2 | Ator / crítico pós-clipping L2 | Fator global | KL PPO | Entropia | Deslocamento relativo de `action_net` por rollout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 0,719 / 9,324 | 0,039 / 0,498 | 0,0534 | 0,00179 | 1,214 | 0,195% |
| E1 | 0,720 / 7,761 | 0,046 / 0,498 | 0,0641 | 0,00171 | 1,192 | 0,201% |
| D2 | 0,719 / 9,976 | 0,036 / 0,499 | 0,0499 | 0,00194 | 1,247 | 0,191% |
| E2 | 0,719 / 8,274 | 0,044 / 0,498 | 0,0602 | 0,00178 | 1,243 | 0,214% |

As medianas da KL PPO medem mudanças dentro de uma atualização. O deslocamento da cabeça continuou mensurável nos dois E. A prova matemática em cópias do mesmo buffer havia demonstrado mudança do passo efetivo do ator e retomada exata. Aqui a diferença de parâmetros entre finais inclui mudanças na coleta induzidas ao longo da continuação. O gradiente bruto auxiliar atua no ator e a redução global de norma multiplica os gradientes dos dois ramos. [Prova matemática](../../reports/ppo-policy-diagnostics/selective-kl-retention-v4/mathematical-validation.json) · [Prova neutra das fronteiras](../../reports/ppo-policy-diagnostics/selective-kl-retention-v4/neutral-equivalence.json)

O temporizador dedicado somou 8,96 s em E1 e 9,95 s em E2, **0,94% e 1,10%** das respectivas continuações. A taxa ativa dessas sessões foi 274 e 289 decisões/s, frente a 305 e 339 nos sufixos D. A queda de 10,1% e 14,6% excede o acréscimo instrumentado. Carga física, composição das experiências e condições da máquina também variaram. As sessões registraram pico de 76,0 °C no treino E e de 80,2 °C na sua avaliação. [Custos e registros](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json)

## Experiências e consequências

| Braço | Decisões ≥300 / ≥315 / ≥360 s | ≥300 s natural + restaurada, pp do total | DR / decisões restauradas | Resets restaurados/total | Duração média natural / sufixo concluído |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 | 8,90% / 5,73% / 3,33% | 4,72 + 4,18 | 42,2% / 7,6% | 25/83 | 268,6 / 57,9 s |
| E1 | 8,85% / 5,88% / 3,68% | 5,27 + 3,58 | 49,9% / 6,5% | 19/76 | 283,7 / 60,8 s |
| D2 | 8,02% / 5,63% / 3,46% | 5,95 + 2,07 | 51,0% / 6,9% | 17/81 | 260,6 / 70,8 s |
| E2 | 7,01% / 4,64% / 2,79% | 5,03 + 1,98 | 44,0% / 5,5% | 16/82 | 254,2 / 61,2 s |

O recorte de 129–256 contém 262.144 decisões por braço. A exposição total ≥300 s em E1 se manteve próxima de D1, com mais partidas naturais. No último quarto, D1 teve 16,93% de decisões ≥300 s, 13,80 pp de sufixos. E1 teve 11,83%, 5,72 pp de sufixos. Em E2, 15,73% na janela 161–192 virou 2,59% na 225–256, frente a 7,49% → 8,63% de D2. E2 terminou com zero decisões ≥360 s nessa janela. A exposição ≥300 s equivaleu a 19,9/17,6 episódios efetivos no primeiro par e 12,6/12,9 no segundo, ponderados por duração tardia. Resets, exposição e episódios concluídos são denominadores distintos. As tabelas por faixa e domínio trazem quantidades, HP inicial, dano e ganhos de XP e abates dos sufixos, sem creditar o histórico anterior ao reset. [Detalhes e coberturas](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json)

Nos primeiros 120 s naturais do treino, a taxa agregada de E1 subiu de 40,0 para 43,5 XP/min e de 18,4 para 19,4 HP perdidos/min em relação a D1. E2 subiu de 37,3 para 40,2 XP/min e caiu de 22,8 para 20,5 HP perdidos/min frente a D2. Nas avaliações nominais, a primeira onda de E1 perdeu mais HP/min nos quatro recortes. No principal estocástico, a taxa agregada passou de 11,4 para 38,0 HP/min e o XP/min das duas primeiras ondas subiu 7,76. Perdeu 26,6 HP incondicionais a 60 s, também −26,6 nas seeds que chegaram ao marco com as duas políticas. Bloqueios por 100 movimentos ficaram praticamente iguais nesse recorte. No determinístico, subiram de 2,55 a 4,66. Esses padrões sustentam a deterioração inicial de E1 e uma associação com maior ritmo de coleta, com contribuição causal de rota, combate e bloqueio ainda em aberto.

E2 no principal estocástico passou de seis para uma morte antes de 120 s. O P10 ganhou **97,84 s [36,82, 184,95]**, HP120 subiu **20,25 [0,90, 40,85]** e o retorno ganhou **13,16 [0,16, 26,54]**. Nas seeds vivas sob ambas as políticas a 120 s, o delta de HP foi −1,36. A restauração da média incondicional veio sobretudo de mais partidas chegando vivas ao marco. O XP/min global subiu 5,01, o inicial caiu 1,92 e os abates/min iniciais caíram 5,84. Alcançar 315 s caiu de 6/20 para 3/20. Os bloqueios por 100 comandos caíram de 6,33 para 1,95, em trajetórias com oportunidades distintas. No complementar estocástico, E2 perdeu 3,15 HP a 120 s e 5,56 abates/min. Os dados sustentam recuperação parcial no principal, com efeitos sobre a ofensiva e o alcance que dependem do recorte.

| Painel / modo | E1 − D1, ΔHP60 / ΔHP120 / ΔP10 s | E2 − D2, ΔHP60 / ΔHP120 / ΔP10 s |
| --- | ---: | ---: |
| Principal determinístico | −24,00 / −20,00 / −36,42 | +12,60 / +13,80 / +97,31 |
| Principal estocástico | −26,60 / −28,35 / +7,53 | +15,20 / +20,25 / +97,84 |
| Complementar determinístico | −26,00 / −14,20 / −66,24 | −3,80 / +1,05 / +21,04 |
| Complementar estocástico | −7,80 / −5,60 / −46,14 | −4,00 / −3,15 / +19,69 |

Todos os contrastes usam seeds pareadas dentro de cada painel e modo. Limites de IC95% vêm de 10.000 reamostragens. Há lacunas em HP e dano da origem complementar e na ofensiva por fase dos D-128 avulsos. Taxas de dano por onda aparecem também agregadas pelos segundos de exposição, sensíveis ao número de partidas que entram na onda. As avaliações nominais e os sufixos em DR medem condições diferentes. Frequência de bloqueio e ritmo ofensivo por si só tampouco demonstram evasão ou planejamento.

## Decisão e reprodução

1. **Gradiente auxiliar.** Confirmado e pequeno nas sondas registradas, com alinhamento variável.
2. **Mudança de parâmetros.** Confirmada no buffer pareado da validação. A parcela do deslocamento acumulado atribuível diretamente ao termo permanece indeterminada nos logs da produção.
3. **Redução de divergência comportamental na referência de 128.** Inconclusiva até comparar as seis políticas nas mesmas observações. A menor KL PPO por atualização responde a uma pergunta diferente.
4. **Preservação das competências.** Parcial em E2 frente a D2, com deterioração em E1. A concordância exigida pelo plano falhou.
5. **Melhora sustentada.** Nenhum E cumpriu o critério histórico no painel principal. A evidência comportamental atual é insuficiente para justificar aumentar o coeficiente.

Os 1.600 episódios únicos e 512 rollouts D/E foram analisados em aproximadamente 36 s de processamento offline, em uma thread, incluindo os gráficos. Foram verificados hashes de 1.357 entradas e artefatos de proveniência, com referências relativas e absolutas para algumas fontes. Três testes dirigidos passaram em 2,54 s, cobrindo pareamento por stream, exposição e médias da KL. Os links e os hashes dos sete candidatos foram validados. O HWiNFO bloqueou a inferência congelada E nos limites vigentes. A reconstrução offline e a etapa de inferência são independentes. O código confere o estado dos pesos e Adam e volta a verificar os hashes antes de publicar predições.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
& $Py -B -X utf8 -m scripts.analyze_ppo_retention archives
& $Py -B -X utf8 -m scripts.analyze_ppo_retention panel --hwinfo-csv $Sensor
```

Para prosseguir com os arquivos já consolidados, use apenas a etapa `panel` após confirmar a gravação contínua do HWiNFO. O destino padrão é `retention-analysis-v4/` ao lado deste relatório. A etapa publica `painel-comum.md`, as saídas por estado e o JSON complementado. [JSON](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json) · [Curva de retorno](../../reports/ppo-policy-diagnostics/retention-analysis-v4/refinamento-retorno.png) · [Curva de P10](../../reports/ppo-policy-diagnostics/retention-analysis-v4/refinamento-p10.png) · [Síntese estratégica](../../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md)
