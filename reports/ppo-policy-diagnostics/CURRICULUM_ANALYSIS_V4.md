# Parte 3.4 · Currículo e retenção de competências V4

**O currículo aumentou a exposição tardia nos dois streams, mas nenhum satisfez o critério de refinamento progressivo.** D1 preservou a defesa inicial e aumentou os abates por minuto nos quatro recortes. No painel principal estocástico, perdeu parte do ganho intermediário depois dos 120 s. D2 terminou com menos HP aos 60 e 120 s nos quatro recortes, mesmo com mais XP/min em três deles. A queda de D2 aparece com mudanças neurais menores que as de D1 e com segurança imediata praticamente estável no painel de quatro ticks. [Dados e contrastes](curriculum-analysis-v4/results.json)

## Partidas comparáveis

A consolidação cobre **400 partidas arquivadas**, 80 por checkpoint. São 20 seeds por painel e modo, com inícios naturais em 0 s e física nominal. A origem é `15368704`. Os rollouts 128 e 256 de cada D são `15630848` e `15892992`. O painel principal usa 2101–2120 e o complementar usa 42001–42020. Os pares estocásticos usam o RNG de ações inicializado pela seed do episódio. Os caminhos no código usam previsão determinística do PPO e, no modo estocástico, amostragem categórica com o gerador local por seed.

Os 80 resultados de `evaluation-complementary-128/D1.json` e `D2.json` coincidem com os hashes de `model.zip` e dos manifestos no plano. Também conferem o cenário Fidelity V2, o horizonte de 487 s, o contrato V4, as seeds efetivas em cada modo e as parcelas do retorno. A avaliação usa +0,10/s, +0,10/XP, −2 por morte e potencial de HP com gamma 0,9998. O treino usa +0,20/XP e coeficiente zero na morte. O JSON guarda os SHA-256 dos novos arquivos, calculados na auditoria, além dos hashes de checkpoint publicados. `D1.partial.json` foi excluído conforme indicado. [Validação da avaliação](curriculum-analysis-v4/results.json)

O avaliador avulso registra as mesmas medidas de HP e dano, com ausência da marca de 480 s, dos bloqueios, da ofensiva por fase e das versões do runtime. A origem complementar arquivada também carece de HP por marco e dano por onda. As comparações usam a interseção da cobertura, indicada por `n`. O HP incondicional atribui zero às mortes anteriores à marca quando o protocolo a registrou. Os contrastes condicionados usam as seeds que sobreviveram à marca em ambos os checkpoints. O dano/min de uma onda usa a exposição de cada episódio e requer exposição nos dois lados. Ofensiva por fase é comparável entre 128 e 256 no painel principal, com o mesmo critério de atribuição ao início da decisão.

O IC95% usa 10.000 reamostragens de seeds pareadas por painel e modo. P05/P10 são diferenças entre os quantis de sobrevivência dos dois checkpoints reamostrados, com interpolação linear. Com 20 partidas, a cauda depende de poucos casos. Os intervalos são diagnósticos, sem ajuste por multiplicidade e condicionados a dois streams de treino. As partidas de avaliação medem incerteza por seed e as repetições de aprendizado são D1 e D2.

| Painel / modo | Checkpoint | Retorno | Sobrevivência média / P05 / P10 (s) | XP/min | Abates/min | 315 / 360 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Principal / det. | Origem | 50,77 | 255,2 / 70,6 / 91,3 | 63,44 | 71,11 | 15% / 10% |
| | D1-128 | 53,61 | 280,3 / 160,7 / 203,6 | 59,37 | 65,50 | 30% / 0% |
| | D1-256 | 50,61 | 272,4 / 162,1 / 168,4 | 55,90 | 74,71 | 25% / 5% |
| | D2-128 | 48,05 | 270,5 / 119,6 / 153,9 | 48,73 | 59,59 | 35% / 15% |
| | D2-256 | 47,36 | 245,8 / 36,4 / 65,7 | 59,54 | 70,99 | 35% / 15% |
| Principal / estoc. | Origem | 51,64 | 263,5 / 122,4 / 130,9 | 61,89 | 74,79 | 15% / 0% |
| | D1-128 | 57,13 | 309,8 / 265,5 / 290,5 | 55,96 | 65,66 | 30% / 5% |
| | D1-256 | 49,52 | 268,7 / 144,2 / 153,4 | 55,94 | 77,15 | 30% / 0% |
| | D2-128 | 52,44 | 292,9 / 186,2 / 245,6 | 52,98 | 69,25 | 30% / 0% |
| | D2-256 | 38,56 | 215,5 / 59,6 / 62,2 | 52,94 | 66,45 | 30% / 10% |
| Complementar / det. | Origem | 39,44 | 211,6 / 58,1 / 75,2 | 55,80 | 71,66 | 15% / 0% |
| | D1-128 | 50,33 | 274,8 / 124,4 / 157,7 | 53,99 | 62,28 | 20% / 10% |
| | D1-256 | 57,68 | 294,8 / 185,0 / 208,1 | 61,12 | 74,64 | 40% / 10% |
| | D2-128 | 42,57 | 247,7 / 106,8 / 144,7 | 47,42 | 58,73 | 25% / 0% |
| | D2-256 | 45,26 | 241,2 / 81,9 / 102,6 | 55,71 | 67,38 | 20% / 5% |
| Complementar / estoc. | Origem | 41,57 | 230,5 / 119,9 / 124,4 | 53,51 | 67,47 | 5% / 0% |
| | D1-128 | 48,64 | 274,9 / 167,7 / 171,1 | 51,31 | 63,65 | 15% / 5% |
| | D1-256 | 51,19 | 273,0 / 155,6 / 185,1 | 56,73 | 78,29 | 35% / 0% |
| | D2-128 | 48,41 | 267,5 / 130,1 / 154,8 | 52,69 | 65,85 | 35% / 15% |
| | D2-256 | 43,45 | 242,7 / 123,2 / 137,2 | 53,73 | 70,64 | 10% / 5% |

A tabela usa médias por partida, exceto os percentis identificados. As duas partidas completas de 487 s ocorreram com D1 no modo determinístico complementar, uma em cada checkpoint. O JSON inclui totais de XP e abates, retornos, alcance de 300 e 487 s, mortes antes de 60/90/120/180 s, HP por marco e dano por onda, com contrastes contra a origem e entre checkpoints. [Curvas comparativas](curriculum-analysis-v4/retention-curves.png) · [Métricas e IC95%](curriculum-analysis-v4/results.json)

| Stream | Painel / modo | Δ sobrevivência em s [IC95%] | Δ P10 em s [IC95%] | Δ HP120 incondicional [IC95%] |
| --- | --- | ---: | ---: | ---: |
| D1 | Principal / det. | −7,9 [−49,0, +33,8] | −35,2 [−117,0, +87,6] | +3,9 [−7,3, +15,8] |
| D1 | Principal / estoc. | −41,2 [−70,3, −14,7] | −137,1 [−156,4, −26,2] | +12,3 [+1,2, +23,1] |
| D1 | Complementar / det. | +20,0 [−33,7, +75,0] | +50,5 [−53,5, +146,2] | +0,1 [−14,6, +14,8] |
| D1 | Complementar / estoc. | −1,9 [−38,6, +34,2] | +14,0 [−70,2, +92,9] | +1,9 [−9,5, +12,6] |
| D2 | Principal / det. | −24,8 [−91,7, +40,2] | −88,2 [−205,0, +70,6] | −22,7 [−46,0, −0,2] |
| D2 | Principal / estoc. | −77,4 [−135,1, −20,1] | −183,4 [−236,4, −73,7] | −35,5 [−58,4, −13,3] |
| D2 | Complementar / det. | −6,6 [−71,6, +59,3] | −42,1 [−102,5, +68,4] | −6,0 [−30,0, +16,7] |
| D2 | Complementar / estoc. | −24,8 [−75,2, +26,7] | −17,6 [−97,3, +56,5] | −16,9 [−36,2, +3,7] |

Os deltas comparam rollout 256 ao 128 dentro de cada stream. Nos indicadores raros, intervalos degenerados refletem a pouca variação observada e têm valor descritivo para o painel.

- **D1 redistribuiu o desempenho.** Abates/min aumentaram nos quatro recortes, de +9,2 a +14,6, com IC95% acima de zero em todos. O HP60 subiu de 4,0 a 11,8 pontos. No principal estocástico, o alcance de 300 s caiu de 85% para 55%, o dano/min da onda 3 cresceu 43,5 [19,8, 73,3], e os abates/min de 120 a 300 s subiram 35,1 [21,2, 52,5]. No complementar, a sobrevivência final superou a origem em 83,2 s no determinístico [26,7, 139,2] e 42,5 s no estocástico [3,7, 81,2]. O ganho defensivo inicial coexistiu com perda de robustez intermediária no principal estocástico. [Métricas por fase](curriculum-analysis-v4/results.json)
- **D2 perdeu parte da defesa inicial adquirida.** No principal estocástico, mortes antes de 120 s passaram de 0/20 para 6/20, Δ +30 p.p. [10, 50]. Mesmo nas 19 seeds que sobreviveram aos 60 s em ambos, o HP caiu 23,4 [−41,8, −5,4]. O dano/min da onda 1 subiu 28,2 [8,6, 48,0], e os bloqueios por 100 comandos de movimento subiram 4,1 [1,1, 7,8]. O retorno caiu 13,9 [−26,1, −1,6] e os abates totais 96,4 [−171,4, −19,8], com XP/min praticamente estável. No principal determinístico, XP/min subiu 10,8 [1,9, 19,2] e XP/min antes de 120 s subiu 17,6 [10,3, 24,6]. O alcance de 315 s ficou estável nos dois modos principais, enquanto caiu de 35% para 10% no complementar estocástico. A evidência sustenta perda seletiva de desempenho defensivo, com ofensiva e competência tardia parcialmente preservadas. [Métricas por seed](curriculum-analysis-v4/results.json)

## Exposição e otimização nos 512 rollouts

| Braço | 1–41 · ≥300/315/360 s | 42–128 · ≥300/315/360 s | 129–256 · ≥300/315/360 s | Todos · ≥300/315/360 s |
| --- | ---: | ---: | ---: | ---: |
| A1 | 4,43 / 3,15 / 2,27% | 4,09 / 2,52 / 0,90% | 5,22 / 3,36 / 1,41% | 4,71 / 3,04 / 1,38% |
| A2 | 2,26 / 1,76 / 0,96% | 4,73 / 2,79 / 1,10% | 6,31 / 4,11 / 2,10% | 5,13 / 3,29 / 1,58% |
| C1 | 5,09 / 3,75 / 1,88% | 9,17 / 6,89 / 3,27% | 7,92 / 5,49 / 2,76% | 7,89 / 5,69 / 2,79% |
| C2 | 1,26 / 0,81 / 0,00% | 2,62 / 0,64 / 0,12% | 4,93 / 2,77 / 1,12% | 3,56 / 1,73 / 0,60% |
| D1 | 4,64 / 3,14 / 2,01% | 4,92 / 1,94 / 0,86% | 8,90 / 5,73 / 3,33% | 6,87 / 4,03 / 2,28% |
| D2 | 2,48 / 0,85 / 0,05% | 10,78 / 8,14 / 5,26% | 8,02 / 5,63 / 3,46% | 8,07 / 5,72 / 3,53% |

As taxas contam decisões que **começaram** a partir de cada marco, uma vez por rollout. As quatro épocas de minibatches e os estratos de D conferem entre si. A e C vêm da análise anterior, com hashes dos planos e logs confirmados. A dispersão das ondas, a exposição em segundos, a origem dos resets e os domínios estão no JSON. [Curvas de experiência](curriculum-analysis-v4/experience-curves.png) · [Análise de A e C](LATE_WEIGHTING_ANALYSIS_V4.md)

- **Dose realizada.** A média dos dois streams foi 7,47% de decisões ≥300 s, no limite inferior da projeção de 7,3–10,2%. D1 ficou abaixo do intervalo, D2 dentro. D1 teve decisões ≥300 s em 154/256 rollouts e D2 em 156/256, ante 115 e 121 em A1/A2. Entre apenas decisões de episódios naturais, D1 chegou a 4,08% ≥300 s, ante 4,71% de A1, e D2 a 6,21%, ante 5,13% de A2. Sufixos responderam por 44,7% e 26,9% da exposição tardia de D1 e D2, respectivamente. As transições em DR foram 47,1% e 54,1%.
- **Mudança depois de 128.** A fração ≥300 s de D1 subiu de 4,83% na primeira metade para 8,90% na segunda. Contra os rollouts 42–128, a exposição restaurada passou de 1,03 para 4,18 p.p. de todas as decisões, e a natural de 3,89 para 4,72 p.p. D2 ficou perto de 8,1% entre as metades, com recuo de 10,78% no trecho 42–128 para 8,02% no trecho final. Nesse recorte, caíram a exposição tardia natural (7,66 → 5,95 p.p.), a restaurada (3,12 → 2,07 p.p.) e o domínio DR (58,7% → 51,0%). Esses dados afastam a explicação de que D2 perdeu a defesa inicial simplesmente por um aumento abrupto da exposição tardia.
- **Diversidade realizada.** Houve 41/165 resets restaurados em D1 e 33/165 em D2, com 6,89% e 5,08% das transições em sufixos. D1 usou 35 estados/seeds do banco e D2, 28. O máximo de usos por estado foi dois e três. Os sufixos concluídos duraram mediana de 39,2 s em D1 (40) e 51,1 s em D2 (33), com 131,4 e 112,1 XP/min médios, respectivamente. A composição dos sufixos difere em HP, fase e domínio. No trecho 129–256, cinco episódios responderam por 43,1% dos segundos tardios de D1 e 57,4% dos de D2. O número efetivo por concentração foi 20,0 e 12,6. A medida usa os relógios arquivados por episódio e worker, incluindo episódios que atravessaram as fronteiras. A soma concorda com os segundos registrados em cada onda.
- **Otimização.** Nas três janelas, a mediana do fator de clipping global de D1 foi 0,066 / 0,064 / 0,053, e de D2 0,064 / 0,058 / 0,050. O clipping foi acionado em todos os minibatches dos seis braços comparados. Na última janela, as normas medianas pré-clipping do ator/crítico ficaram em 0,72/9,32 em D1 e 0,72/9,98 em D2. A KL aproximada por atualização passou de 0,00153 para 0,00179 em D1 e de 0,00164 para 0,00194 em D2 entre as duas últimas janelas, com entropia final de 1,21 e 1,25 nats. As faixas são próximas das referências A/C. As métricas registradas mostram sinais de clipping persistente em todos os braços e permitem descartar um salto evidente nessas medidas agregadas como explicação única para D2.
- **Vantagens.** Em D1, a média bruta a partir de 300 s foi +0,225 / −0,152 / +0,074 nas três janelas, com 63,2% / 47,6% / 58,3% positivas. Em D2 foi −0,083 / +0,146 / +0,130, com 44,0% / 60,7% / 61,5% positivas. Há médias e dispersões brutas por onda, domínio e origem em D. As normalizadas por minibatch estão disponíveis para C. Na última janela, a média normalizada tardia foi +0,032 em C1 e −0,021 em C2. As decisões tardias receberam 13,64% / 8,81% da massa de pesos de C1/C2 e 22,08% / 14,45% da massa absoluta dos termos ponderados da loss. Esses termos registram a loss escalar. A contribuição vetorial ao gradiente por grupo de experiências permanece desconhecida.

## Políticas sobre os mesmos estados

Foram usados **614 tensores V4**, 512 do painel congelado de decodificação com os rótulos arquivados das nove ações e 102 do banco de treino, dos quais 51 em DR. Os tensores do painel e a recodificação dos estados autênticos bateram com os hashes. A amostra cobre ondas 1–9, 187 estados com até metade do HP e 170 a até 0,45 u de um obstáculo em alguma direção. Há 42 estados a partir de 300 s, dos quais 12 no painel rotulado. A parte com rótulos é nominal e enriquecida por risco. A inferência usou pesos e Adam verificados antes e depois. [Sondagem original](DECODING_V4.md) · [Probabilidades, logits e valores por estado](curriculum-analysis-v4/policy-outputs.npz)

| Stream · 128 → 256 | KL média 128 → 256 (nats) | JS média | Argmax trocado | Δ médio de V(s) | Massa sem dano, 152 estados mistos | Argmax sem dano |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 0,240 | 0,056 | 38,8% | +0,29 | 82,50 → 82,36% | 126 → 127 |
| D2 | 0,053 | 0,013 | 15,3% | +2,43 | 83,27 → 83,21% | 129 → 128 |

D1 elevou a probabilidade média de `WEST` de 17,5% para 27,6%, com queda de `NORTHWEST`, `NORTH` e `NORTHEAST`. Perto de obstáculos, as trocas de argmax foram 39,4% em D1 e 14,7% em D2. O deslocamento relativo L2 das ativações finais do extrator do ator foi de 20,2% e 11,9%. Na última camada oculta da decisão, foi 37,7% e 21,8%. O crítico de D2 elevou a estimativa média em +4,39 nos estados de HP baixo, uma medida da previsão do modelo. O painel fixo não mede o retorno futuro desses estados sob cada política.

O ganho ou a perda em trajetórias completas não apareceu como perda generalizada de competência de quatro ticks. Em D2 apenas um argmax passou de seguro a perigoso nos 152 estados mistos do painel. A competência defensiva local e os bloqueios ao longo de partidas reais podem divergir porque as ações levam a distribuições diferentes de estados. Há apenas dois casos mistos ≥300 s com rótulo e nenhum em DR. As métricas neurais estratificadas sustentam a diferença de comportamento e têm cobertura insuficiente para localizar a causa física da regressão tardia. [Ativações, ações e cobertura](curriculum-analysis-v4/results.json)

## Decisão para a Parte 3.5

**Prioridade proposta · KL de referência nas decisões on-policy das duas primeiras ondas.** Ramificar de D1-128 e D2-128, com o ator de cada checkpoint inicial congelado como referência do seu stream. D2-128 é a evidência mais direta de defesa inicial a reter. D1-128 oferece o controle de generalização da intervenção, pois D1 também melhorou a defesa inicial durante a continuação. Preservar a V4, curriculum, clipping global e o restante do PPO.

Adicionar à loss média do ator `0,01 × média_minibatch[1(t < 120 s) × KL(π_ref || π_atual)]`, com o relógio anterior à ação e redução sobre o minibatch inteiro. O coeficiente 0,01 é uma dose inicial única a testar. A referência produz as nove log-probabilidades, sem gradiente, uma vez por observação elegível. O cache segue o mesmo índice das amostras nas quatro épocas. Assim, o termo atua nos inícios naturais e a loss PPO continua livre nas fases posteriores. A penalidade e seu gradiente partem de zero quando as distribuições coincidem. A nova direção do gradiente do ator pode alterar o fator de clipping global e, indiretamente, a atualização do crítico. Registrar KL da referência por faixa, magnitude do termo, normas antes/depois do clipping e medidas ofensivas, além da KL usual por atualização.

Restringir a intervenção às primeiras ondas reduz o risco de conservar escolhas tardias inadequadas. Ainda pode conter melhorias ofensivas iniciais, especialmente em D2, que aumentou o XP/min no trecho inicial depois de 128. Observações autênticas arquivadas poderiam servir a uma loss supervisionada de âncora com logits pré-computados. Isso acrescentaria exposição a outra distribuição, custo de backward e risco de memorização. O banco de treino atual começa em 120 s e, portanto, é inadequado para proteger diretamente a faixa proposta. O painel diagnóstico de decodificação, a reserva de sufixos e as seeds finais ficam fora da escolha das âncoras e do treino. O primeiro teste deve usar a coleta corrente como única fonte de observações.

Reaproveitar D1/D2 129–256 como controles condicionados à continuidade exata. Os checkpoints 128 preservam os oito ambientes, cursores e histórico de seleção, tensores, RNGs e Adam. A auditoria conferiu os hashes, a recodificação e os estados carregados. Antes do piloto, a verificação neutra com coeficiente zero deve reproduzir a fronteira arquivada no rollout 136, incluindo o estado de Adam e o histórico de coleta. Essa prova curta valida o reaproveitamento sem repetir os dois controles completos. A referência de cada ramo é local a ele e o contraste mede a intervenção a partir de 128, dentro do stream.

- **Orçamento proposto.** Dois ramos de 128 rollouts / 262.144 transições adicionais cada, total de 524.288. A 324 decisões/s observadas, reserve 27–33 min de treino sequencial. A verificação neutra até 136 acrescentaria 32.768 decisões nas duas fronteiras, cerca de 2 min. O forward do ator congelado mediu 0,107–0,109 s por 2.048 observações em lotes de 256, em CPU com uma thread. A faixa até 120 s correspondeu a cerca de 40–42% da coleta final. O custo da referência deve ficar em torno de 0,05 s/rollout, a confirmar com workers. Um cache float32 das nove log-probabilidades ocuparia no máximo 72 KiB por rollout.
- **Avaliação proposta.** Avaliar só os dois novos finais em inícios naturais nos painéis principal e complementar, nos dois modos, com 160 novas partidas e reuso dos marcos 0, 128 e controles 256. A taxa da bateria arquivada de 240 partidas sugere 23–28 min com quatro processos. Monitorar HP60/120, mortes precoces e P10 como desfechos de retenção e XP/min, abates/min e 315/360 s como guardas de progresso. Comparar por seed dentro de cada painel/modo, observar direção concordante entre streams e preservar o critério histórico. A cadência de oito rollouts usou cerca de 137 MiB para as 32 publicações equivalentes. Reservar 0,2–0,3 GiB para checkpoints e logs adicionais.

**Confirmado:** aumento de exposição tardia, preservação parcial das habilidades de D1, regressão defensiva de D2 em partidas naturais e ausência de refinamento sustentado. **Indicativo:** a perda de HP inicial torna D2 um caso informativo para testar retenção da política durante a continuação. **Inconclusivo:** mecanismo causal da degradação, necessidade de regularização, efeito da KL na ofensiva e generalização entre outras inicializações. A regressão não autoriza caracterizar esquecimento catastrófico generalizado.

## Reprodução offline

O analisador conferiu as fontes no início e no fim, incluindo painéis, fronteiras de continuidade, manifestos e logs requeridos. A análise levou 14,3 s antes da renderização das curvas, com pico de 54,2 °C durante a execução. Foram usados leitura e forward congelado, proteção térmica estrita e locks compartilhados. Nove testes dirigidos passaram, cobrindo diferenças pareadas de quantis, lacunas de HP, relógio dos sufixos, vantagens, recompensa e compatibilidade do protocolo anterior. [Duração, temperatura e hashes](curriculum-analysis-v4/results.json)

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location -LiteralPath (Join-Path $Projeto 'runs\.worktrees\ppo-experiments-v1')
$Py = Join-Path $Projeto '.venv\Scripts\python.exe'
$Sensor = Join-Path $Projeto 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
$env:PYTHONHASHSEED = '9'
& $Py -B -X utf8 -m scripts.analyze_ppo_curriculum --hwinfo-csv $Sensor
```
