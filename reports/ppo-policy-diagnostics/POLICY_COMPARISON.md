# Comparação de políticas em observações V4 idênticas

O [piloto de equivalência](UPDATE_EQUIVALENCE.md) verificou a atualização do otimizador em dois rollouts. Esta etapa examina a mudança da política e de suas representações na queda tardia da run `g5-obstacles-v4-7m`. O diagnóstico usa inferência em CPU, com proteção térmica estrita e lock compartilhado.

## Referências e amostragem

As 75 avaliações usam física nominal, horizonte de 487 s e seeds 2101–2120 nos modos determinístico e estocástico. A regressão de `15368704 → 15452672` foi a maior queda consecutiva pela média dos dois modos, −57,24 s. O controle `14248448 → 14342656 → 14426624` minimiza a média das quatro variações absolutas entre médias de sobrevivência, duas transições em dois modos. Seu escore é de 3,03 s. A variação absoluta pareada por seed ainda é de 71,84 s em média nesse controle. [Avaliações de origem](../independent-obstacles-v4-7m/) · [Seleção reproduzível](../../scripts/ppo_observation_panel.py)

O painel reúne trajetórias de `15368704` e `15452672`, com uma seed pareada em cada modo. Para o modo determinístico, o critério entre seeds com perda de sobrevivência prioriza a onda mais tardia alcançada pela referência, depois a magnitude da perda. Para o estocástico, usa a maior perda. O replay confere tempo, término, contadores, XP, abates, HP, nível e histograma de ações com a avaliação arquivada. Guarda a sequência de ações de cada replay e o hash de cada vetor pré-ação.

| Trajetória pareada | Sobrevivência de 15368704 / 15452672 | XP de 15368704 / 15452672 |
| --- | ---: | ---: |
| Determinística, seed 2106 | 397,07 / 152,12 s | 338 / 220 |
| Estocástica, seed 2114 | 309,20 / 81,50 s | 352 / 79 |

Cada trajetória oferece até 64 observações regularmente espaçadas em decisões e até 64 adicionais, selecionadas com RNG fixo em rodízio de situações, com no máximo uma candidata por segundo e situação. Combate marca Whip ativo antes da decisão ou perda de HP/abate na transição de origem. Coleta marca XP bruto efetivamente obtido. Proximidade de XP usa a gema detalhada mais próxima até 0,85 u. Proximidade de parede usa distância livre até 0,45 u em qualquer direção V4. O rótulo de cercamento exige ao menos quatro setores ocupados no anel interno do censo. Um hook por instância conta bloqueio total e corte parcial no deslocamento resolvido. Os eventos posteriores à decisão servem apenas para agrupar amostras de origem. [Captura e critérios](../../scripts/ppo_observation_panel.py)

Foram coletadas 512 linhas de 6.232 campos, com 509 vetores distintos, provenientes de 14.108 decisões. Há 256 estados na amostra regularmente espaçada e 256 na enriquecida. As ondas 1–8 contribuíram com 170, 127, 86, 56, 44, 9, 10 e 10 estados. O painel inclui 164 estados de combate, 69 com coleta efetiva de XP, 63 com cercamento, 151 perto de parede e 61 com corte de parede. Os rótulos podem se sobrepor. A onda 8 vem de uma só trajetória. [Painel e metadados](frozen-policy-comparison-20261203/panel.json)

## Métricas e intervenção

Cada checkpoint recebe os mesmos bytes de entrada `float32`. São registrados logits brutos, log-probabilidades, probabilidades nas nove ações, KL nos dois sentidos, Jensen–Shannon e entropia em nats, margem de probabilidade entre as duas melhores ações e V(s). A comparação de parâmetros agrupa os tensores por camada, ramo e parte da rede. A similaridade das ativações compara o cosseno e o deslocamento L2 nas mesmas entradas e coordenadas, com exclusão de padding de inimigos e gemas. Os ramos do ator e do crítico são medidos separadamente. [Implementação](../../scripts/diagnose_ppo_policy_comparison.py)

Cada híbrido em memória combina os extratores de um checkpoint com as camadas posteriores do outro. O desenho fatorial com os dois originais e os dois híbridos mede a mudança das distribuições e de V(s) a partir de cada extremo. A fração projetada de um componente usa o produto interno de sua contribuição média nos dois contextos com o delta completo. As duas frações somam um e podem ficar fora de `[0, 1]`. O termo de interação `BB − BA − AB + AA` mostra a sensibilidade ao pareamento de extrator e decisão. O teste de identidade verifica a igualdade exata das saídas da cópia.

## Resultados

A tabela usa os 256 estados regularmente espaçados para as métricas neurais. Os deltas de sobrevivência e XP vêm das 20 seeds independentes por modo, em ordem determinística / estocástica.

| Par de checkpoints | Rollouts | Δ sobrevivência, s | Δ XP | JS, nats | Troca de argmax | Média de \|ΔV\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15368704 → 15452672 | 41 | −69,74 / −44,73 | −82,70 / −63,50 | 0,01162 | 18,36% | 2,62 |
| 15452672 → 15464960 | 6 | −1,55 / +19,28 | −16,00 / +18,25 | 0,00295 | 12,50% | 0,79 |
| 15368704 → 15464960 | 47 | −71,29 / −25,45 | −98,70 / −45,25 | 0,01015 | 23,05% | 2,76 |
| 14248448 → 14342656 | 46 | −2,57 / −8,06 | +29,40 / +6,10 | 0,01773 | 26,56% | 1,42 |
| 14342656 → 14426624 | 41 | +0,35 / −1,14 | −30,35 / −25,20 | 0,01962 | 27,73% | 1,50 |

**Decisões.** No par de regressão, a KL média foi 0,04655 da referência para o sucessor e 0,04848 no sentido inverso. A variação total média foi 0,1057. A entropia passou de 1,269 para 1,311 nats. A margem mediana da política de origem foi 0,070 nos estados com troca de ação e 0,241 nos demais. Nos 512 estados, os maiores deslocamentos de frequência de argmax foram noroeste, de 103 para 70 decisões, oeste, de 96 para 117, e sudoeste, de 17 para 36. Esses números descrevem escolhas no painel congelado.

**Situações.** Considerando as duas amostras, a troca de argmax na regressão foi 19,5% em combate, 14,7% na primeira onda, 17,3% na segunda, 13,9% perto de paredes, 11,5% com bloqueio de origem, 11,1% em cercamentos e 8,7% nas coletas de XP. A JS foi 0,0100 em combate, 0,0090 perto de paredes e 0,0073 em cercamentos. Na amostra enriquecida inteira, a troca foi 14,45%, com JS de 0,00987. A mudança apareceu em contextos distintos. A amostra de bloqueios apresentou menos trocas que o painel geral. [Métricas por situação, onda e trajetória](frozen-policy-comparison-20261203/results.json)

**Pesos e representações.** Na regressão, a distância L2 dos pesos foi 0,454 no ator (1,18% da norma de origem) e 0,757 no crítico (1,89%). No ator, a diferença relativa foi 0,52% no extrator e 1,60% nas camadas posteriores. O controle de 41 rollouts apresentou diferenças de 1,26% no ator e 1,40% no crítico. Na amostra regularmente espaçada, o cosseno médio da saída do extrator do ator foi 0,9963 na regressão e 0,9962 nesse controle. Na regressão, caiu para 0,9822 na última camada oculta do ator, enquanto o encoder regional ficou em 0,9996. No crítico, o extrator ficou em 0,9807 e a última camada oculta em 0,9682. A mudança de V(s) foi maior na regressão que nas duas transições adjacentes de controle. Medir a calibração do crítico exigiria retornos comparáveis a partir desses estados.

## Localização da mudança

| Par, amostra regularmente espaçada | JS ao trocar decisão | JS ao trocar extratores | Troca de argmax ao trocar decisão / extratores | Projeção da decisão em Δ probabilidades |
| --- | ---: | ---: | ---: | ---: |
| 15368704 → 15452672 | 0,00501 | 0,00296 | 16,41% / 8,59% | 60,3% |
| 15368704 → 15464960 | 0,00678 | 0,00165 | 21,48% / 6,64% | 77,9% |
| 14248448 → 14342656 | 0,01056 | 0,00159 | 21,88% / 8,59% | 76,7% |
| 14342656 → 14426624 | 0,01329 | 0,00177 | 26,17% / 9,77% | 78,6% |

As duas colunas de troca começam na política de origem de cada par. A troca no sentido inverso confirmou maior deslocamento de probabilidades para as camadas posteriores nos pares tardios. O efeito dos extratores continuou mensurável, com cerca de 40% da projeção na regressão imediata. O RMS da interação entre os módulos foi 0,00634 frente ao RMS de 0,04470 da mudança completa de probabilidades nessa comparação. Para V(s), os extratores tiveram 63,0% da projeção na regressão, indicando uma localização diferente da observada para as ações.

**Evidência de competência.** A queda tardia de sobrevivência e XP aparece nas avaliações independentes nos dois modos. As duas transições do controle mudaram mais as probabilidades e o argmax que a regressão, com médias de sobrevivência próximas e variação entre seeds e em XP. A magnitude da deriva, sozinha, teve pouca capacidade de distinguir a queda nesse contraste. As intervenções localizam mudanças de saída em entradas fixas. Atribuir perda de competência aos híbridos, ou ligar a queda especificamente a paredes, a cercamentos ou ao crítico, exigiria medir as consequências das novas ações. O painel contém quatro trajetórias selecionadas por regressão, com correlação temporal e baixa cobertura das ondas tardias. As seeds 3001–3010 ficaram reservadas.

## Validação e artefatos

**12 testes dirigidos passaram** em 5,62 s. Cobrem a paridade com a inferência oficial do SB3, as métricas de distribuição, a troca isolada de módulos, os hooks e o padding, a seleção do controle, a deduplicação da amostra enriquecida e o replay instrumentado. A bancada levou 102 s e registrou 51 amostras do HWiNFO, com média de 62,72 °C e pico de 65,0 °C. Os hashes dos seis checkpoints, o Adam das cópias de referência, o RNG e os tensores de entrada foram verificados. [Testes](../../tests/test_ppo_policy_comparison.py)

- [Resultados JSON](frozen-policy-comparison-20261203/results.json) com todos os estratos, pesos, ativações, trocas de módulos, deltas pareados de avaliação e hashes de origem.
- [Predições JSON](frozen-policy-comparison-20261203/predictions.json) com logits, probabilidades, entropia e valor por estado e checkpoint.
- [Tensor NPZ](frozen-policy-comparison-20261203/panel.npz) e [metadados JSON](frozen-policy-comparison-20261203/panel.json) com a ordem dos estados, ações, ondas, situações e hashes.

## Reprodução

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs/.worktrees/ppo-experiments-v1')
$Python = Join-Path $Projeto '.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$Id = [guid]::NewGuid().ToString('N').Substring(0, 8)
& $Python -B -X utf8 -m pytest -o addopts='' -q -p no:cacheprovider --basetemp "runs/.test-policy-comparison-$Id" `
    tests/test_ppo_policy_comparison.py tests/test_ppo_update_equivalence.py
if ($LASTEXITCODE -ne 0) { throw 'Falha nos testes dirigidos.' }
& $Python -B -X utf8 -m scripts.diagnose_ppo_policy_comparison --project $Projeto --require-thermal `
    --output "reports/ppo-policy-diagnostics/frozen-policy-comparison-$Id"
```
