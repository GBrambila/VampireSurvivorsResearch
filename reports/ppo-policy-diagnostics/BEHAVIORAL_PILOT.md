# Consequências comportamentais da regressão tardia do PPO V4

O piloto compara `15368704` (A) e `15452672` (B) da run `g5-obstacles-v4-7m`. Usa o cenário Fidelity V2 nominal, o encoder V4 e os resultados e tensores do diagnóstico em `dc4451c`. O par estável definido naquele diagnóstico oferece o controle para a futura calibração do crítico. [Painel congelado](POLICY_COMPARISON.md) · [Auditoria](AUDIT.md)

## A. Híbridos em episódios completos

Cada política usa o extrator e, em seguida, `policy_net` e `action_net` dos checkpoints indicados pelas duas letras. `AA` e `BB` são os originais. Nos híbridos `AB` e `BA`, a troca ocorre em cópia em memória e apenas no ator.

A seleção usa a variação arquivada de sobrevivência, calculada como `BB − AA` antes de avaliar os híbridos. As três quedas incluem a seed do replay pré-existente e as duas maiores quedas restantes. A estabilidade significa as três menores diferenças absolutas entre as demais seeds, após reservar as duas maiores melhoras. A amostra cobre os três estratos e é condicionada pelo resultado dos originais. Seus efeitos médios descrevem as seeds selecionadas.

| Modo | Regressões | Sobrevivência próxima | Melhoras |
| --- | --- | --- | --- |
| Determinístico | 2112, 2115, 2106 | 2101, 2111, 2113 | 2103, 2118 |
| Estocástico | 2114, 2109, 2106 | 2112, 2104, 2108 | 2119, 2102 |

O protocolo arquivado usa 487 s, física nominal, `prefer_slash` e amostragem estocástica com um gerador Torch por episódio, inicializado pela seed do cenário. O retorno de avaliação soma sobrevivência a 0,10/s, XP bruto a 0,10, morte a −2 e potencial de HP com γ 0,9998. O replay confirma recompensa, término, contadores, HP perdido, XP, abates, melhorias e histograma de ações dos originais. As métricas arquivadas desses 32 episódios são reutilizadas. O replay acrescenta bloqueios por parede e, nos quatro episódios do painel, restaura os estados de B. Os 32 episódios dos híbridos são inéditos.

Uma decisão bloqueada contém ao menos uma resolução física em que a parede cortou um comando com movimento. Um bloqueio total termina a resolução na mesma posição do início. Um bloqueio parcial deixa deslocamento residual, como em deslizamento pela face. A porcentagem usa todas as decisões como denominador, inclusive repouso. O JSON traz contagens totais e parciais e diferenças pareadas de todas as métricas por seed, modo e contraste.

### Resultados

| Modo | Extrator + decisão | Sobrevivência média, s | XP médio | Abates médios | HP final médio | Retorno médio | Decisões bloqueadas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Determinístico | AA | 238,24 | 251,63 | 280,00 | 0 | 46,21 | 4,56% |
| Determinístico | AB | 255,04 | 295,13 | 338,50 | 0 | 52,21 | 4,74% |
| Determinístico | BA | 280,21 | 334,38 | 370,38 | 0 | 58,60 | 2,57% |
| Determinístico | BB | 187,81 | 215,25 | 262,88 | 0 | 37,58 | 8,45% |
| Estocástico | AA | 235,03 | 243,25 | 299,25 | 0 | 45,06 | 3,35% |
| Estocástico | AB | 251,66 | 249,00 | 318,88 | 0 | 47,29 | 3,70% |
| Estocástico | BA | 253,39 | 260,38 | 325,00 | 0 | 48,56 | 2,11% |
| Estocástico | BB | 193,07 | 190,00 | 256,00 | 0 | 35,59 | 5,22% |

As porcentagens são médias das frações por episódio. As 64 partidas terminaram por morte, com 120 de HP perdido por partida. O HP final tem pouca capacidade de distinguir esses resultados. O maior percentual de bloqueios de `BB` ocorre em trajetórias e tempos de exposição diferentes. O piloto mede a associação entre o pareamento neural e os bloqueios, sem isolar o efeito de cada bloqueio sobre a sobrevivência.

| Modo | Seed | Estrato | AA, s | AB − AA, s | BA − AA, s | BB − AA, s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Determinístico | 2112 | queda | 314,60 | −133,45 | −2,45 | −264,60 |
| Determinístico | 2115 | queda | 312,12 | −37,10 | +15,27 | −259,67 |
| Determinístico | 2106 | queda | 397,07 | +44,05 | −209,17 | −244,95 |
| Determinístico | 2101 | próximo | 312,17 | +7,18 | −60,10 | −0,32 |
| Determinístico | 2111 | próximo | 299,68 | −164,05 | +12,40 | −3,70 |
| Determinístico | 2113 | próximo | 70,78 | +2,25 | +61,60 | −9,57 |
| Determinístico | 2103 | melhora | 67,05 | +300,48 | +334,50 | +246,17 |
| Determinístico | 2118 | melhora | 132,47 | +115,02 | +183,68 | +133,20 |
| Estocástico | 2114 | queda | 309,20 | −172,82 | +6,87 | −227,70 |
| Estocástico | 2109 | queda | 287,77 | −62,58 | +22,82 | −219,57 |
| Estocástico | 2106 | queda | 312,23 | −137,65 | −63,38 | −179,87 |
| Estocástico | 2112 | próximo | 154,57 | +92,77 | +22,60 | −11,87 |
| Estocástico | 2104 | próximo | 275,08 | +35,80 | −75,13 | −15,80 |
| Estocástico | 2108 | próximo | 284,83 | +29,97 | −9,65 | −16,63 |
| Estocástico | 2119 | melhora | 125,07 | +185,37 | +71,57 | +189,93 |
| Estocástico | 2102 | melhora | 131,52 | +162,17 | +171,17 | +145,80 |

Trocar somente a decisão (`AA → AB`) aumentou a sobrevivência média em 16,80 s e 16,63 s nos modos determinístico e estocástico. A mesma troca com o extrator novo (`BA → BB`) reduziu em 92,40 s e 60,32 s. A interação fatorial `BB − BA − AB + AA` foi −109,19 s e −76,95 s. Cada híbrido superou `AA` em cinco de oito seeds por modo. Parte da vantagem média veio das duas seeds de melhora. Entre as três quedas selecionadas, `BA` ficou 11,23 s abaixo de `AA` no estocástico, frente a −124,35 s de `AB` e −209,04 s de `BB`. No determinístico, a seed 2106 favoreceu `AB`, e 2112 e 2115 favoreceram `BA`. Isso demonstra dependência comportamental do pareamento dos módulos nas partidas testadas. A interpretação de que as camadas de decisão dominam a diferença das probabilidades em vetores fixos permanece compatível com esses resultados. A hipótese de que uma única parte do ator explique a queda em episódios completos perdeu sustentação. [Resultados pareados e contrastes](behavioral-pilot-20261203/results.json) · [64 episódios](behavioral-pilot-20261203/hybrid-episodes.json)

## B. Ação inicial e política de continuação

A seleção reúne seis discordâncias de argmax e dois controles com argmax igual por trajetória, cobrindo os quatro replays, ambas as políticas de origem e as ondas 1–8. Ela procura combate, XP, obstáculos, cercamento e amostras regularmente espaçadas. Prioriza intervalos de pelo menos dez segundos na mesma trajetória. Quando faltam candidatos com todas as preferências, prevalecem os estados disponíveis com a concordância solicitada. Os rótulos reais e a prioridade de seleção constam no JSON.

O replay confere ações, tempos dos estados, hashes dos 512 vetores e a igualdade com as quatro avaliações de origem. Cada cópia preserva simulador, contatos, fila de ataques, progressão, relógio e RNG físico, com observador e adaptador ligados ao simulador copiado. Antes de executar os contrafactuais, a trajetória original foi repetida a partir de cada cópia com a política de origem. Os hashes físicos, de métricas e de RNG foram comparados na primeira decisão e nas decisões que cobrem 1, 3 e 10 s ou o término anterior. Um hash do registro de todas as transições desse intervalo confere as ações e seus resultados. No modo estocástico, a verificação restaura o gerador Torch antes da primeira amostra. Nos contrafactuais, o argmax forçado substitui essa amostra e os dois ramos começam a continuação com o mesmo estado do gerador imediatamente posterior à amostra original.

A intervenção força cada um dos dois argmax. Depois, ambos os ramos seguem `AA` ou ambos seguem `BB`, em execuções separadas, no modo do replay. As medidas usam os marcos do relógio físico, sem encurtar a decisão para amostrar. Quando o marco cai dentro de uma ação, sobrevivência e XP incluem o trecho decorrido e o potencial de HP acumula somente transições completas. A morte anterior encerra a exposição e o retorno, com HP zero no marco. Um truncamento anterior deixa a sobrevivência no marco censurada. As métricas comparam o efeito local da ação inicial sob cada continuação e dependem da distribuição de estados selecionada.

### Resultados

Os 32 estados passaram na restauração e os oito controles produziram resultados idênticos para a mesma ação e continuação. Foram verificadas 14.108 ações e todos os 512 vetores do painel nos quatro replays. Entre os estados selecionados, 18 são das ondas 1–2, dez das ondas 3–5 e quatro das ondas 6–8. Os rótulos incluem 20 estados perto de XP, dez de combate, nove perto de obstáculos, quatro cercamentos e três com bloqueio observado na trajetória de origem.

Os deltas são da ação nova sobre a antiga nos 24 estados com discordância, 12 por modo. A mesma política continua ambos os ramos de cada linha.

| Continuação | Janela | Δ HP perdido | Δ XP | Δ abates | Δ decisões bloqueadas | Δ retorno | Mortes extras nova / antiga |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AA | 1 s | +0,33 | −0,17 | +0,13 | −0,04 | −0,017 | 0 / 0 |
| BB | 1 s | +0,38 | −0,21 | +0,25 | +0,54 | −0,021 | 0 / 0 |
| AA | 3 s | −1,50 | −0,04 | +0,08 | −1,21 | −0,001 | 0 / 0 |
| BB | 3 s | +1,04 | +0,58 | +0,50 | +0,33 | +0,058 | 0 / 0 |
| AA | 10 s | −1,46 | +1,25 | +0,63 | −1,92 | +0,129 | 0 / 0 |
| BB | 10 s | −3,00 | +0,29 | +0,33 | +2,38 | +0,224 | 0 / 2 |

Em 1 s, a ação nova aumentou o dano em dois estados em cada continuação, com um caso em comum. Em 10 s, ela aumentou o dano em 3/24 com `AA` e 4/24 com `BB`, e reduziu em 7/24 e 8/24, respectivamente. Houve três inversões de sinal entre as continuações. Em 18,80 s do replay determinístico de `15368704`, a troca de oeste para sudoeste causou +8 de dano e −5 XP com `AA`, e −20 de dano e +14 XP com `BB`, aos 10 s. Os dois casos em que a ação antiga morreu e a nova permaneceu viva pertencem à onda 3, no replay determinístico de `15452672`, com a continuação `BB`. Nenhum ramo foi censurado antes dos marcos. O potencial de HP acumulado termina antes do marco em 3, 7 e 38 de 128 ramos, respectivamente em 1, 3 e 10 s, por causa de ações ainda em andamento.

O efeito da ação nova varia com o estado e com a política que assume em seguida. A média local de dano e retorno em 10 s, nos estados selecionados, favoreceu a ação nova nas duas continuações. Os resultados sustentam efeitos locais específicos e deixam em aberto a origem da queda ao longo de um episódio. A continuação estocástica tem RNG comum por decisão, com duração de decisões e condições físicas posteriores sujeitas à divergência entre ramos. [Resultados por estado, modo e janela](behavioral-pilot-20261203/counterfactuals.json) · [Provas de restauração](behavioral-pilot-20261203/restoration.json)

## C. Protocolo de calibração do crítico

**Protocolo proposto, com custo estimado pelo piloto.** Usar `15368704` e `15452672`, mais o par estável `14342656 → 14426624`. Os dois pares têm intervalo de 41 rollouts. A proposta inicial usa oito estados, uma discordância e um controle por trajetória de origem, definidos por contexto e onda antes de observar os erros de valor. Validar os manifestos dos quatro checkpoints e reapresentar os mesmos estados e observações aos quatro críticos. Usar 16 continuações estocásticas por estado e política, totalizando 512 desdobramentos. Cada crítico recebe retornos da sua própria política.

No início de cada desdobramento, restaurar o estado físico validado e calcular `V(s)` antes de qualquer ação. Cada repetição usa uma seed de ação derivada de modo reproduzível da identidade do estado e do índice da repetição, comum aos quatro contrastes. O RNG da física começa no estado restaurado e pode evoluir de forma distinta depois de ações diferentes. Usar `EpisodeSettings` de treinamento do manifesto e conferir a identidade do tensor ao trocar só a recompensa. Os quatro manifestos usam sobrevivência 0,10/s, XP bruto 0,20, penalidade adicional de morte 0 e potencial de HP com γ 0,9998. O desconto avança por decisão, inclusive quando um upgrade encurta a ação.

O alvo em terminação verdadeira é `G = Σ_{k=0}^{N−1} γ^k r_train[k]`. Usar o potencial terminal já aplicado por `Episode.step`. No horizonte externo, registrar separadamente o retorno observado e a estimativa com bootstrap `G + γ^N V_mesmo_checkpoint(s_final)`, de acordo com o tratamento do SB3. Esse segundo número depende do crítico testado. A análise de partidas com terminação verdadeira deve informar sua cobertura, pois a exclusão de truncamentos seleciona trajetórias. O retorno independente e o alvo TD(λ) dos rollouts históricos respondem a perguntas distintas dessa estimativa empírica condicional.

Calcular, para cada estado e crítico, média e erro-padrão do alvo, erro assinado `V(s) − E[G|s]`, MAE e RMSE sobre médias por estado. Comparar a mudança de `V(s)` com a mudança da média empírica, com pareamento por estado e repetição. Apresentar calibração por onda e amplitude do valor, com incerteza Monte Carlo por estado e reamostragem agrupada por trajetória de origem para contrastes agregados. O piloto proposto mede física nominal. A calibração na distribuição de treinamento exige outro painel com variação sorteada no reset pelo contrato de Domain Randomization, preservando seeds, multiplicadores e o pareamento entre políticas. As seeds finais 3001–3010 permanecem reservadas.

Com os 431,92 decisões/s medidos na avaliação em quatro processos, 512 desdobramentos com continuação média de 120–240 s custariam cerca de **36–71 min**. Se todos processassem o horizonte completo de 487 s nesse throughput, seriam cerca de 2 h 24 min. São estimativas a 15 decisões/s simulado, com variação esperada por densidade, tempo de exposição e tamanho da amostra. O contraste prioritário com dois críticos e a mesma amostra por crítico custaria aproximadamente metade. A calibração permanece planejada. [Contrato e cálculo de custo](behavioral-pilot-20261203/critic-protocol.json)

## Validação e artefatos

- A suíte dirigida anterior à implementação passou em 18 testes. A verificação final passou em 51 testes em 8,80 s, com cobertura de replay estocástico V4, rejeição de testemunha divergente, isolamento da troca no ator, seleção, bloqueios, morte e truncamento em janelas físicas, encoder e locks.
- A execução completa levou 724,75 s, com 114,75 s para restaurar e verificar estados, 113,60 s para ramificar e 494,07 s no bloco restante de híbridos e replays. O HWiNFO registrou 49,2 °C no início, média de 69,33 °C, pico de 74,5 °C e 361 amostras. Foram mantidos o lock compartilhado, o lock da run e a proteção térmica estrita.
- Os 83 hashes de origem foram conferidos no fim, incluindo ZIPs e manifestos de ambos os modelos, painel e avaliações arquivadas. Pesos e Adam carregados permaneceram intactos. A verificação adicional confirmou 64 argmax em inferência unitária, 32 restaurações e 384 marcos de resultado. [Plano de estados](behavioral-pilot-20261203/branch-plan.json) · [Integridade, versões e tempos](behavioral-pilot-20261203/results.json)

## Reprodução

No worktree `runs/.worktrees/ppo-experiments-v1`, com HWiNFO atualizando o CSV e os locks livres, executar em PowerShell.

```powershell
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/behavioral-pilot-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.diagnose_ppo_behavior `
  --project ../../.. --require-thermal --jobs 4 --output $destino
```
