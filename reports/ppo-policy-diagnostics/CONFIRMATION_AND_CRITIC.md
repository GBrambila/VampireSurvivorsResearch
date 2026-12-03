# PPO V4 — confirmação dos híbridos e calibração do crítico

Os checkpoints `15368704` (A) e `15452672` (B) pertencem à mesma run `g5-obstacles-v4-7m`. `AB` usa o extrator de A e a decisão de B. `BA` faz a troca inversa. As trocas ocorrem apenas no ator e em memória. A calibração também inclui o par estável `14342656 → 14426624`, escolhido pelas avaliações arquivadas. Os dois pares de checkpoints estão separados por 41 rollouts. [Piloto comportamental](BEHAVIORAL_PILOT.md) · [Seleção do controle](POLICY_COMPARISON.md)

## A. Confirmação nas 20 seeds

Cada combinação usa as seeds 2101–2120 nos modos determinístico e estocástico, com o mesmo cenário Fidelity V2, encoder V4, física nominal, `prefer_slash` e horizonte de 487 s. Em modo estocástico, o gerador de ações começa na seed do episódio. A recompensa de avaliação usa sobrevivência 0,10/s, XP bruto 0,10, morte −2 e potencial de HP com γ 0,9998.

O painel consolida 160 resultados. As 80 partidas originais usam as métricas do arquivo independente. As 32 partidas originais que passaram pelo piloto reutilizam a medição de bloqueios. As outras 48 foram reproduzidas para medir paredes. Nas 32 partidas inéditas do piloto com híbridos, os resultados foram reaproveitados e a reprodução recuperou os histogramas de ação necessários ao denominador de comandos direcionais. Houve 48 partidas novas de híbridos, correspondentes às 12 seeds faltantes de cada modo em `AB` e `BA`. Toda reprodução conferiu os resultados arquivados disponíveis, inclusive bloqueios do piloto quando presentes.

As tabelas e o JSON usam médias por episódio, mínimo, mediana, máximo e P05, P10, P25, P75, P90 e P95. XP/min é calculado por episódio. O JSON inclui diferenças pareadas por seed e IC95% percentis para as médias de cada contraste, com 10.000 reamostragens de seeds inteiras dentro do mesmo modo. Os três painéis são as 20 seeds, as oito selecionadas anteriormente e seu complemento de 12. Ambos os subconjuntos dependem do resultado histórico dos originais. Os intervalos descrevem a sensibilidade à composição de cada painel, com alcance limitado fora dele.

Na interação fatorial `BB − BA − AB + AA`, o sinal mede quanto o efeito da troca da decisão muda com a troca do extrator. O JSON registra mortes antes de 60, 90, 120 e 180 s. Por onda, registra chegada, sobrevivência até o fim da janela da onda e segundos de exposição. A última janela é limitada ao horizonte experimental.

Para paredes, o denominador de comandos direcionais é o número de decisões com ação diferente de `IDLE`. Uma resolução com corte é total se o deslocamento resolvido for nulo e parcial se restar deslocamento. Registramos contagens, eventos por minuto ativo e por 100 comandos direcionais. Uma decisão pode conter vários passos físicos com corte. A taxa de decisões bloqueadas conta cada decisão uma vez. As taxas agrupadas usam a soma das exposições ou dos comandos da célula. As chances de encontrar paredes e a mistura de ondas ainda variam entre trajetórias.

### Painel completo

| Modo | Ator | Tempo médio, s | Mín. / P10 / mediana / máx., s | Retorno médio | XP médio | Abates médios | XP/min médio |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Determinístico | AA | 255,24 | 67,05 / 91,33 / 303,24 / 397,07 | 50,77 | 280,50 | 307,25 | 63,44 |
| Determinístico | AB | 228,34 | 55,08 / 74,46 / 222,03 / 441,12 | 43,64 | 235,70 | 287,30 | 57,22 |
| Determinístico | BA | 259,97 | 53,37 / 126,28 / 287,04 / 401,55 | 54,85 | 316,60 | 345,65 | 68,70 |
| Determinístico | BB | 185,50 | 41,18 / 49,64 / 166,43 / 329,03 | 35,61 | 197,80 | 251,15 | 59,27 |
| Estocástico | AA | 263,53 | 70,82 / 130,87 / 299,08 / 330,27 | 51,64 | 280,80 | 333,20 | 61,89 |
| Estocástico | AB | 241,85 | 35,70 / 148,73 / 252,20 / 317,97 | 44,71 | 232,90 | 291,70 | 56,35 |
| Estocástico | BA | 262,98 | 137,08 / 194,69 / 278,52 / 325,12 | 51,10 | 276,25 | 344,20 | 61,66 |
| Estocástico | BB | 218,80 | 68,20 / 127,28 / 217,42 / 379,30 | 40,86 | 217,30 | 285,45 | 58,38 |

BA recuperou **74,47 s** sobre BB no determinístico (IC95% +20,81 a +128,15) e **44,19 s** no estocástico (−5,35 a +93,82). No determinístico, recuperou também 118,80 XP (IC +43,75 a +193,70) e 9,44 XP/min (IC +1,27 a +17,36). BA e AA tiveram médias próximas de sobrevivência, retorno e XP/min. A diferença de sobrevivência `BA − AA` foi +4,73 s (IC −59,15 a +69,15) no determinístico e −0,55 s (−36,19 a +40,40) no estocástico. Os intervalos deixam em aberto diferenças substanciais em ambos os sentidos.

As mortes antes de 120 s foram 3, 3, 2 e 6 no modo determinístico e 1, 1, 0 e 2 no estocástico, na ordem `AA, AB, BA, BB`. Na mesma ordem, chegaram à onda de 180 s 15, 12, 16 e 10 partidas determinísticas e 16, 16, 18 e 12 estocásticas. BA elevou o P10 de sobrevivência em ambos os modos e elevou o mínimo apenas no estocástico.

### Efeito da seleção das oito seeds

Diferenças médias pareadas de sobrevivência em segundos, com IC95% entre colchetes.

| Modo | Seeds | AB − AA | BA − AA | BB − AA | Interação |
| --- | --- | ---: | ---: | ---: | ---: |
| Determinístico | 8 do piloto | +16,80 [−71,05 a +116,75] | +41,97 [−59,47 a +151,69] | −50,43 [−167,19 a +76,42] | −109,19 [−216,40 a −3,76] |
| Determinístico | 12 restantes | −56,03 [−135,76 a +33,11] | −20,10 [−98,03 a +52,86] | −82,62 [−137,33 a −30,70] | −6,49 [−135,34 a +116,41] |
| Determinístico | 20 completas | −26,90 [−89,14 a +40,72] | +4,73 [−59,15 a +69,15] | −69,74 [−127,60 a −10,27] | −47,57 [−138,88 a +41,68] |
| Estocástico | 8 do piloto | +16,63 [−69,08 a +99,61] | +18,36 [−28,73 a +72,44] | −41,96 [−140,85 a +61,18] | −76,95 [−130,58 a −24,46] |
| Estocástico | 12 restantes | −47,22 [−112,00 a +19,94] | −13,15 [−61,18 a +47,35] | −46,58 [−92,14 a +2,88] | +13,79 [−87,37 a +104,90] |
| Estocástico | 20 completas | −21,68 [−75,16 a +32,63] | −0,55 [−36,19 a +40,40] | −44,73 [−94,48 a +6,12] | −22,50 [−86,15 a +39,96] |

A vantagem dos dois híbridos sobre AA no piloto se inverteu nas 12 restantes. A interação média também encolheu, com IC incluindo zero nos painéis completos. Assim, a magnitude da interação vista no piloto é sensível à seleção. O contraste BA × BB é mais informativo para a regressão tardia. Com o extrator de B fixo, a troca para a cabeça de A melhorou o resultado determinístico nas 20 seeds e elevou o XP e o XP/min nas 12 restantes, mesmo com incerteza sobre a diferença de sobrevivência nesse subconjunto.

### Bloqueios e exposição

| Modo | Ator | Passos totalmente bloqueados/min | Passos parcialmente bloqueados/min | Total / parcial por 100 comandos | Decisões bloqueadas por 100 comandos |
| --- | --- | ---: | ---: | --- | ---: |
| Determinístico | AA | 66,34 | 40,53 | 7,89 / 4,82 | 3,30 |
| Determinístico | AB | 83,81 | 52,25 | 9,94 / 6,20 | 4,19 |
| Determinístico | BA | 73,45 | 48,33 | 8,72 / 5,74 | 3,74 |
| Determinístico | BB | 94,64 | 59,60 | 11,35 / 7,15 | 4,76 |
| Estocástico | AA | 30,25 | 36,36 | 3,52 / 4,23 | 2,06 |
| Estocástico | AB | 44,16 | 53,02 | 5,16 / 6,19 | 2,99 |
| Estocástico | BA | 35,93 | 37,69 | 4,18 / 4,39 | 2,27 |
| Estocástico | BB | 40,08 | 43,34 | 4,69 / 5,07 | 2,58 |

BB apresentou mais cortes por comando que AA nos dois modos. AB apresentou a maior taxa no modo estocástico. BA ficou abaixo de BB nos dois modos e acima de AA. A ordem difere da observada no piloto selecionado. As diferenças de exposição residual e de encontros com paredes impedem atribuir o ganho de BA especificamente ao desvio de obstáculos. [Estatísticas e deltas por seed, modo, onda e subconjunto](behavioral-confirmation-20261203/hybrids/results.json) · [160 episódios e histograma de ações](behavioral-confirmation-20261203/hybrids/episodes.json)

## B. Calibração do crítico em oito estados

A seleção foi fixada por contexto e onda, antes de calcular os retornos. Usamos uma discordância e um controle em cada replay, com estados de combate, XP, obstáculos e fases tardias.

| Estado do painel | Replay de origem | Instante, s | Onda | Argmax dos originais |
| ---: | --- | ---: | ---: | --- |
| 22 | A determinístico, 2106 | 88,17 | 2 | divergente |
| 118 | A determinístico, 2106 | 360,05 | 8 | igual |
| 221 | B determinístico, 2106 | 127,87 | 3 | divergente |
| 177 | B determinístico, 2106 | 69,93 | 2 | igual |
| 335 | A estocástico, 2114 | 205,30 | 4 | divergente |
| 382 | A estocástico, 2114 | 304,23 | 6 | igual |
| 418 | B estocástico, 2114 | 25,05 | 1 | divergente |
| 509 | B estocástico, 2114 | 80,12 | 2 | igual |

Cada worker reconstrói os oito estados uma vez pelos prefixos de ações arquivados. Isso restaura o estado físico, o RNG da simulação, a progressão, os contatos e o relógio. A primeira inicialização abortou antes das continuações por diferença no hash de `pickle`. A ordem de serialização do conjunto `relocation_kinds` variava com o seed de hash do interpretador. Um teste com `PYTHONHASHSEED=2` reproduziu a divergência de digest, com tempo, tensor, RNG e métricas idênticos. `PYTHONHASHSEED=0` reproduziu os oito hashes legados. A configuração é local aos workers e preserva as seeds do simulador e das ações. A verificação original permanece obrigatória. [Primeira tentativa preservada](behavioral-confirmation-20261203/critic/first-attempt.json)

A recompensa é a única troca de configuração no estado copiado, e o vetor pré-ação é verificado novamente. Cada uma das oito réplicas usa uma seed de ação derivada do estado e do índice da réplica, comum aos quatro checkpoints. Todas as continuações usam amostragem estocástica da própria política do crítico medido, inclusive quando o replay de origem era determinístico.

O objetivo de treinamento confirmado nos manifestos tem sobrevivência 0,10/s, XP bruto 0,20, penalidade adicional de morte zero e potencial de HP com γ 0,9998. O retorno observado é `G_N = Σ_{k=0}^{N−1} γ^k r_train[k]`, com desconto por decisão. Em terminação verdadeira, `G_N` é o alvo. No horizonte externo, o alvo com a convenção do SB3 soma `γ^N V(s_final)` do próprio checkpoint. O JSON registra a parcela de bootstrap, seu peso e o hash do tensor final. A análise inclui a contagem e as médias separadas por tipo de término. Um alvo com bootstrap depende do próprio crítico e o subconjunto com terminação verdadeira é selecionado pelo desfecho.

Por estado, separamos o valor previsto, a média empírica (incluindo a versão com bootstrap quando aplicável), o erro `V − E[G]` e a incerteza Monte Carlo. Os contrastes usam `ΔV`, `ΔE[G]` pareado pelas seeds de ação e a diferença `ΔV − ΔE[G]`. Os IC95% por estado usam t de Student. Para as médias e métricas agregadas do painel, o bootstrap reamostra réplicas pareadas dentro de cada estado. A análise de sensibilidade também reamostra as quatro trajetórias de origem em blocos. Elas vêm de apenas duas seeds de cenário, o que limita a extrapolação. O JSON traz viés, MAE, RMSE, estratos por onda e faixas de `V(s)`.

O critério prático de precisão, fixado antes da coleta, é uma meia largura de até 2 unidades de retorno para o delta empírico pareado. Em valor nominal, 2 unidades equivalem a 10 XP bruto ou 20 s de sobrevivência pela recompensa de treino, antes do desconto e dos demais termos. Se a variância se mantiver, duplicar de oito para 16 continuações multiplica a meia largura de um intervalo t por cerca de 0,64. A análise de precisão usa essa projeção como aproximação.

### Resultados e precisão

As **256 continuações** executaram 409.178 decisões, com 106,48 s de exposição restante em média. Todas terminaram por morte, 64 por checkpoint. Portanto, os alvos empíricos da tabela são retornos com terminação verdadeira. Os campos de truncamento com bootstrap estão separados no JSON, com `n=0` nesta amostra. O teste dirigido exerceu o bootstrap com a observação final do ambiente e `γ^N`, além da terminação verdadeira sem bootstrap.

| Checkpoint | V(s) médio | Retorno empírico médio | Viés `V − E[G]` | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15368704 | 21,85 | 26,72 | −4,87 | 6,60 | 7,89 |
| 15452672 | 20,55 | 24,07 | −3,52 | 3,53 | 5,16 |
| 14342656 | 19,54 | 23,66 | −4,12 | 4,92 | 5,97 |
| 14426624 | 21,66 | 23,50 | −1,84 | 5,86 | 6,38 |

| Par | ΔV médio | Δ retorno empírico, IC95% MC no painel fixo | Δ erro de calibração, IC95% MC no painel fixo |
| --- | ---: | ---: | ---: |
| Regressão | −1,30 | −2,65 [−5,84 a +0,42] | +1,35 [−1,72 a +4,54] |
| Controle estável | +2,12 | −0,16 [−3,70 a +3,29] | +2,28 [−1,17 a +5,82] |

No par regredido, a previsão e a média empírica caíram no painel, mas a incerteza do delta empírico inclui zero. Também é compatível com zero a mudança média do erro. O MAE pontual caiu após a regressão. No controle, `V(s)` subiu apesar de uma média empírica próxima da anterior. Os ICs agrupados por trajetória são mais largos, inclusive para o delta empírico da regressão, de −8,80 a +2,67. A diferença de `V(s)` observada na auditoria pode refletir em parte mudanças da política e em parte calibração local. Esses oito estados deixam em aberto a participação do crítico na regressão do treinamento.

Há desvios bem localizados. No estado 118, na onda 8, mudar de A para B baixou `V(s)` em 0,57 e elevou o retorno empírico em 2,37 (IC95% pareado +1,10 a +3,65). A direção se inverte no contraste estável, com +3,32 previstos e −4,50 empíricos (IC −6,83 a −2,17). No estado 509, perto de parede na onda 2, as 32 continuações morreram após 1,38 s e produziram o mesmo retorno descontado de 0,3448. Mesmo assim, `V(s)` caiu 5,57 no par regredido e subiu 5,50 no controle. Esses exemplos demonstram erros locais de previsão com os pares fixados. Oito amostras iguais no estado 509 ainda deixam incerteza sobre desfechos raros.

A meia largura mediana do IC95% por crítico e estado foi 5,78. Para o delta empírico pareado da regressão, foi 10,92, com **dois de oito estados** abaixo ou no alvo de 2. Com 16 continuações e a mesma variância, a projeção reduz a mediana para **6,95** e mantém **dois de oito** no alvo. Duplicar a bateria inteira consumiria aproximadamente mais 15 min nas condições medidas e daria pouco ganho de resolução para o critério escolhido. A ampliação seletiva pode ter valor se uma decisão futura depender de um estado específico. [Estimativas e incerteza por estado](behavioral-confirmation-20261203/critic-validated/results.json) · [256 retornos e componentes](behavioral-confirmation-20261203/critic-validated/episodes.json)

## Intervenções propostas

1. **Testar uma janela curta com a cabeça do ator fixa.** Derivar dois braços do `15368704`, com seeds de coleta, Adam e orçamento iguais de 41 rollouts, equivalentes a 83.968 transições. Um braço repete a atualização integral. No outro, a cabeça de decisão permanece fixa enquanto extrator e crítico continuam atualizando. BA recuperou XP/min e parte substancial da sobrevivência de BB no determinístico, com o extrator novo em comum. A vantagem sobre AA foi incerta. Usar seeds nominais previamente fixadas e distintas das usadas nos diagnósticos e das finais reservadas. Medir sobrevivência pareada, P10, mortes antes de 120 s e XP/min. Registrar clipping e magnitude da atualização por ramo, pois fixar parâmetros muda a composição da norma global.
2. **Ampliar a cobertura da verificação de valor antes de alterar o crítico.** Pré-selecionar estados de mais trajetórias, incluindo física nominal, episódios com Domain Randomization e estados que produzam truncamentos. Repetir o contraste entre `ΔV` e `ΔE[G]` e alocar réplicas adicionais onde o erro possa mudar a decisão experimental. Aqui, houve erros locais nos dois pares e o MAE pontual caiu no checkpoint regredido. Isso favorece medir a calibração em mais estados antes de testar mudanças no learning rate do crítico, no coeficiente de valor ou no desconto.

## Validação e custo

- **57 testes dirigidos** passaram em 9,15 s. A suíte de referência, antes das mudanças, passou em 51 testes. Os novos casos cobrem pareamento fatorial, comandos direção/repouso, restauração, recompensa efetiva, bootstrap, incerteza Monte Carlo e retomada da coleta após interrupção.
- Com seis workers, a confirmação durou **13 min 47 s**, com pico de **79,0 °C**, e a calibração validada durou **15 min**, com pico de **79,5 °C**. A proteção térmica estrita e os locks compartilhado e da run ficaram ativos durante as coletas.
- A auditoria final conferiu os hashes das fontes de cada fase, ações e exposição dos 160 episódios, 64 seeds de ação pareadas entre os quatro críticos e a soma descontada de cada resultado. Os checkpoints de origem, seus estados do Adam e as seeds 3001–3010 foram preservados. [Plano da confirmação](behavioral-confirmation-20261203/hybrids/plan.json) · [Plano da calibração](behavioral-confirmation-20261203/critic-validated/plan.json)

## Reprodução

Executar no worktree `runs/.worktrees/ppo-experiments-v1`, com HWiNFO atualizando o CSV e os locks liberados. As duas coletas usam destinos distintos. O mesmo comando e destino reaproveitam episódios completos verificados pelo plano em caso de interrupção.

```powershell
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/behavioral-confirmation-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.confirm_ppo_hybrids `
  --project ../../.. --require-thermal --jobs 6 --output "$destino/hybrids"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.calibrate_ppo_critic `
  --project ../../.. --require-thermal --jobs 6 --output "$destino/critic"
```
