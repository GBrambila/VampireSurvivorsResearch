# Consequências físicas recuperáveis das representações V4

**Decisão.** Manter V4 e clipping global e voltar aos experimentos de treinamento controlado. O extrator do ator continuou a fornecer sinal físico depois da regressão. A queda de AUPRC nas camadas de decisão já existia no checkpoint de referência e coexistiu com escolhas imediatamente seguras dos dois agentes.

## Protocolo

O piloto compara os checkpoints `12847616`, `15368704`, `15452672` e `10502656` no cenário nominal Mad Forest Fidelity V2 de 487 s, com física a 60 Hz e quatro ticks por decisão. A observação é a V4 de 6.232 canais. Cada checkpoint fornece oito trajetórias, quatro determinísticas e quatro estocásticas. As seeds de episódio e amostragem estão entre 43101 e 43132. As partições de ajuste, validação e teste contêm 16, oito e oito trajetórias completas, respectivamente, balanceadas por checkpoint de origem e modo. O plano verifica interseções com as partições dos checkpoints e as baterias 2101–2120 e 42001–42020. [Plano, configuração e hashes](decoding-v4-20261204-panel/results.json)

O estudo anterior sondou a representação congelada com cabeças lineares e não lineares. Naquele painel, a geometria explícita em Deep Sets aumentou a escolha segura em 10,5 pontos percentuais. Attention com as mesmas entradas pouco mudou o resultado, enquanto a combinação com geometria ganhou 9,2 pontos em relação à Deep Sets com geometria. Essas medições motivaram separar geometria publicada, embeddings e decisões no presente piloto. A coleta atual usa exclusivamente trajetórias V4. [Estudo anterior](../../../../../reports/rl-representation-diagnostics/REPORT.md) · [Mistura regional V4](REGIONAL_MIX_V4.md)

| Amostra | Regra de seleção |
| --- | --- |
| Representativa | Quatro decisões uniformes sem reposição por episódio via reservatório causal independente da ação. |
| Risco | Até 12 decisões por episódio. Usa somente folga publicada, projeção cinemática, flag de invulnerabilidade, folga direcional para paredes e onda. Guarda um candidato por critério a cada 15 decisões, tenta incluir duas situações de parede e oito ameaças, e completa a cota dando prioridade a ondas com menor cobertura. Deixa pelo menos oito decisões entre estados enriquecidos. |

Cada episódio rodou até morte ou horizonte. Um segundo passe reproduziu a sequência de ações, com conferência do transcript completo e do hash terminal. Nos estados selecionados, a observação, o estado físico e os RNGs de física e ação foram conferidos antes da decisão. Cada uma das nove alternativas parte de uma cópia isolada. A ação original reproduziu a testemunha do próximo estado, e a comparação dos hashes verificou a origem após as nove ramificações. O rótulo de contato vem do evento de contato físico, inclusive quando a proteção impediu dano. Folga vem do teste físico antes da separação do contato jogador–inimigo. A decisão pode acabar antes de quatro ticks por upgrade, morte ou horizonte. O painel guarda HP perdido, contatos, folga, bloqueios parciais e completos, acertos e XP em cada ação. [Painel e testemunhas](decoding-v4-20261204-panel/panel.json) · [Coleta](../../scripts/ppo_probe_panel.py) · [Rótulos físicos](../../scripts/ppo_representation_spatial.py)

| Leitura | Entrada da sonda |
| --- | --- |
| Geometria V4 | Posições, velocidades, corpos, geometria defensiva, HP e dano dos inimigos detalhados. Acrescenta contexto publicado do jogador e as folgas e máscaras das duas camadas de paredes. |
| Pré-pooling | 48 embeddings contextuais de 32 canais. Preserva ordem e presença dos slots. Mantém contagens, mínimos e o mesmo contexto de regiões, gemas, personagem, arma e passivos do extrator final. |
| Extrator do ator | 733 canais com média e máximo mascarados, contagens, mínimos e o restante do contexto. |
| Decisão do ator | Saída de cada Tanh das duas camadas de 128 unidades. |
| Extrator do crítico | 733 canais do ramo independente congelado. |
| Controles Tanh | A mesma entrada de contexto e as ativações imediatamente antes e depois do primeiro Tanh de inimigos. As duas camadas da decisão também são comparadas antes e depois de seus próprios Tanh. |

As sondas linear e não linear usam os mesmos alvos, 48 épocas com seleção pela menor perda de validação, mini-lote 128 e Adam a 0,001 com `weight_decay=0,001`. A não linear tem uma camada Tanh de 32 unidades. A normalização e a frequência de classe vêm do ajuste. Limiar por classe vem da validação com alvo de recall de 90%. A referência cinemática projeta círculos publicados com velocidade constante ao longo de quatro ticks. A referência de parede compara a folga observada com a distância nominal de deslocamento em quatro ticks. Os intervalos de 95% reamostram 1.000 vezes as mesmas oito trajetórias inteiras do teste para cada par. Empates na escolha de ações recebem peso uniforme. O ranking `1 − probabilidade PPO` e as referências cinemáticas são escores, com calibração medida somente para as probabilidades de frequência e das sondas. A métrica de bloqueio exclui a ação de repouso. [Implementação das sondas](../../scripts/ppo_decoding_probes.py) · [Infraestrutura reaproveitada](../../scripts/representation_probes.py)

## Cobertura

As 32 partidas somaram 124.429 decisões e 8.289,43 s simulados. O painel contém 512 estados e 4.608 alternativas, com 152 estados de dano misto. As ondas 1 a 8 contribuíram com 204, 105, 120, 42, 29, oito, três e um estado, respectivamente. Houve 65 estados com HP de até 30%, 316 com HP a partir de 70%, 139 a até 0,10 u de uma parede e 307 a até 0,85 u de uma gema detalhada. Os bloqueios ocorreram em 411 dos 4.096 comandos de movimento, com 135 estados contendo movimentos bloqueados e livres. [Distribuição e resultados completos](decoding-v4-20261204/probes.json)

| Amostra | Estados | Dano misto | Alternativas com dano | Com contato | Com acerto | Com XP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Representativa | 128 | 3 | 13 | 33 | 85 | 59 |
| Risco | 384 | 149 | 495 | 743 | 472 | 217 |
| Ajuste | 256 | 69 | 251 | 416 | 239 | 142 |
| Validação | 128 | 38 | 128 | 163 | 118 | 61 |
| Teste | 128 | 45 | 129 | 197 | 200 | 73 |

## O que a observação permite prever

No teste, a referência cinemática obteve AUROC/AUPRC de **0,887/0,429 para dano** e **0,901/0,687 para contato**. Escolher a maior folga estimada deu 98,5% de segurança nos 45 estados mistos, com empates ponderados, ante 68,1% da escolha uniforme. Na amostra de risco foram 98,4% em 43 estados mistos. A amostra representativa do teste teve dois estados mistos, insuficientes para uma taxa comparável. A projeção usa as posições publicadas, velocidade desejada dos inimigos e raios. Obstáculos, separação entre corpos e acertos durante o deslocamento ficam fora dessa projeção. O erro absoluto de folga da referência foi 0,033 u, com o alvo e a previsão limitados a ±0,5 u para enfatizar os casos próximos de contato. [Métricas por amostra](decoding-v4-20261204/probes.json)

As folgas direcionais separaram bloqueios de movimentos livres em todas as 1.024 alternativas de movimento do teste. A comparação usa a mesma noção de distância livre da V4 e terreno nominal. Nos 37 estados próximos de parede, o argmax do PPO de referência resultou em bloqueio em 64,9% dos movimentos, chegando a 67,6% no checkpoint regredido. O alvo de dano e o alvo de parede são complementares. A escolha pela referência de folga de inimigos teve bloqueio em 66,4% dos movimentos nesse mesmo subconjunto. [Rótulos de parede](decoding-v4-20261204-panel/panel.json)

Há limites mensuráveis para prever HP apenas de uma observação. Das 776 alternativas com contato, 268 preservaram o HP mesmo sem a flag de invulnerabilidade ativa. A folga defensiva individual estava disponível em 10.713 de 14.576 pins presentes, com máscara para os restantes. Um teste controlado produziu tensores V4 idênticos com o mesmo inimigo sobreposto e resultados diferentes de HP ao mudar somente a trava interna de dano. Esse teste confirma ambiguidade do contrato para dano de quatro ticks e a contagem de contatos sem dano reúne todas as causas físicas observadas. [Teste da trava oculta](../../tests/test_ppo_decoding.py) · [Processamento de contato](../../src/vs_sim/sim.py)

## Onde o sinal permanece recuperável

As células da tabela mostram **AUROC / AUPRC de dano** no teste, usando sondas lineares. A prevalência de dano foi de 11,2% por alternativa. O AUROC da referência de frequência é 0,500 e sua AUPRC é 0,112.

| Checkpoint | Pré-pooling | Extrator ator | Decisão 1 | Decisão 2 | Extrator crítico | PPO nativo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12847616 | 0,729 / 0,307 | 0,752 / 0,267 | 0,736 / 0,266 | 0,724 / 0,204 | 0,766 / 0,306 | 0,708 / 0,248 |
| 15368704 | 0,737 / 0,307 | 0,766 / 0,284 | 0,723 / 0,270 | 0,729 / 0,218 | 0,795 / 0,354 | 0,725 / 0,249 |
| 15452672 | 0,739 / 0,307 | 0,765 / 0,285 | 0,733 / 0,264 | 0,723 / 0,212 | 0,788 / 0,344 | 0,717 / 0,249 |
| 10502656 | 0,732 / 0,307 | 0,767 / 0,278 | 0,756 / 0,292 | 0,726 / 0,210 | 0,763 / 0,300 | 0,724 / 0,253 |

O ator de referência ganhou 0,0285 de AUROC linear após o pooling, com IC de trajetória de +0,0118 a +0,0549, e perdeu 0,0235 de AUPRC, com IC de −0,0382 a +0,0123. No regredido, os efeitos foram +0,0257 [+0,0094, +0,0520] e −0,0223 [−0,0366, +0,0117]. As sondas não lineares tiveram AUROC de 0,702 → 0,767 e 0,710 → 0,776, respectivamente. O estágio agregado oferece uma leitura treinável útil mesmo quando se preserva o contexto das entidades no comparador pré-pooling. Dimensões e ordenação diferem entre estágios, e o resultado mede a acessibilidade com as sondas escolhidas.

Entre o extrator do ator e a segunda camada de decisão, a AUPRC linear caiu 0,0659 na referência [−0,1181, −0,0080] e 0,0726 no regredido [−0,1227, −0,0090]. A classificação global de dano ficou mais difícil com essa leitura. A escolha de ação segura variou −2,2 e +4,4 pp com a sonda linear, com ambos os intervalos contendo zero. A sonda não linear da segunda camada alcançou 86,7% e 91,1% de escolhas seguras, respectivamente. O sinal permanece decodificável na decisão, com diferenças dependentes da métrica e da classe da sonda. [Contrastes pareados e métricas das duas capacidades](decoding-v4-20261204/probes.json)

| Sonda ou referência | Dano Brier / ECE | Erro HP médio / quando há dano | AUROC contato | AUROC bloqueio | Segura nos mistos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frequência do ajuste | 0,099 / 0,003 | 0,73 / 3,29 | 0,500 | 0,500 | 68,1% |
| Cinemática e folga publicada | — | — | 0,901 | 1,000 | 98,5% |
| Geometria V4 linear | 0,227 / 0,361 | 2,74 / 0,97 | 0,780 | 0,903 | 77,8% |
| Geometria V4 não linear | 0,105 / 0,103 | 1,11 / 2,37 | 0,784 | 0,698 | 77,8% |
| 15368704 extrator ator linear | 0,218 / 0,345 | 2,57 / 0,97 | 0,748 | 0,740 | 82,2% |
| 15368704 extrator ator não linear | 0,151 / 0,225 | 1,78 / 1,61 | 0,767 | 0,607 | 82,2% |
| 15368704 extrator crítico linear | 0,215 / 0,353 | 2,79 / 1,16 | 0,822 | 0,739 | 88,9% |
| 15452672 extrator crítico linear | 0,212 / 0,345 | 2,73 / 1,11 | 0,826 | 0,747 | 82,2% |

As probabilidades das sondas foram mal calibradas neste piloto. Por exemplo, o extrator de referência atingiu AUPRC linear de 0,284 com Brier de 0,218, frente a 0,112 e 0,099 da frequência. O erro em pontos de HP cai entre as ações com dano, enquanto o erro sobre todas as opções aumenta. Essa distinção importa para interpretar as sondas como formas de ler sinal. As sondas incluem entre 8.127 e 137.970 parâmetros nas leituras lineares e entre 6.207 e 72.159 nas não lineares. Ajuste, regularização, proporção de risco e largura das entradas limitam conclusões sobre perda irreversível de informação.

## Regressão e saturação

- **Confirmado.** O extrator linear do ator manteve praticamente o mesmo AUROC com a regressão, −0,0008 [−0,0051, +0,0018], e a sonda não linear teve +0,0088 [−0,0025, +0,0190]. Nos dois PPOs, o argmax foi seguro nos mesmos 39 dos 45 estados mistos. Os argmaxes diferiram em sete desses estados, com a classe segura ou perigosa preservada em todos. A massa segura média passou de 86,2% a 84,9%. As escolhas foram seguras em 27/29 mistos nas ondas 1–2 e 12/16 nas ondas posteriores. A regressão conhecida em episódios coexiste com essas métricas imediatas. [Comparação dos agentes em episódios](CONFIRMATION_AND_CRITIC.md)
- **Indicativo.** A sonda linear do crítico perdeu 6,7 pp na escolha segura [−11,6, −2,0], com AUROC 0,795 → 0,788. A sonda não linear aumentou 2,2 pp [−4,9, +9,1]. O resultado aponta para uma diferença de leitura específica, com pouca sustentação para perda geral de informação no crítico.
- **Confirmado quanto à amplitude.** No teste, 48,0% e 48,2% das unidades do primeiro Tanh de decisão da referência e do regredido ficaram em módulo ≥0,99, com 0,90% e 0,95% exatamente em módulo 1. O primeiro Tanh dos inimigos ficou abaixo de 1,14% em todos os quatro checkpoints.
- **Indicativo para a leitura linear, inconclusivo como causa da regressão.** Na referência, o primeiro Tanh de decisão reduziu AUROC linear em 0,0235 [−0,0441, −0,0028] e manteve a taxa de escolhas seguras. No regredido, a diferença de AUROC foi −0,0121 [−0,0363, +0,0134]. No segundo Tanh regredido, a AUPRC linear caiu 0,0312 [−0,0700, −0,0013], enquanto a sonda não linear manteve 91,1% de segurança antes e depois. Nos Tanh iniciais dos inimigos, os deltas de AUROC linear ficaram abaixo de 0,003 em módulo. [Ativações, saturação e contrastes](decoding-v4-20261204/probes.json)

## Decisão experimental

| Hipótese ou intervenção | Classificação e decisão |
| --- | --- |
| A V4 fornece geometria relevante para antecipação imediata | **Confirmada.** As referências respondem ao contato e aos bloqueios usando o tensor atual. A trava de dano e as máscaras delimitam a previsão de HP. |
| O pooling elimina o sinal físico ou explica a regressão tardia | **Contrariada** quanto à eliminação do sinal. O desempenho agregado se manteve nos dois checkpoints centrais. A contribuição específica de um pooling condicionado à folga e aproximação permanece **inconclusiva**. |
| As camadas de decisão oferecem uma leitura global de risco menos acessível | **Indicativa.** A queda de AUPRC aparece nos dois checkpoints e a escolha segura continua forte. Alterar as camadas de decisão fica sem prioridade. |
| O ator desperdiça informação que uma sonda supervisionada já consegue usar melhor | **Inconclusiva.** A cinemática publicada supera o PPO no critério de segurança de quatro ticks. As sondas treinadas nas representações agregadas oferecem resultados mistos frente ao argmax nativo. A diferença entre objetivos imediatos e a recompensa acumulada continua relevante. Um objetivo auxiliar fica sem prioridade. |
| Manter V4 e clipping global | **Prioridade.** Encerrar esta etapa de diagnóstico e retomar experimentos de treinamento controlado. |

O piloto usa uma inicialização de sonda por variante, oito trajetórias retidas e poucas amostras das ondas mais tardias. A maioria dos estados mistos vem da seleção de risco, que usa os mesmos sinais causais que tornam as referências cinemáticas informativas. Os intervalos são exploratórios e compartilham as mesmas trajetórias entre comparações. Contato, bloqueio, acerto e XP imediato cobrem até uma decisão. A estratégia de longo prazo e a transferência ao jogo original exigem avaliação própria.

## Custo, validação e artefatos

A coleta levou 502,58 s em quatro processos CPU e atingiu 73,6 °C. As sondas, inferência congelada e análise levaram 31,88 s, incluindo 19,67 s de ajuste e inferência e 8,76 s de bootstrap e resumo, com pico de 62,1 °C. A estimativa de repetição é de cerca de nove minutos com coleta ou 32 s reaproveitando o painel no mesmo hardware. O maior RSS individual informado por um worker foi 344 MiB e o da etapa de sondagem foi 494 MiB. Cada etapa usou HWiNFO estrito, uma thread numérica por processo e os locks compartilhados.

Os 57 testes dirigidos passaram em 8,95 s. A suíte integral passou antes com 845 aprovações e três saltos em 197,54 s, e depois com 855 aprovações e três saltos em 190,17 s. As verificações incluíram partições, replay estocástico, equivalência com a inferência original, máscaras, trava oculta, isolamento do otimizador e cálculo das métricas. Os hashes dos checkpoints, os estados do Adam, os contadores e o RNG global foram conferidos. [Manifesto da coleta](decoding-v4-20261204-panel/results.json) · [Manifesto e hashes da sondagem](decoding-v4-20261204/results.json) · [Resultados JSON](decoding-v4-20261204/probes.json) · [Previsões por estado e ação](decoding-v4-20261204/predictions.npz)

## Reprodução

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs/.worktrees/ppo-experiments-v1')
$Python = Join-Path $Projeto '.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$env:PYTHONHASHSEED = '9'
$Sufixo = [guid]::NewGuid().ToString('N').Substring(0,8)
$Painel = "reports/ppo-policy-diagnostics/decoding-v4-panel-$Sufixo"
$Sondas = "reports/ppo-policy-diagnostics/decoding-v4-probes-$Sufixo"
& $Python -B -X utf8 -m scripts.diagnose_ppo_decoding --require-thermal --jobs 4 --collect-only --output $Painel
if ($LASTEXITCODE -ne 0) { throw 'A coleta do painel falhou.' }
& $Python -B -X utf8 -m scripts.diagnose_ppo_decoding --require-thermal --from-panel $Painel --output $Sondas
if ($LASTEXITCODE -ne 0) { throw 'A sondagem do painel falhou.' }
& $Python -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_decoding.py tests/test_ppo_behavior.py tests/test_representation_diagnostics.py
```

Para repetir somente as sondas, aponte `--from-panel` para `reports/ppo-policy-diagnostics/decoding-v4-20261204-panel` e use um novo destino. O HWiNFO deve publicar uma leitura recente de CPU. O comando adquire os locks compartilhados do projeto e da run.
