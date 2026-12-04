# Combinação local de embeddings regionais V4

**Manter V4 e clipping global como referências e adiar o treinamento experimental.** A mistura fixa reduziu parte da descontinuidade média com custo baixo. Os ganhos nas fronteiras coexistiram com perda média de massa segura e casos específicos de pior escolha defensiva. A bancada mede a resposta de cabeças treinadas para os embeddings originais.

## Protocolo

No V4, cada célula passa pelo mesmo `region_encoder` de seu ramo e produz 16 canais. A concatenação preserva 32 posições em ordem de anel e setor. Há oito setores centrados em N, NE, E e assim por diante. Ator e crítico têm encoders independentes. A intervenção aplica-se à saída de cada `region_encoder`, antes da concatenação. Campos físicos, máscaras, pins, ordem das células, pesos e Adam são preservados. [Extrator](../../src/vs_sim/research/deep_sets.py) · [Indexação espacial](../../src/vs_sim/research/spatial_observation.py) · [Auditoria](AUDIT.md) · [Diagnóstico anterior](REPRESENTATION_V4.md)

Aplicamos `h′ = h + a(Ā − h) + r(R̄ − h)`, em que Ā e R̄ representam os embeddings médios dos dois vizinhos imediatos em cada eixo. O eixo angular conecta os setores 7 e 0. Nos extremos radiais, a célula central ocupa a vaga do vizinho ausente. A composição preserva 75–87,5% do embedding da própria célula nas variantes testadas. Contagens, extremos, histogramas e máscaras passam pelo encoder original antes da combinação. A intensidade total foi fixada em 0,25, concentrada em um eixo ou dividida igualmente entre ambos. O controle de identidade, com os dois coeficientes zerados, reproduziu exatamente as saídas e as ativações observadas. [Intervenção e controles](../../scripts/ppo_regional_probes.py)

Foram usados os checkpoints `12847616`, `15368704`, `15452672` e `10502656` e os mesmos 512 vetores V4. Reconstruímos os tensores das 32 fronteiras verificadas a partir dos quatro replays e reaproveitamos seus rótulos físicos. Acrescentamos um cruzamento de setor por replay nas ondas 2, 3, 6 e 8. Para defesa, reutilizamos os 64 estados rotulados e acrescentamos 26 do mesmo painel, com prioridade para dano observado ou folga de até 0,15 u. Em cada estado adicional, as nove alternativas foram simuladas por até quatro ticks a partir de cópias do estado e do RNG. O replay verificou as 14.108 decisões originais, os hashes das 512 observações e os resultados finais das trajetórias arquivadas. [Plano e proveniência](regional-mix-v4-20261204-verified/results.json) · [Estados e rótulos](regional-mix-v4-20261204-verified/labels.json)

## Estabilidade espacial

Cada célula da tabela mostra TV média, JS média em nats e número de trocas de argmax. As médias incluem os quatro checkpoints com o mesmo peso. Cada fronteira contribui com oito casos arquivados ou quatro no complemento de ondas posteriores. Os quatro modelos compartilham os mesmos casos.

| Fronteira | V4 | Angular | Radial | Angular + radial |
| --- | ---: | ---: | ---: | ---: |
| Setor, onda 1 | 0,1377 / 0,03833 / 8 | 0,1201 / 0,03243 / 10 | 0,1269 / 0,03163 / 7 | 0,1240 / 0,03212 / 8 |
| Anel | 0,0804 / 0,01625 / 2 | 0,0773 / 0,01568 / 3 | 0,0768 / 0,01107 / 3 | 0,0736 / 0,01196 / 3 |
| Setor, ondas 2–8 | 0,0267 / 0,00154 / 1 | 0,0272 / 0,00167 / 0 | 0,0162 / 0,00054 / 0 | 0,0213 / 0,00098 / 0 |
| Raio de detalhe | 0,0787 / 0,00679 / 6 | 0,0659 / 0,00478 / 5 | 0,0637 / 0,00517 / 4 | 0,0625 / 0,00481 / 4 |
| Cota de pins comuns | 0,00267 / 0,000009 / 0 | 0,00289 / 0,000011 / 1 | 0,00273 / 0,000010 / 0 | 0,00295 / 0,000011 / 0 |

**Confirmado.** Na primeira onda, a mistura angular reduziu a TV média nos setores em 12,8%. A radial reduziu a JS média nos anéis em 31,9%. Cruzar uma fronteira sem alterar a física, mudando apenas a atribuição de censo, reproduziu essencialmente os deltas observados nos deslocamentos de 0,0002 u. Deslocamentos de mesma magnitude sem cruzamento tiveram TV máxima de 5,79 × 10⁻⁶ e zero trocas nas quatro condições. Nos quatro novos setores, as nove alternativas mantiveram HP perdido, acertos, XP e bloqueio. A mistura angular diminuiu o deslocamento L2 relativo do embedding do ator na travessia de setor de 24,3% para 20,5%, em média. Na cabeça final, o deslocamento passou de 35,8% para 33,2%. [Comparações por região, modelo e camada](regional-mix-v4-20261204-verified/boundaries.json)

**Contrariada neste piloto a expectativa de reduzir consistentemente as trocas de ação.** Nos setores da primeira onda, o total subiu de oito para dez com mistura angular e caiu para sete com mistura radial. Nos anéis, subiu de dois para três em todas as variantes. Nos 512 estados originais, aplicar a mistura trocou 53–64 argmax no angular, 64–94 no radial e 47–56 em ambos. Para `15368704`, a margem mediana entre as duas ações mais prováveis foi 0,241 no V4, 0,210 no angular, 0,260 no radial e 0,225 na combinação. As alterações das margens ajudam a explicar por que reduzir a distância entre distribuições nas bordas pode deixar a escolha determinística mais ou menos estável conforme o estado. [Painel congelado e ativações](regional-mix-v4-20261204-verified/frozen-panel.json)

## Direção, defesa e oportunidades

**Confirmado para a primeira harmônica angular.** A mistura angular preservou 92,7% da norma e a fase dessa componente do embedding do ator em cada anel. A norma do contraste angular total na representação ficou em 74,2–74,4% da original. Misturar os dois eixos preservou 89,7–89,8% da primeira harmônica, com cosseno de aproximadamente 0,996. Essa medida distingue a retenção da direção predominante da perda de contraste em escalas angulares menores. Ela mede o embedding, enquanto o uso da informação pela cabeça é medido nos contrafactuais. [Retenção direcional por ramo e onda](regional-mix-v4-20261204-verified/frozen-panel.json)

**Indicativo de resposta a mudanças relevantes.** Em seis pares, deslocamos o centro físico de um atacante em 45° ao redor do jogador, à mesma distância. Os deslocamentos foram de 0,158 a 0,215 u e as cópias respeitaram os testes de penetração e paredes. Em cada par, recalculamos a observação e as opções sem perda de HP. O conjunto passou a incluir alternativas antes perigosas e a excluir alternativas antes seguras. A TV média nesses pares foi 0,437 no V4, 0,426 no angular, 0,417 no radial e 0,419 na combinação. Cada checkpoint recuperou uma escolha sem dano nos dois pares em que sua escolha original deixou de ser segura, em todas as variantes. A massa direcionada ao novo conjunto seguro após o deslocamento cresceu em média 25,6–26,8 pontos percentuais, incluindo o V4. Os pares foram escolhidos pelos resultados físicos, antes da inferência. [Pares e recuperação](regional-mix-v4-20261204-verified/physical-response.json) · [Posições e ações rotuladas](regional-mix-v4-20261204-verified/labels.json)

Nos 90 estados de defesa havia 66 com todas as ações sem dano, três com perda de HP em todas as ações e 21 mistos. A amostra adicional contribuiu com 13 dos 21 mistos. Em 13 estados havia movimentos com e sem cortes de parede. Na tabela, as probabilidades são médias sobre os quatro checkpoints nos estados elegíveis. O bloqueio é condicionado à decisão de se mover e inclui cortes totais e parciais.

| Medida | V4 | Angular | Radial | Angular + radial |
| --- | ---: | ---: | ---: | ---: |
| Massa segura nos 21 mistos | 63,88% | 62,87% | 63,36% | 63,20% |
| Argmax seguro nos 21 mistos | 60,71% | 60,71% | 61,90% | 61,90% |
| Massa em movimento bloqueado nos 13 estados | 65,59% | 66,63% | 67,02% | 66,72% |
| HP perdido esperado por decisão nos 90 estados | 0,5209 | 0,5270 | 0,5174 | 0,5221 |
| XP esperado por decisão nos 90 estados | 0,1671 | 0,1677 | 0,1630 | 0,1651 |

**Confirmados os efeitos locais, inconclusiva a generalização.** A massa segura caiu nos 12 contrastes checkpoint × mistura. A maior perda média foi de 1,76 pp com o angular em `15368704`. No estado 207, aos 114,75 s, a massa segura desse modelo caiu de 67,17% para 32,45%. A ação escolhida mudou de sudoeste, sem perda de HP, para oeste, que perdeu 4 HP. Ao retirar esse estado, a diferença angular em `15368704` passa de −1,76 para −0,11 pp e fica positiva em duas das quatro políticas. O número agregado de argmax seguros permanece igual ou ganha uma escolha, conforme a variante. Os dados documentam erros localizados e deixam em aberto a magnitude do efeito em partidas completas. [Resultados pareados por amostra e onda](regional-mix-v4-20261204-verified/defense.json)

**Inconclusivo para ataque e XP.** Houve cinco estados em que ações sem dano diferiam em acertos e 18 em que diferiam em XP. A mudança média de massa na melhor alternativa sem dano ficou entre −0,17 e +0,19 pp para acertos e entre −0,30 e +0,49 pp para XP. As seis tentativas válidas de deslocar um inimigo para mudar a melhor oportunidade de ataque e as 20 de deslocar uma gema ficaram abaixo do critério de troca em ambos os sentidos. A exposição em quatro ticks permite medir oportunidades imediatas. Retorno estratégico, perseguição, coleta posterior e efeitos sobre sobrevivência continuam em aberto. [Defesa e oportunidades por grupo](regional-mix-v4-20261204-verified/defense.json) · [Tentativas físicas](regional-mix-v4-20261204-verified/labels.json)

## Latência

Ryzen 5 5600, Torch na CPU com uma thread intraop e uma interop. Oito repetições aquecidas e intercaladas por condição de `15368704`. Cada repetição usa 128 observações em chamadas unitárias ou 1.024 em lotes de 128. Valores em microssegundos por observação, mediana de cada condição.

| Carga | V4 | Identidade | Angular | Radial | Angular + radial |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ator, unitária | 810,1 | 832,7 | 826,6 | 823,0 | 828,0 |
| Ator e crítico, unitária | 1.437,4 | 1.474,4 | 1.452,3 | 1.464,2 | 1.466,0 |
| Ator, lote 128 | 55,85 | 55,88 | 58,74 | 57,08 | 57,11 |
| Ator e crítico, lote 128 | 108,84 | 108,73 | 110,58 | 111,29 | 109,54 |

**Custo aceitável para novas sondagens.** O acréscimo mediano pareado foi de 16–23 µs por chamada unitária do ator e de 0,3–1,5 µs por observação em lote para os dois ramos. A identidade mede o custo do mesmo hook e kernel. As condições usam o mesmo caminho computacional, e a dispersão entre repetições explica parte das diferenças. A medição usa tensores residentes na CPU e deixa o throughput de treinamento em aberto. [Amostras, P95 e diferenças pareadas](regional-mix-v4-20261204-verified/benchmark.json)

## Recomendação

Os resultados sustentam o efeito geométrico sobre as fronteiras e a retenção da direção predominante. As trocas de argmax e a massa defensiva ainda deixam evidência insuficiente para iniciar um treinamento experimental. A combinação fixa de 25% altera as entradas das cabeças já treinadas e torna a sua adaptação uma questão em aberto. Antes de revisitar a decisão, seria informativo obter mais pares independentes de estados mistos e de oportunidades que realmente mudam com a direção, principalmente em ondas tardias e perto de paredes.

Se houver evidência suficiente para um teste posterior, dois coeficientes residuais treináveis, inicialmente zero, permitiriam partir do V4 original e aprender a usar cada eixo. Com coeficientes zerados, o checkpoint mantém inicialmente as saídas e as descontinuidades. Uma redução após aprendizado precisaria ser demonstrada em fronteiras e em mudanças físicas, com proteção para segurança e oportunidades. A abordagem opera sobre os mesmos campos que chegam ao JEV. [Implementação do controle de identidade](../../scripts/ppo_regional_probes.py)

Uma atribuição espacial suave distribuiria a contribuição de uma entidade entre células vizinhas antes da codificação. Ela poderia tornar a própria transição de censo mais contínua. A mistura testada atenua seus efeitos depois do encoder. A fração de contagem pode conservar massa. Máscaras, mínimos, máximos, histogramas e a transição do raio de detalhe exigem regras próprias. O simulador e o JEV teriam de coordenar essas semânticas e testar paridade, pois o tensor V4 contém agregados e pins limitados, insuficientes para redistribuir todas as entidades com exatidão. [Censo espacial](../../src/vs_sim/research/spatial_observation.py) · [Avaliação de agregados no diagnóstico anterior](REPRESENTATION_V4.md)

## Validação e reprodução

- Conferimos os hashes de 20 fontes e os hashes em memória de parâmetros, Adam, contadores, RNG e tensores. O monitor HWiNFO e os dois locks ficaram ativos. A execução verificada levou 131,70 s e registrou pico de 58,0 °C. As seeds finais 3001–3010 ficam reservadas. A execução se limita a inferências, replays das trajetórias arquivadas e desdobramentos físicos curtos. [Manifesto JSON](regional-mix-v4-20261204-verified/results.json)
- A primeira execução detectou um hash de cópia divergente. Com `PYTHONHASHSEED=9`, reproduzimos a alteração da ordem de serialização do `frozenset` de tipos reposicionáveis no `deepcopy`. O clone diagnóstico agora compartilha somente esse conjunto imutável e conserva a comparação integral do estado e dos RNGs. O replay verificado com esse seed reproduziu os rótulos, métricas e predições de uma execução de diagnóstico anterior com hashes idênticos. As medições de latência foram independentes. [Clonagem](../../scripts/ppo_behavior_replay.py) · [Teste de regressão](../../tests/test_ppo_regional_mix.py)
- A suíte inicial teve 834 testes aprovados e três skips. Com `PYTHONHASHSEED=9`, os 42 testes dirigidos passaram em 8,07 s e a suíte final teve 845 aprovados e três skips em 190,49 s, com pico de 60,5 °C. Os testes dirigidos cobrem identidade, localização dos vizinhos, periodicidade, preservação de entradas e parâmetros, remoção dos hooks, rótulos defensivos, reposicionamento nos controles e rejeição de artefatos incompatíveis. [Testes](../../tests/test_ppo_regional_mix.py)
- Os JSONs incluem grupos, resultados pareados e benchmarks. O NPZ guarda as probabilidades, logits, valores e tensores das sondagens de fronteira e de deslocamento. [Predições e tensores](regional-mix-v4-20261204-verified/predictions.npz)

No PowerShell, com o HWiNFO atualizando o CSV do projeto e os locks livres, execute a partir do worktree.

```powershell
$Projeto = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $Projeto 'runs/.worktrees/ppo-experiments-v1')
$Python = Join-Path $Projeto '.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$env:PYTHONHASHSEED = '9'
$Destino = "reports/ppo-policy-diagnostics/regional-mix-v4-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& $Python -B -X utf8 -m scripts.diagnose_ppo_regional_mix --project $Projeto --require-thermal --output $Destino
& $Python -B -X utf8 -m pytest -p no:cacheprovider tests/test_ppo_regional_mix.py tests/test_ppo_representation.py `
  tests/test_ppo_behavior.py tests/test_ppo_policy_comparison.py tests/test_obstacle_observation.py
```
