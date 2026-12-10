# Braço E do fresh training

`E-v2g-xp050-gamma999` completa o fatorial da V2-G. O perfil muda apenas `ppo.gamma` em relação a C e apenas `environment.reward.raw_xp` em relação a D. [Perfil E](../../config/rl_ppo_fresh_v2g_xp050_gamma999.json) · [Perfil C](../../config/rl_ppo_fresh_v2g_xp050.json) · [Perfil D](../../config/rl_ppo_fresh_v2g_xp10_gamma999.json).

| XP bruto | Gamma 0,995 | Gamma 0,999 |
|---:|---|---|
| 10 | B | D |
| 0,5 | C | E |

Os quatro braços usam seed PPO 7123, cenário `forest_rl_315s.json`, horizonte de 315 s, observação V2-G e upgrade `prefer_slash`. O perfil usa oito processos com `spawn`, 64 passos por ambiente, rollout agregado de 512, batch de 128 e quatro épocas. Preserva quatro ticks por ação, taxa de aprendizado 0,0001, GAE 0,95, coeficiente de entropia 0,01, clip 0,2, sobrevivência 0,1/s e penalidade de morte 2. As seeds de treino ficam em 1000–1999 e as de desenvolvimento em 2001–2005. A avaliação periódica ocorre a cada 120 s de treino e nos marcos acumulados abaixo.

| Marco nominal | Transições |
|---:|---:|
| 100 mil | 99.840 |
| 250 mil | 249.856 |
| 500 mil | 499.712 |
| 1 milhão | 999.936 |
| 2 milhões | 1.999.872 |
| 3 milhões | 2.999.808 |

## Execução e retomada

Execute manualmente na raiz do simulador. O comando seleciona exclusivamente E, usa `runs/rl-fresh-training/E-v2g-xp050-gamma999` e grava logs em `runs/rl-fresh-training/logs/E-v2g-xp050-gamma999/`. A fila substitui o orçamento declarativo comum de 999.936 pelo alvo efetivo de **2.999.808** na primeira execução. Ela inicia com pesos novos e valida o último checkpoint publicado para calcular o orçamento restante nas retomadas. A fila padrão continua com A, B e C.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m scripts.fresh_training_queue --arm E --until 3000000 --plan
& $py -B -m scripts.fresh_training_queue --arm E --until 3000000
```

O launcher existente aceita `-Arm E -Until 3000000`. Se o monitor registrar `failed`, examine o log e use `--arm E --until 3000000 --recover-failed --plan` para validar a recuperação. Retire `--plan` quando quiser retomar. E usa as mesmas travas, checagens de Adam e cursores, publicação atômica e retentativas limitadas do Windows em `checkpoint.py`. O monitor térmico opcional conserva a leitura a cada 5 s, com aviso único para leitura indisponível e os limites preventivos existentes. [Fila](../../scripts/fresh_training_queue.py) · [Launcher](../../scripts/run_fresh_training.ps1) · [Publicação de checkpoints](../../src/vs_sim/research/checkpoint.py).

Para medir o fatorial, compare as mesmas transições e seeds. A diferença `E − C` estima o contraste de gamma com XP 0,5 e `E − D` o contraste de XP com gamma 0,999. As medidas físicas permitem comparar braços com escalas de recompensa distintas. As seeds 3001–3010 continuam reservadas.

## Validação de E

- A validação dirigida passou com **41 testes em 8,41 s**. O planejamento pela CLI e por PowerShell confirmou 2.999.808 transições e a seleção exclusiva de E.
- O smoke isolado partiu de zero, publicou 512 transições e retomou até 1.024. As sessões levaram 40,32 s e 37,97 s de parede, incluindo inicialização e avaliações. O PPO e o buffer de rollout usaram gamma 0,999 nas duas sessões. O Adam tinha 16 atualizações aos 512 passos e 32 aos 1.024. O relatório registra pesos finitos e atualizados, checkpoints carregáveis e o motivo `transition_budget` em ambas as sessões.
- O SHA-256 dos pesos iniciais de E foi idêntico ao dos checkpoints originais `step-00000000` de B, C e D. O Adam começou vazio e as 512 conexões dos novos canais tinham pesos diferentes de zero. A execução de 3M permanece para início manual. O CSV do sensor estava desatualizado durante a validação. [Verificação do smoke](../../reports/rl-fresh-arm-e/SMOKE.json).

## Diagnóstico de C

Os manifests de C preservavam as cinco avaliações determinísticas de desenvolvimento por checkpoint. As métricas de trajetória exigiam dados mais detalhados, ausentes nesses registros. A coleta independente usa best `step-02434560` e latest `step-02999808`, nas seeds 2101–2120 e nos mesmos modos de inferência dos diagnósticos anteriores. Cada modo estocástico inicializa o gerador de ações com a seed da partida. As sondas rodam junto da avaliação, permitindo recomputar os agregados a partir dos arquivos compactados de cada lote. [Script de coleta](../../scripts/diagnose_fresh_kiting.py) · [Agregação](../../scripts/summarize_fresh_kiting.py).

```powershell
& $py -B -m scripts.diagnose_fresh_kiting --arm C --output reports/rl-fresh-arm-e/kiting-c --jobs 2
```

Para repetir, escolha um diretório de saída novo. A contagem de XP e de HP perdido usa os subpassos físicos de cada onda. Eficiência é a perda efetiva de HP inimigo por golpe emitido e a fração de golpes com acerto. Acertos tardios são atribuídos ao movimento e à onda da emissão do golpe pelo ID do ataque.

A aproximação e o afastamento usam o cosseno da direção da ação para o inimigo de menor folga, com centro a até 1 u, nos limiares de +0,5 e −0,5. O movimento transversal fica entre esses limiares. A aproximação de gemas usa o mesmo cosseno e a gema mais próxima a até 0,35 u. As faixas de folga pré-decisão até 0,05 u, até 0,15 u e acima de 0,15 u permitem comparar exposição com dano efetivamente realizado na decisão. Uma região densa tem pelo menos dez inimigos em 1 u. O tempo denso soma os ticks representados por cada observação e preserva a duração dos intervalos contínuos.

Janelas de aproximadamente 1 s com pelo menos três inimigos em comum medem raio RMS do grupo e deslocamento angular do jogador em torno do centro inicial. A contagem de arcos de pelo menos 30° com mudança radial de até 0,2 u descreve a trajetória. A revisita exige retorno a uma célula de 1 u depois de pelo menos 1 s. A coleta de gemas deixadas nessa célula é aferida pelo mesmo ID, na entrada ou até 1 s depois, enquanto o jogador permanece na célula.

### Resultados independentes

A coleta completou **80 partidas em 279,85 s** com dois processos. A consolidação levou 0,09 s, e os oito lotes compactados ocupam cerca de 446 KiB. As médias de sobrevivência foram 99,27 s e 77,35 s no best, e 98,15 s e 76,31 s no latest, em ordem determinística e estocástica. Em desenvolvimento determinístico, nas cinco seeds originais, as médias arquivadas eram 114,35 s para best e 75,97 s para latest. [Resultados, tempos, condições e hashes](../../reports/rl-fresh-arm-e/kiting-c/summary.json).

As taxas de XP e HP por minuto usam a exposição acumulada em cada onda. Aproximação e afastamento são frações do tempo com inimigo local. A coluna densa usa o tempo ativo de toda a onda.

| Checkpoint e modo | Onda | Chegadas | XP | XP/min | XP/HP perdido | HP perdido/min | Aproximação / afastamento | Tempo denso |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Best determinístico | 1 | 20/20 | 1.367 | 68,68 | 0,81 | 84,40 | 14,6% / 35,5% | 0,24% |
| Best determinístico | 2 | 18/20 | 717 | 65,39 | 1,44 | 45,51 | 15,2% / 41,3% | 4,11% |
| Best estocástico | 1 | 20/20 | 1.248 | 70,14 | 0,62 | 112,62 | 16,4% / 36,9% | 0,41% |
| Best estocástico | 2 | 10/20 | 343 | 55,63 | 1,31 | 42,49 | 15,3% / 44,2% | 3,81% |
| Latest determinístico | 1 | 20/20 | 1.365 | 71,21 | 0,86 | 82,63 | 11,4% / 30,5% | 0,37% |
| Latest determinístico | 2 | 16/20 | 983 | 81,14 | 1,71 | 47,46 | 12,9% / 40,1% | 7,68% |
| Latest estocástico | 1 | 20/20 | 1.273 | 69,85 | 0,66 | 106,45 | 12,9% / 35,2% | 0,68% |
| Latest estocástico | 2 | 13/20 | 524 | 74,25 | 1,23 | 60,51 | 11,8% / 43,5% | 10,55% |

O afastamento aumentou entre 5,8 e 9,7 pontos percentuais nos quatro grupos. A aproximação de inimigos variou entre −1,1 e +1,5 pp. O XP por minuto caiu no best e subiu no latest. O XP por HP perdido aumentou nas quatro comparações. Na onda 2, os intervalos densos duraram em média de 0,54 a 1,04 s por grupo, ante 0,36 a 0,62 s na onda 1. A segunda onda agrega apenas quem chegou até ela, com desgaste e tempo de exposição diferentes.

**Coleta em risco.** Entre as aproximações de gemas com folga de até 0,15 u, houve perda de HP na decisão em 302/2.285 casos na primeira onda e 84/685 na segunda. Essas aproximações renderam 710 e 310 XP. Acima de 0,15 u, houve 10.699 e 4.260 aproximações, com zero perdas de HP observadas nessas decisões e 3.283 e 1.625 XP coletados. Os totais agrupam checkpoints e modos. A folga descreve a situação antes da ação, e o XP e a perda de HP descrevem seu resultado imediato.

**Eficiência ofensiva.** Perda efetiva de HP dos inimigos por golpe emitido, na ordem aproximação, afastamento e movimento transversal.

| Checkpoint e modo | Onda 1 | Onda 2 |
|---|---:|---:|
| Best determinístico | 0,47 / 0,49 / 0,51 | 0,55 / 0,46 / 0,51 |
| Best estocástico | 0,51 / 0,46 / 0,54 | 0,41 / 0,39 / 0,37 |
| Latest determinístico | 0,43 / 0,46 / 0,49 | 0,58 / 0,54 / 0,71 |
| Latest estocástico | 0,56 / 0,50 / 0,46 | 0,49 / 0,52 / 0,71 |

O latest teve maior dano por golpe em movimento transversal na segunda onda, com 423 golpes no determinístico e 244 no estocástico. As comparações entre classes incluem variação de ameaça, alvo e estado da arma. Contagens e frações de golpes com acerto estão nos resultados estruturados. [Eficiência, densidade e coleta por onda](../../reports/rl-fresh-arm-e/kiting-c/summary.json).

**Agrupamento, contorno e retorno.** O raio RMS dos mesmos inimigos diminuiu em média 0,173 u na primeira onda e 0,146 u na segunda. Houve arcos com a condição geométrica descrita em 182/1.227 e 89/778 janelas. Entre as revisitas nas quais havia uma gema deixada anteriormente, 175/379 e 55/140 recuperaram pelo menos um desses mesmos IDs. Esses registros mostram grupos se fechando, deslocamentos angulares e retornos seguidos de coleta. A perseguição natural dos inimigos também contribui para o fechamento dos grupos. [Janelas e eventos nos oito lotes](../../reports/rl-fresh-arm-e/kiting-c).

**Associação com a transição.** Comparando 45–60 s com 60–75 s dentro das mesmas partidas, o afastamento aumentou 2,3 e 9,2 pp no best e 6,2 e 4,8 pp no latest, em ordem determinística e estocástica. As amostras pareadas foram de 17, 9, 16 e 13 partidas com pelo menos 1 s de ameaça local nas duas janelas. Padronizando cada fator separadamente pela exposição em faixas comuns, o aumento ficou entre 5,6 e 7,7 pp por HP e 5,8 e 9,4 pp por densidade. Para espécie, raio e nível do Whip, as faixas compartilhadas representaram aproximadamente 20–28%, 31–34% e 14–24% do tempo com ameaça local na onda 2. A associação mais consistente é com a transição de onda. Os dados têm suporte limitado para separar tempo, composição e progressão ofensiva, que mudam juntos. [Estratos e cobertura](../../reports/rl-fresh-arm-e/kiting-c/summary.json).

Os hashes dos pesos e do Adam permaneceram iguais antes e depois da inferência. A verificação final conferiu 28 arquivos históricos únicos de A a D, incluindo os checkpoints best/latest e os registros da fila. As seeds finais ficaram reservadas.
