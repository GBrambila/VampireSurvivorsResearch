# Primeiro experimento de aprendizado por reforço

O ciclo offline foi executado de ponta a ponta. O simulador produziu a percepção v2, aplicou ações discretas e recompensas, treinou PPO em CPU e salvou uma política que foi recarregada e reproduzida no visualizador. Nas dez seeds reservadas, a política chegou ao horizonte de 60 s em oito partidas. Ela escolheu **nordeste em todas as 8.792 decisões**. O resultado valida a infraestrutura e caracteriza uma estratégia de direção fixa para o recorte. O desempenho de combate e a transferência para o jogo permanecem questões experimentais.

## Implementação e escopo

| Componente | Implementação |
|---|---|
| Cenário | `config/forest_rl_315s.json` e sua cópia empacotada usam `forest_attributes_315s.json` como base. `config.py` resolve a configuração e permite carregar o cenário resolvido de um checkpoint. |
| Mecânica | `weapon_stats.py` e `progression.py` aceitam o atraso inicial configurado. `sim.py` conserva os vetores do último passo para observação. O movimento, as ondas, o dano, a coleta, a progressão e as demais armas reutilizam as implementações existentes. |
| Percepção | `src/vs_sim/research/{contract,observation,spatial_observation,encoder}.py` produz e codifica o subconjunto v2. Os esquemas e os recortes completos em `tests/fixtures/observation_contract/` são referências offline. |
| Pesquisa | `research/{episode,env,experiment,evaluate,bench,performance,audit}.py` reúne adaptação, recompensas, protocolo de seeds, referências e auditoria. `Episode` reutiliza `SimulationEnv` e o lote nominal de `advance_ticks`. |
| Aprendizado e reprodução | `config/rl_ppo.json`, `research/{train,checkpoint,playback}.py`, `viewer.py` e três configurações novas em `.run/` cobrem treinamento, retomada, avaliação e visualização. |
| Contexto e regressão | `PROJECT_CONTEXT.md` e `AGENTS.md` registram as decisões permanentes. `pyproject.toml` separa a pilha opcional. Os novos testes ficam em `tests/test_observation_v2.py`, `tests/test_rl_*.py` e `tests/test_research_episode.py`. |

O perfil inicia com 120 HP, velocidade de 0,9075 u/s e um único espaço ocupado pela HorizontalSlash, com oito níveis. O conjunto elegível inclui AmountCharm (55) e ArmorCharm (57). Na sessão de 25/11, o tipo 55 acrescentou um golpe nas ativações medidas e o tipo 57 elevou a armadura de 1 para 2. Os níveis restantes seguem as tabelas preexistentes. A lista `eligible_passives` aceita inclusive uma lista vazia. As ofertas continuam sorteadas pelo simulador a partir do catálogo restrito, com os pesos preexistentes. A variedade de ofertas fica abaixo da variedade do jogo. [Modelo de atributos](ATTRIBUTE_MODEL.md) · [Tabelas dos passivos](PASSIVE_LEVELS.json)

Cada decisão mantém uma ação por até quatro ticks de 1/60 s, ou 15 Hz nominais, próximos dos 15,24 Hz de gameplay na captura v2. Morte e término natural em 315 s retornam `terminated`. O horizonte ativo externo retorna `truncated`. A física preserva as ondas de 315 s com horizontes de 60, 120, 180, 300 ou 315 s. Um level-up encerra o lote no tick em que aparece. O adaptador resolve as ofertas pendentes antes da próxima observação, sem consumir tempo ativo, e descarta os ticks restantes do lote. A estratégia padrão prefere a arma inicial quando oferecida e, nos demais casos, escolhe a primeira opção ofertada. A estratégia pode ser trocada por `first` ou por uma função que recebe as ofertas presentes. [Semântica Gymnasium de término e truncamento](https://farama.org/Gymnasium-Terminated-Truncated-Step-API)

| Ação | Direção | Vetor físico do simulador | Vetor do contrato v2 | Teclas usuais |
|---:|---|---|---|---|
| 0 | Repouso | (0, 0) | (0, 0) | Nenhuma |
| 1 | Leste | (1, 0) | (1, 0) | D |
| 2 | Sudeste | (1, 1) | (1, −1) | D + S |
| 3 | Sul | (0, 1) | (0, −1) | S |
| 4 | Sudoeste | (−1, 1) | (−1, −1) | S + A |
| 5 | Oeste | (−1, 0) | (−1, 0) | A |
| 6 | Noroeste | (−1, −1) | (−1, 1) | A + W |
| 7 | Norte | (0, −1) | (0, 1) | W |
| 8 | Nordeste | (1, −1) | (1, 1) | W + D |

O núcleo normaliza as diagonais. A face horizontal e a última direção de movimento persistem durante repouso. A projeção v2 inverte Y para posições, velocidades e deslocamentos sem rotação pela face.

## Revisão mecânica

- **Movimento.** O replay de 3.533 passos reproduziu 59,983866 s. O erro máximo foi 0,000082809 u e o final 0,000082771 u, abaixo do limite de 0,0002 u. A câmera calibrada tem 8,10 × 4,56 u. A mediana do raio de detalhe na captura real foi 4,651079 u. [Procedimento do replay](VALIDATION.md)
- **Fase da arma.** O primeiro `fire` do tipo 3 foi pareado pelo frame de Unity com a soma de `physics.steps × step_delta_s` no replay. Em dez gravações, a janela que contém a emissão inicial ficou entre 1,333319 e 1,366673 s, considerando o início e o fim do passo que a contém. Na sessão v2, a janela foi de 1,349987 a 1,366670 s no frame 625. A mediana de 1,350017 s entre disparos consecutivos do mesmo nível usa o tempo físico da sessão v2. O perfil experimental agenda a primeira emissão em 1,35 s. Melhorias preservam o rearme no primeiro passo retomado, distinto do início da partida. O nível inicial conserva o envelope de 1,47 × 0,22 u e a vida física de 0,216 s da calibração existente.
- **Golpes e escalas.** Os testes da arma e dos atributos cobrem face na emissão, ancoragem, alternância dos golpes adicionais, intervalos e um acerto por alvo por golpe. A captura v2 observou potência configurada 1 no nível inicial e um pedido de dano 1 que levou um alvo de 0,5 para −0,5. A perda efetiva foi 0,5 HP. Potência configurada, Might, dano solicitado, perda efetiva e duração nativa são grandezas distintas. [Geometria e acerto](HORIZONTAL_SLASH.md) · [Calibração dos níveis](ATTRIBUTE_MODEL.md)
- **Contato.** A partida v2 registrou 18 eventos `player_damage` com perda e 18 aliases `enemy_contact_damage`. Usando só o primeiro grupo, mediram-se seis perdas de 4 HP para poder 5, 11 perdas de 9 HP para poder 10 e uma perda letal limitada a 7,60004 HP. A armadura foi 1 nas 3.685 amostras ativas. Sete pares consecutivos da mesma fonte tiveram oito frames de separação (0,1313–0,1343 s monotônicos) e um teve dez. Houve zero frames com múltiplas perdas efetivas. Em todos os impactos, o estado de invulnerabilidade publicado foi falso e o timer bruto foi zero antes e depois. A recarga individual de 0,13333 s e a ausência de janela global no simulador continuam hipóteses. O recorte carece de contatos concorrentes observados para separar as duas hipóteses com segurança.

A análise usa gravações Windows e a DLL 0.18.3 no recorte v2. A build do jogo na captura não está identificada. As referências de 25/11 e as aberturas adicionais usam a instrumentação local da época, com suas próprias versões de esquema. A sessão detalhada v2 é `20261127-072721-5891732be58746519600de0510a9e992-r000001`.

## Percepção e encoder

O objeto segue os esquemas do commit `069ad104fa5cf391951bfc77d827679ec72ea0aa` de `feature/ai-observation-v2`. A referência de integração continua sendo `AI_OBSERVATION_HANDOFF.md` e `contracts/ai-observation-v2.md` no checkout de telemetria. A implementação usa a forma decodificada, com `base.input.kind="synthetic"`, medições de transporte indisponíveis e sentinela 0 para os custos obrigatórios do esquema. A projeção v1 é parcial. Contém jogador, relógio de fase, estado da partida e Whip, com censo e pins na percepção aprimorada v2. Os canais legados sem projeção descrevem cobertura ausente. [Proveniência dos recortes e esquemas](tests/fixtures/observation_contract/README.md)

| Dados | Semântica fornecida |
|---|---|
| Jogador | Posição v2, velocidade instantânea do corpo simulado, face, último movimento, HP, nível e XP cumulativo. `xp_next_raw` é o limiar total do próximo nível. Na captura, os níveis 1 a 11 seguiram `5 × nível²`, com 5, 20 e 45 como primeiros limiares. O saldo exibido no HUD do simulador usa outra escala. |
| Espaço e inimigos | Quatro anéis × oito setores, centrados em N, NE, E, SE, S, SO, O e NO. As divisões angulares ficam a 22,5° dos eixos dos setores. `R0` e `R1` partem de 0,28 e 0,58 da meia altura da câmera, com os tetos do contrato. O raio de detalhe inclui o canto. O quarto anel conserva todo o censo além dele. Os tipos 3 e 53 são chefes pelos registros `boss`. O tipo 1424, visto nas 3.685 amostras ativas reais, está fora do cenário simulado calibrado. A flag interna `special` identifica eventos de geração e fica fora da classificação. |
| Pins e denominadores | Até 32 comuns por padrão, configuráveis até 128, e até 16 chefes em lista própria, sem limite de distância. A ordem é distância e posição na lista de origem. O censo e histograma regionais precedem o corte. Para `N > 512`, leem-se os índices `ceil(k × N / 512) − 1`, sem reposição de posições inválidas. A enumeração do simulador segue a lista de inimigos do motor, enquanto a origem real inclui o pool nativo. A distribuição acima de 512 carece de amostra real. |
| Velocidade dos inimigos | O produtor usa o vetor desejado do último passo. As 20 observações de inimigos tipo 2 a menos de 0,24 u na amostra ativa tinham norma 0,35574 u/s. Isso favorece o vetor de perseguição nominal em situações próximas de contato, nas quais a velocidade aplicada do simulador também inclui separação. O getter nativo é instantâneo e sua fase física exata permanece indeterminada. O ponto de substituição fica em `_enemy_velocity`. |
| Gemas e objetos | O censo agrega gemas inclusive distantes, com valor de XP e denominador próprio. Até 24 vizinhas elegíveis e a gema de maior XP elegível, se distinta. Baús, mercador, outros pickups, quebráveis e obstáculos são marcados como indisponíveis. |
| Atributos e armas | Enum 3 para Whip, nível, potência, área, quantidade, velocidade configurada e intervalo na escala nativa em ms. O cooldown nativo de configuração tem leitura confirmada nos níveis 1–4 e a duração nativa em 1–6. Os demais casos são nulos. Magnet e movimento só publicam as conversões brutas confirmadas para as bases 30 e 1, respectivamente. O timer é derivado do agendamento atual em segundos de jogo. Com prazo positivo aparece em v2. A leitura explícita de fim em zero pode ser representada na base v1, e prazo indisponível permanece nulo. A geometria v1/v2 é uma estimativa potencial até o nível 6. `active_hitboxes` é nulo. |

O encoder v1 funciona com o JSON do simulador ou da gravação, sem depender de objetos do motor. O vetor padrão tem **5.816 elementos `float32`**, com `Box[-1,1]` e ordem de grupos conforme a tabela. A parte esquerda de cada linha guarda valores, seguida das máscaras escalares na mesma ordem e de um indicador de presença no último campo. Em regiões esparsas, uma célula omitida pode conter zero observado com máscara válida quando a varredura estiver completa. Consultas parciais mantêm os denominadores e as flags de cobertura.

| Grupo | Forma padrão | Campos |
|---|---:|---|
| Global | 1 × 127 | Fase em segundos, HP/nível/XP, face/vetores, dimensões da câmera e do corpo, raios, modificadores e cobertura |
| Inimigos comuns | 32 × 53 | Posição relativa, distância, câmera, velocidade, HP, poder bruto, corpo, chefe e tipo categórico |
| Inimigos prioritários | 16 × 53 | Mesmos campos, com orçamento separado |
| Regiões | 32 × 91 | Contagens, distância, histograma de nove faixas de HP e momentos com seus denominadores |
| Gemas | 25 × 7 | X, Y e valor de XP |
| Whip | 1 × 21 | Nível, atributos configurados, timer e quantidade fora da estimativa |
| Geometria potencial | 3 × 9 | Centro e dimensões de cada retângulo |
| Passivos | 2 × 5 | Presença e nível para os tipos 55 e 57 |

O manifesto de cada checkpoint guarda nomes, ordem, offsets, shapes e escalas por campo. A transformação é `x / (|x| + escala)`, com identidade limitada a [−1, 1] para flags, face e direção. Exemplos de escala são 120 para HP do jogador, 4,65 u para distâncias, 1 u/s para velocidade e 1,35 s para o timer. Valores não finitos ou indisponíveis têm máscara zero. A normalização é fixa e independente da rodada. A posição absoluta fica disponível no objeto e fora do vetor. Também ficam fora do vetor seed, RNG, agenda de spawns, IDs diagnósticos, filas, cooldown de contato, hitboxes ativas, relógios civis, transporte e origem sintética/real.

O teste de paridade reproduziu a arma, as gemas, o pin comum e os campos equiparáveis do jogador da sequência 280. As 4.237 linhas da captura, incluindo 3.685 em gameplay, passaram pela validação dos esquemas v2 e v1 e pelo encoder sem valores não finitos. As amostras sintéticas dos testes também passaram pelos esquemas. O hash dos vetores concatenados, `827ddfc7973c0c0ee065457547c29d4fdd288da051f969e201533d0fc37f7636`, permaneceu idêntico após otimizar o preenchimento de regiões vazias. A paridade publicada abrange os campos implementados e seus recortes de evidência. As fronteiras seguem as mesmas regras nos dois produtores, com a precisão de ponto flutuante de cada motor.

## Resultados do experimento

A recompensa é `0,10 × Δsegundos ativos + 0,20 × ΔXP bruto coletado − 2,0 × I(morte)`. Uma gema de 1 XP vale dois segundos ativos. Os 5 XP do primeiro nível correspondem a 10 segundos e a penalidade de morte equivale a 20 segundos. O XP é a diferença do contador de coleta e independe do limiar ou do saldo do nível. O HP perdido usa as perdas efetivas por evento de contato e fica nas métricas, assim como abates e seleções. A sobrevivência, a progressão e a penalidade podem ser ajustadas separadamente no JSON.

PPO foi escolhido para verificar o ciclo com uma política categórica de nove ações, um MLP pequeno e armazenamento de 512 amostras por rollout. DQN também atende ao espaço discreto e pode reutilizar experiência em treinos posteriores. Neste layout, um vetor ocupa 23.264 bytes e 30.000 pares `obs/next_obs` ocupariam cerca de 1,30 GiB antes dos demais campos em um replay sem otimizações. O PPO foi suficiente para testar a operação em CPU com uma thread do PyTorch. As duas abordagens sem memória são limitadas em presença de oclusão e cobertura parcial. A arquitetura atual usa duas camadas de 64 unidades no ator e no crítico. A inferência determinística escolhe a ação de maior probabilidade. [PPO no Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html) · [DQN no Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/dqn.html)

| Execução | Resultado |
|---|---|
| Seeds | Política inicializada com 7123. Treino usa o intervalo 1000–1999 em ordem. Desenvolvimento usa 2001–2005. Avaliação usa 3001–3010. Os conjuntos foram fixados antes da avaliação. |
| Smoke | 128 transições, dois rollouts de 64 e pesos alterados. A repetição produziu o mesmo SHA-256 dos pesos. Uma retomada acrescentou 64 transições, preservou os pesos iniciais do checkpoint e terminou em 192. A avaliação recarregou ambos. |
| Treino | 12.288 transições, 24 rollouts, minibatches de 128, quatro épocas por rollout, taxa de 0,0003, `gamma=0.995`, GAE 0,95 e coeficiente de entropia 0,01. |
| Execução em CPU | 37,89 s de parede, 324,34 transições/s e 4,46 s de otimização. Pico residente de 356,3 MiB. O tempo de parede cobre `learn` e os checkpoints intermediários. O orçamento configurado de 900 s limita a coleta de transições. |
| Artefatos | Checkpoints de 4.096, 8.192 e 12.288 transições. A retomada carrega pesos, otimizador, contador e próximo índice de seed. Reinicia um episódio e um rollout, com nova inicialização dos RNGs da biblioteca. |

Avaliação pareada no horizonte de 60 s. Os valores em `±` são desvios-padrão populacionais. O tempo de execução é a soma dos dez episódios por política.

| Política | Sobrevivência média ± DP (s) | Mediana (s) | Horizonte | XP médio | Abates médios | Nível médio | HP final médio | Retorno médio | Parede (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Repouso | 10,84 ± 1,38 | 10,28 | 0/10 | 2,7 | 5,9 | 1,1 | 0,0 | −0,38 | 2,92 |
| Aleatória | 11,41 ± 1,44 | 11,36 | 0/10 | 3,4 | 7,4 | 1,5 | 0,0 | −0,18 | 3,02 |
| Circular discreta | 34,47 ± 11,99 | 32,38 | 1/10 | 7,4 | 21,6 | 1,8 | 1,6 | 3,13 | 8,94 |
| PPO | 58,57 ± 3,03 | 60,00 | 8/10 | 6,4 | 11,5 | 1,8 | 37,2 | 6,74 | 14,59 |

O resultado é de um treino, uma inicialização neural e dez seeds de avaliação. A política fixa tirou proveito do movimento livre no horizonte curto. O menor número de abates e a direção fixa deixam sem evidência o uso adaptativo da percepção. Na próxima etapa, vale comparar as oito direções fixas como referências, avaliar ablações de recompensa em seeds de desenvolvimento e repetir o treino com outras inicializações. A coleta prioritária para transferência é de contatos simultâneos e trajetórias com uma única arma, incluindo o comportamento do chefe 1424 e a fase de amostragem do getter de velocidade.

## Desempenho headless

Medições no Windows NT 10.0.26200, Ryzen 5 5600 e Python 3.12.6. O passo é 1/60 s em todas as linhas. A carga controlada usa 1.000.000.000 HP em memória e serve somente para medir custo com as seis ondas. A seed 2001 chegou a 315 s com pico de 148 inimigos e 303 spawns especiais. A tabela separa o pico residente total do processo dos 11,36 MiB reservados no buffer de vetores do benchmark. Duas instâncias foram intercaladas no mesmo processo.

| Carga | Seeds | Ticks | Decisões | Simulado (s) | Parede (s) | Ticks/s | Decisões/s | Fator | Pico (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Controlada, mecânica e métricas | 2001 | 18.900 | 4.729 | 315,00 | 9,41 | 2.009 | 503 | 33,49× | 44,6 |
| Controlada, encoder original | 2001 | 18.900 | 4.729 | 315,00 | 20,52 | 921 | 231 | 15,35× | 57,0 |
| Controlada, encoder otimizado | 2001 | 18.900 | 4.729 | 315,00 | 18,72 | 1.010 | 253 | 16,83× | 57,1 |
| Controlada, otimizada, com log por decisão | 2001 | 18.900 | 4.729 | 315,00 | 18,78 | 1.007 | 252 | 16,78× | 57,1 |
| Duas instâncias controladas | 2001–2002 | 37.800 | 9.458 | 630,00 | 38,67 | 978 | 245 | 16,29× | 58,1 |
| HP normal, horizonte 60 s | 2001–2003 | 7.106 | 1.780 | 118,43 | 2,45 | 2.898 | 726 | 48,31× | 56,0 |

Na carga controlada otimizada, o tempo foi 9,68 s de simulação e métricas, 3,93 s de observação estruturada, 5,04 s de encoder e 0,026 s de cópia de vetor no buffer. O profiler da implementação original registrou 19,22 s acumulados em separação de inimigos, 0,52 s em `HorizontalSlash.advance` e 11,26 s em agregação e seleção de pins. Tempos sob profiler incluem a sobrecarga de instrumentação. No smoke perfilado, `RolloutBuffer.add` usou 0,009 s para 128 amostras. O log opcional escreveu 1.223.825 bytes e usou 0,093 s na etapa medida. Por padrão, o treinamento emite resumos por episódio e checkpoints periódicos.

| Inimigos ativos ao fim da decisão | Decisões | Simulação (µs/decisão) | Estruturada (µs/decisão) | Encoder (µs/decisão) |
|---|---:|---:|---:|---:|
| 0–31 | 1.451 | 866 | 416 | 712 |
| 32–63 | 2.646 | 1.996 | 939 | 1.209 |
| 64–127 | 600 | 4.833 | 1.324 | 1.269 |
| 128+ | 32 | 7.450 | 1.495 | 1.360 |

O pipeline controlado de percepção fica na faixa histórica de aproximadamente 13–23,7×. O benchmark anterior de 315 s com HorizontalSlash, por exemplo, registrou 22,78× na seed 1. A medição atual de mecânica isolada usa seed, catálogo de ofertas e política próprios, o que limita a comparação direta. Como regressão separada, o benchmark legado padrão executou 41.267 ticks e 687,783 s simulados em 1,369 s. A carga com HP normal desta etapa atingiu apenas a primeira onda. [Medições históricas](MULTIWEAPON_BENCHMARK.json)

## Operação

No PowerShell, use a raiz do projeto e o Python da `.venv`. As versões verificadas foram Python 3.12.6, NumPy 2.2.6, Gymnasium 1.2.3, PyTorch 2.7.1+cpu, Stable-Baselines3 2.7.1, jsonschema 4.25.1, Pygame 2.6.1 e pytest 8.4.2.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
& $py -m pip install -e '.[dev,rl]'
& $py -m pip check
& $py -B -m pytest -p no:cacheprovider

# Simulador manual padrão e perfil experimental manual
& $py -m vs_sim.viewer
& $py -m vs_sim.viewer --config config/forest_rl_315s.json --seed 3001

# Treino, retomada, avaliação e reprodução do checkpoint entregue
& $py -m vs_sim.research.train --config config/forest_rl_315s.json --experiment config/rl_ppo.json --output runs/rl-novo
$checkpoint = 'runs/rl-initial/checkpoints/step-00012288'
& $py -m vs_sim.research.train --resume $checkpoint --transitions 4096 --output runs/rl-retomada
& $py -m vs_sim.research.evaluate --checkpoint $checkpoint --split evaluation --output reports/rl-reavaliacao.json
& $py -m vs_sim.viewer --checkpoint $checkpoint --seed 3001 --playback-speed 1

# Baselines de desenvolvimento e benchmark até a última onda
& $py -m vs_sim.research.evaluate --config config/forest_rl_315s.json --experiment config/rl_ppo.json --split development
& $py -m vs_sim.research.bench --config config/forest_rl_315s.json --experiment config/rl_ppo.json --horizon 315 --controlled
```

Use `--smoke` para dois rollouts curtos. `--transitions` aceita múltiplos do rollout. `--horizon 120` ajusta um novo treino ou uma avaliação. Em retomadas, o cenário e o horizonte vêm do manifesto. A reprodução conserva o horizonte do checkpoint e oferece Espaço para pausar, +/− para velocidade, R para reiniciar na mesma seed e Esc para sair. O HUD inclui ação, tempo, HP, nível, XP, equipamentos, melhorias e retorno.

No PyCharm, selecione `.venv\Scripts\python.exe` como interpretador do projeto e use **Treinar PPO**, **Avaliar PPO** ou **Ver política PPO**. A configuração **Simulador** continua sendo a entrada manual do usuário. **Treinar PPO** grava em `runs/rl-pycharm`. As outras duas abrem o checkpoint inicial entregue. Para avaliar um novo treino, troque o parâmetro `--checkpoint` pelo diretório desejado. A validação da interface foi feita com SDL dummy, incluindo pausa, velocidade, reinício e comparação da seed 3001 com a avaliação headless.

O checkpoint inicial completo fica em `runs/rl-initial/checkpoints/step-00012288/`, com `model.zip` e `manifest.json`. Os intermediários são `step-00004096` e `step-00008192`. As métricas estão em `runs/rl-initial/training.json`, `reports/rl-evaluation.json`, `reports/rl-evaluation-actions.json`, `reports/rl-baselines-dev.json` e `reports/rl-bench-optimized-315.json`. Os diretórios `runs/` e `reports/` contêm artefatos locais ignorados pelo Git. Use checkpoints locais confiáveis no formato da biblioteca.

Para reprocessar a evidência a partir dos arquivos locais, use `vs_sim.research.audit`. Os prefixos das nove aberturas adicionais são `20261126-{163711,165931,174428,175059,193147,221140}` e `20261127-{003918,045451,053136}`, todos com sufixo `-r000001`. Cada pasta adicional pode ser passada em um argumento `--opening-run`.

```powershell
$telemetry = 'C:\Projetos\jev-vampire-survivor-main\jev-vampire-survivor-main'
$recordings = 'C:\Program Files (x86)\Steam\steamapps\common\Vampire Survivors\BepInEx\recordings'
$reference = Join-Path $recordings '20261127-072721-5891732be58746519600de0510a9e992-r000001'
& $py -m vs_sim.research.audit --run $reference --observations "$telemetry\recordings\observation-validation-v2-live-20261127T042711.jsonl" --schemas tests/fixtures/observation_contract
& $py -m vs_sim.validation movement tests/fixtures/movement_reference_60s.csv
```

## Git e validação

Trabalho na branch `research/rl-observation-v2`, aberta em `e1fd1e5`. A tag `baseline-stage-5.1` continua em `b0dfa32`. A mudança preexistente `.run/Simulador.run.xml` permanece staged, com o blob original, fora dos commits do experimento. Todos os commits são locais. A suíte final passou com 476 testes e a inicial com 424. A trilha de verificação inclui rejeição de ações inválidas, equivalência do replay, determinismo entre instâncias, censo acima de 512, paridade das máscaras, teste de espaços do Gymnasium, treinamento e retomada de checkpoint. O import isolado do núcleo e do visualizador passou sem carregar as dependências opcionais.

Os commits intermediários são `2b98f9b` (perfil e contexto), `fcbc514` (fase do primeiro golpe), `71467d1` (Observação v2), `108cc82` (encoder), `7bfdb13` (ambiente), `b9f5dac` (referências e benchmark), `dc08ef5` (treinamento e checkpoints), `86ea8b8` (otimização), `6a721be` (auditoria) e `d22d8a9` (reprodução), seguidos do relatório.
