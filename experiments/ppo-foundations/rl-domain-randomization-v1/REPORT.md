# Domain Randomization V1

O braço F está preparado para iniciar do zero com V2-G e oito ambientes. A escolha do controle B, C, D ou E define XP e gamma. Durante a implementação, E continuou treinando no checkout principal e o código foi desenvolvido no worktree `runs/.worktrees/domain-randomization-v1`.

## Configuração efetiva

`config/rl_domain_randomization_v1.json` define o protocolo de sorteio v1 e a seed dedicada `41280927`. A cada reset, há 50% de probabilidade de usar velocidade e raio exatamente iguais a 1,0. Nos episódios variados, cada multiplicador é sorteado separadamente de uma uniforme contínua em [0,80, 1,20]. A mesma dupla dura todo o episódio e se aplica globalmente aos inimigos.

F herda o cenário, as seeds, a observação de 6.200 campos, Antonio, HorizontalSlash, `prefer_slash`, a recompensa e todos os parâmetros PPO do controle. A fila confere o perfil com o manifesto do checkpoint inicial publicado do controle. A rede é inicializada novamente pela seed 7123. A fila preserva o rollout agregado de 512 (64 por worker), minibatch 128, quatro épocas e o horizonte de 315 segundos. O teto nominal de 3M corresponde a 2.999.808 transições. As avaliações de desenvolvimento continuam na física original com seeds 2001–2005 nos marcos existentes e a cada 120 segundos ativos de treino.

| Controle disponível | XP bruto | Gamma |
| --- | ---: | ---: |
| B | 10 | 0,995 |
| C | 0,5 | 0,995 |
| D | 10 | 0,999 |
| E | 0,5 | 0,999 |

## Integração física e observacional

- O reset parte do perfil base e deriva apenas velocidade, raio e limite superior do raio de cada espécie. O modo original usa a própria configuração base. HP, dano, XP, ondas, limites de população, atributos e equipamentos do jogador, agenda de spawn, formações e regras de remoção continuam definidos pelo perfil. Contagens efetivas ao longo da partida podem mudar em consequência de combate, movimento e remoção.
- Perseguição, movimento linear, contato, grade de separação e colisões dos ataques consomem as propriedades das entidades. O spawn periférico usa a folga que já existia para acomodar o raio efetivo fora da câmera. Isso desloca a distribuição de alguns centros de nascimento dentro das mesmas faixas. A separação e a movimentação podem trazer um círculo para perto da câmera já no primeiro tick.
- As formações especiais mantêm centros de nascimento, contagens, rumo e tempo de vida. A distância percorrida pelo enxame antes da expiração varia com a velocidade. O cerco e os enxames podem nascer com interseções transitórias pelo espaçamento fixo. Na seed 24, ao isolar o enxame de 125 s e o cerco de 300 s, a penetração máxima do pior par no nascer chegou a 0,249 u e 0,093 u, respectivamente, com raio 120%. Após um tick, os maiores valores da sondagem foram 0,166 u e 0,108 u. Após 30 ticks, ficaram abaixo de 0,005 u em todas as combinações testadas. O cenário original também exibe interseções nessas formações.
- A percepção individual publica raio e velocidade desejada já variados. As regiões usam a mesma velocidade e a área circular efetiva. A V2-G deriva folga assinada, velocidade relativa e aproximação radial pelas fórmulas existentes. A normalização continua monotônica com `x/(abs(x)+escala)` para esses canais. Antes da primeira atualização da entidade, os campos dependentes de velocidade continuam indisponíveis e mascarados. A velocidade aplicada sofre ainda a influência da separação. Os campos do contrato e do encoder são os mesmos da V2-G.
- O marcador de domínio, a identificação do episódio e as escalas globais ficam nos metadados. O viewer usa por padrão a física original e permite inspeção de uma condição fixa com `--enemy-physics VELOCIDADE RAIO`. A representação do JEV segue seu contrato atual.

## Reprodutibilidade e armazenamento

O fluxo de sorteios deriva de SHA-256 sobre versão, seed do protocolo, seed de cenário, origem da partição de seeds, worker e cursor local de reset. O cursor avança a cada episódio, inclusive quando a partição reutiliza uma seed de cenário. O RNG do motor e o RNG de progressão permanecem independentes. O checkpoint publica os cursores usados pelo PPO, o último sorteio de cada worker e as contagens cumulativas. O leitor valida os totais e reproduz os sorteios registrados a partir de suas identidades.

Os totais de episódios iniciados, episódios concluídos e transições são separados por condição em `training_execution.domain_randomization`, no manifesto, no relatório de sessão e no monitor. As avaliações de desenvolvimento também publicam essa leitura de coleta em `development.jsonl`. O log de console identifica o episódio e suas escalas no encerramento, e o relatório da sessão guarda os valores completos. O auto-reset pode deixar episódios iniciados com zero transições no instante da publicação.

A retomada carrega pesos, Adam, contadores e partições do último checkpoint publicado. Cada worker inicia um episódio novo no próximo cursor, conforme o protocolo existente. Episódios em curso e transições posteriores ao checkpoint ficam fora desse estado. A fila usa a publicação atômica e as retentativas Windows já existentes.

## Validação local

| Verificação | Resultado |
| --- | --- |
| Regressões de simulação, relógio, cenário, percepção, fila, publicação e viewer | 100 aprovadas em 25,20 s após as alterações. Recorte inicial de 79 aprovado em 25,72 s. |
| Testes específicos de domínio e smoke | 19 aprovados em 32,54 s. Após ajustar o retorno explícito à física original no reset sem opções, os 18 testes leves passaram em 5,38 s. |
| Equivalência com `40b89ff` | Mesmos hashes de transições, snapshots, observações e estados dos RNGs por decisão. Seeds 1000, 1001 e 1099 até 20 s com domínio desativado e com 1,0/1,0. |
| Sorteios na mesma seed de cenário | 2.097 originais de 4.096. Nos 1.999 variados, correlação velocidade–raio −0,0107. Os limites exatos foram forçados em testes. |
| Inicialização, publicação e retomada | Pesos iniciais idênticos aos checkpoints iniciais de B–E. Oito subprocessos. Publicações em 0, 512 e 1.024. Adam vazio no zero e contadores 16 e 32 após os dois rollouts. |
| Contabilização no smoke | 34 episódios originais e 46 variados iniciados, dos quais 29 e 35 concluídos. 455 transições originais e 569 variadas. Cada worker retomou no cursor esperado. |
| Diagnóstico com colisão | Sondagem sintética curta com raio 120% e velocidade 80% reproduziu a ação escolhida e validou as nove alternativas no estado capturado. |

Os testes de trajetória incluem dano e abates. Os testes físicos cobrem spawns, limites inferiores e superiores, colisão de contato, separação, interseção do Whip, normalização e máscaras em comuns e prioritários. O smoke usou horizonte reduzido a 1 s e duas sessões de um rollout, em diretório de validação. A leitura térmica local estava desatualizada e o monitor existente emitiu o aviso previsto. A suíte integral, a bateria de generalização e os benchmarks longos ficaram para depois de E.

`validation.json` registra pesos, Adam, contagens, custo do smoke e as medidas de sobreposição. `trajectory-equivalence.json` registra as assinaturas da comparação com o checkout principal. `evaluation-plan.json` contém o painel congelado.

## Execução manual no worktree

Execute na raiz do checkout principal para encontrar o worktree e reutilizar o interpretador, o bloqueio da fila e o CSV térmico existentes.

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$project = (Get-Location).Path
$worktree = Join-Path $project 'runs\.worktrees\domain-randomization-v1'
$py = Join-Path $project '.venv\Scripts\python.exe'
$arms = Join-Path $project 'runs\rl-fresh-training'
$reports = Join-Path $project 'reports\rl-domain-randomization-v1'
$hwinfo = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
$env:PYTHONPATH = Join-Path $worktree 'src'
Set-Location $worktree
$control = Read-Host 'Controle escolhido depois da análise de E (B, C, D ou E)'
$queueArgs = @('--arm','F','--control',$control,'--until','3000000','--root',$arms,'--hwinfo-csv',$hwinfo)
& $py -B -m scripts.fresh_training_queue @queueArgs --plan
```

Após E encerrar e o controle ser definido, execute a fila exclusiva com os mesmos parâmetros para iniciar ou retomar F.

```powershell
& $py -B -m scripts.fresh_training_queue @queueArgs
```

Em caso de status `failed`, confira primeiro o log e o checkpoint publicado. Use `--recover-failed --plan` para validar e `--recover-failed` para executar a recuperação.

```powershell
$run = Join-Path $arms 'F-v2g-dr-v1'
$monitor = Get-Content (Join-Path $run 'monitor.json') -Raw | ConvertFrom-Json
$monitor.latest.domain_randomization | ConvertTo-Json -Depth 8
$log = Get-ChildItem (Join-Path $arms 'logs\F-v2g-dr-v1') -Filter '*.log' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -LiteralPath $log.FullName -Tail 30 -Wait
```

```powershell
& $py -B -m vs_sim.viewer --follow (Join-Path $arms 'F-v2g-dr-v1') --seed 2101 --enemy-physics 0.8 1.2
```

## Avaliação de generalização

O painel avalia cada combinação física nas mesmas 20 seeds (2101–2120) e nos dois modos de inferência. Comprende a condição original, quatro variações de um único fator, quatro cantos da faixa e quatro combinações intermediárias reservadas. As condições são fixas e externas ao RNG de treino. A seleção de modelos continua nas seeds de desenvolvimento com física original. As seeds 3001–3010 ficam reservadas para a avaliação final.

O avaliador exige o mesmo orçamento, cenário, configuração de observação, recompensa e hiperparâmetros entre controle e F. A comparação pareia seeds do cenário e do gerador de ações, publica resultados por episódio em JSONL compactado e calcula diferenças entre políticas e em relação à condição original. As métricas incluem sobrevivência, cauda inferior, HP por marco e onda, exposição, aproximação, afastamento, XP por HP perdido e eficiência ofensiva. Para dano evitável, usa até uma decisão com perda de HP por onda e episódio nas duas primeiras ondas, com replay verificado das nove ações por quatro ticks. As comparações inconclusivas são contabilizadas.

O painel arquivado de 4.096 estados e 557 variantes usa os mesmos rótulos e recupera, por onda e tipo de perturbação, massa de probabilidade segura, argmax seguro e recuperação de segurança. Essas métricas são interpretadas junto à sobrevivência e às medidas de comportamento.

```powershell
& $py -B -m scripts.evaluate_domain_randomization --plan
$controlFolders = @{B='B-v2g-xp10'; C='C-v2g-xp050'; D='D-v2g-xp10-gamma999'; E='E-v2g-xp050-gamma999'}
$step = 'step-02999808'
$controlCp = Join-Path $arms "$($controlFolders[$control])\checkpoints\$step"
$fCp = Join-Path $arms "F-v2g-dr-v1\checkpoints\$step"
$panel = Join-Path $project 'reports\rl-representation-diagnostics'
& $py -B -m scripts.evaluate_domain_randomization --control $controlCp --randomized $fCp --root $arms `
    --archived-panel $panel --output (Join-Path $reports 'generalization-3m') --jobs 2 --hwinfo-csv $hwinfo
```

`--condition original --condition holdout-1` permite um piloto pareado reduzido. Os arquivos de saída incluem `summary.json`, `archived-panel.json` e métricas por episódio.

## Custo e limites

Os sorteios e a derivação da configuração custam trabalho proporcional ao número de espécies por reset. A configuração derivada é validada nesse momento. Os contadores adicionam trabalho constante por transição. A carga das colisões depende da densidade e dos raios efetivos. O smoke mediu 286–310 transições/s sob horizonte de 1 s com E concorrente e cerca de 381 MiB de pico no processo principal. Essa amostra serve como verificação funcional. Como referência de planejamento, cerca de 333 transições/s observadas em E correspondem a 2 h 30 min ativos para 3M, acrescidos do tempo das avaliações. O protocolo completo de generalização inclui 1.040 partidas e amostras de contrafactuais.

A combinação espacial das hordas, o preenchimento do cap de entidades e o momento de contatos podem divergir naturalmente sob a variação. O teste de sobreposição é local às formações e seeds medidas. Os raios e velocidades variados representam intervenções sintéticas. O efeito sobre defesa e kiting depende da futura comparação com o controle escolhido.
