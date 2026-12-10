# Fidelidade de contato e dano — V1

O perfil opcional `forest_rl_contact_fidelity_v1.json` usa centros físicos no contato, aplica a trava de dano compartilhada e calcula o HP das 100 flores do cerco aos 300 s no nascimento. A implementação está em `research/contact-fidelity-v1`, a partir de `c7797da`. O checkout principal e o worktree congelado de Domain Randomization mantiveram suas revisões. F seguiu em execução durante a validação.

## Evidência e auditoria

A captura `20261130-015024-cce335bad6c84c508809440976ef58d5-r000001` do JEV usou a build Windows **1.16.111**, com Antonio, Mad Forest e armadura efetiva 1. Há 98 callbacks em 80 passos físicos sem descartes da sonda. Doze callbacks somaram 52 HP de perda. Em 58 casos, inclusive sete com dano, a distância entre os `CurrentPos` indicaria folga positiva. Com centros, o encaixe pós-resolução ficou aproximadamente 1,10 × 10⁻⁶ u fora da tangência em mediana, na aritmética `float32` do relatório. A leitura registra pares aceitos pelo Phaser depois da separação. A profundidade inicial, os pares rejeitados e a ordem fora dos callbacks ficam indisponíveis. [Relatório da captura](<C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/recordings/contact-validation/CONTACT_VALIDATION_REPORT.md>) · [Contrato](<C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/contracts/contact-diagnostics.md>).

| Mecanismo | Perfil legado | Perfil de contato V1 |
| --- | --- | --- |
| Posição e corpo | `x, y` servem de âncora mundial e centro dos círculos | `body_center = (x, y) + body_offset`; `radius` continua sendo o semi-eixo efetivo do círculo |
| Jogador | Raio efetivo 0,09 u, centro na âncora | Raio 0,09 u, offset pós-física de (−0,010, +0,070) u em eixos JEV. O fator bruto 0,28 registrado no JEV tem outra função |
| Perseguição e separação | Perseguição até a soma dos raios em coordenadas de mundo, seguida do solver aproximado e do teste de dano | Perseguição orientada à mesma âncora do jogador, com alcance determinado pelo teste dos corpos. A separação entre inimigos mantém relaxamento, iterações e tolerância anteriores, com células e pares calculados pelos centros |
| Contato jogador–inimigo | Teste na posição após a separação, com varredura conforme a trajetória e os cooldowns | Teste de círculos no fim da integração, após a etapa entre inimigos. Cada par aceito afasta só o inimigo para a soma dos raios mais 10⁻⁶ u e segue para o dano na ordem da lista |
| Dano | Cooldown individual de 8/60 s. Invulnerabilidade global configurada em zero | Trava comum de 0,120 s em relógio ativo, iniciada na perda efetiva de HP. A invulnerabilidade continua com controle próprio e o cooldown individual deixa de atuar neste perfil |
| Movimento, armas e gemas | Comando, origem dos ataques, alvos de arma, atração e coleta referenciados à posição mundial | As mesmas âncoras e fórmulas. Um ajuste físico de posição do inimigo pode alterar indiretamente o trajeto e os acertos. O visualizador desenha os contornos de colisão em seus centros físicos |

Nos 18 passos nativos com dois inimigos, dois passos causaram dano apenas no primeiro contato e os outros 16 mantiveram o HP. A captura mostra bloqueio até o sétimo passo e seis novos danos no oitavo. A rotina nativa agenda 120 ms mais um termo virtual cujo valor e variações ficaram indeterminados. No perfil V1, 0,120 s com decisões físicas a 60 Hz libera novo dano no oitavo passo nominal, cerca de 0,1333 s. A janela de 0,120 s é uma aproximação de fase para o cenário calibrado. `contact_damage` traz perda efetiva e potência nominal. `contact_blocked` conserva a ordem e registra trava, invulnerabilidade, ator morto ou perda nula. O timer de invulnerabilidade publicado permanece separado. [Fundamentação da geometria e do dano no JEV](<C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/CONTACT_FIDELITY_REPORT.md>).

### Offsets por tipo

Os valores no JSON usam +Y para cima e são convertidos uma vez para os eixos do simulador. Os pontos são medianas por semi-eixo no `entities.jsonl` a partir de 55 s, em amostras de inimigos vivos com círculo ativo e velocidade publicada diferente de zero. A interpolação linear conserva a distribuição contínua de raios já usada pelo simulador. A tabela usa o ponto extremo quando o raio nominal sai da faixa amostrada.

| ID JEV | Semi-eixos em u | Offsets (x, y) em u, na ordem dos semi-eixos | Amostras |
| --- | --- | --- | ---: |
| 0 | 0,060 / 0,068 / 0,076 | (0,005, 0,120) / (0,017, 0,108) / (0,029, 0,096) | 2.871 |
| 2 | 0,096 / 0,108 / 0,120 | (0,009, 0,126) / (0,027, 0,108) / (0,045, 0,090) | 1.562 |
| 7 | 0,124 / 0,128 / 0,132 / 0,136 | (0,026, 0,144) / (0,032, 0,138) / (0,033, 0,142) / (0,039, 0,136) | 2.774 |

As medianas misturam orientações e amostras repetidas do mesmo ID. Valem como aproximação por tamanho. Para outros tipos, o motor mantém a âncora mundial como centro aproximado e o encoder defensivo mascara a folga e a velocidade radial. Em Domain Randomization, o multiplicador de raio escala os raios, os nós da curva e os offsets pelo mesmo fator em torno da âncora. Essa extensão é uma hipótese geométrica do experimento. O multiplicador de velocidade atua como antes e o reset reaplica ambos a partir da configuração-base. Os parâmetros das armas, o posicionamento inicial das formações, a remoção de elites e o comportamento especial dos enxames continuam na calibração histórica. [Perfil](../../../config/forest_rl_contact_fidelity_v1.json).

### Cerco dos 300 segundos

Os cinco recortes documentados têm 100 flores tipo 16 e pares nível/HP **14/42, 4/12, 5/15, 4/12 e 10/30**. Na amostra humana, a primeira leitura posterior confirma 30 HP atual e máximo. Os dois recortes com contexto comparável expõem multiplicadores de HP da fase e dificuldade iguais a 1. O simulador não aplica `Curse` ao HP desses spawns e o perfil experimental usa o valor nominal. A correção lê o nível do jogador no nascimento e usa três vezes esse valor como HP e HP máximo. Fica restrita ao evento de 300 s. O código mantém quantidade, formação, velocidade, raio, dano e sorteios do cerco. A flag nativa de escala por nível, os operandos antes da montagem do evento e a composição em modos com modificadores continuam a validar. [Cruzamento de cinco partidas](<C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/CONTACT_FIDELITY_REPORT.md#hp-do-cerco-de-300-segundos>) · [Benchmark humano](<C:/Projetos/VampireSurvivorsResearch/vs-simulator/reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md>).

## Observação e checkpoints

| Avaliação | Física | Entrada neural |
| --- | --- | --- |
| `original` | Cenário arquivado | Observação v2, encoder V2-G versão 2 |
| `corrected-legacy` | Perfil V1 aplicado sobre o cenário arquivado | Observação v2, encoder V2-G versão 2 |
| `corrected-defensive` | Mesmo cenário corrigido | `sim_defensive_observation.v1`, encoder versão 3, com centros físicos alinhados aos pins |

Na versão 3, o cálculo de `clearance_u` e a direção usada em `closing_u_s` partem do vetor entre os centros. Os dois canais de velocidade relativa usam os mesmos vetores publicados na v2. As 6.200 entradas, a ordenação dos pins, as escalas, o censo regional, as gemas e os equipamentos continuam no mesmo layout. Quando o centro do inimigo tem validade desconhecida, o valor e a máscara dos campos que precisam do centro ficam zerados e os campos de velocidade relativos disponíveis continuam válidos. As duas versões rejeitam a representação uma da outra. A captura de contato registra os centros, mas o produtor JEV v2 não os publica junto à percepção normal. Transferência da versão 3 ao jogo requer centros e semi-eixos carimbados na mesma fase da amostra. A observação nova não transmite a trava nem o próximo instante elegível de dano.

O carregador comum valida o contrato do manifesto antes de abrir os pesos. A retomada comum rejeita a troca de cenário. A avaliação em `corrected-defensive` usa pesos antigos somente após confirmação explícita por `--allow-defensive-transfer`; a abertura do checkpoint ocorre com a especificação gravada antes de aplicar a projeção experimental em memória. Esse teste mede sensibilidade à nova semântica. A equivalência de ações e a capacidade de transferência ficam em aberto.

## Verificações offline

O [recorte de teste](../../../tests/fixtures/contact_validation_v1.json) conserva a ordem e os passos dos 98 contatos, os estados de HP e exemplos de centros nativos. O replay de regressão fornece ao simulador os pares aceitos em posições com penetração construída. Reproduziu 98 contatos, os 12 impactos, os 52 HP perdidos e os seis intervalos de oito passos. O teste de centro baseado no passo 3255 usa a normal da captura, verifica a perda de HP apesar da folga em `CurrentPos` e mede 10⁻⁶ u de folga após a projeção. Trata-se de equivalência condicional à sequência entregue, sem medir a taxa de falsos pares antes do solver nativo.

Os testes exercitam contato e separação, trava entre fontes nos passos 7 e 8, HP do cerco nos níveis 4, 5, 10 e 14, preservação do Whip e coleta, escala e reset com DR, máscaras de centros e rejeição da troca de versão por shape. O replay do frame 4021 registra um passo físico e o HP já em 52. O frame 4022 registra outro passo e o primeiro callback da sonda, `stepIndex=3255`. Isso permite iniciar a regressão da trava no passo anterior com o HP medido. O golden de equivalência amostra snapshot, Observação v2 e estado do RNG a cada 15 decisões e no término.

| Replay controlado | Ticks | Tempo ativo | Abates / XP | HP perdido | Cerco ao nascer | Parede |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Legado | 18.900 | 315 s | 133 / 94 | 847 | Nível 5, 100 × 42 HP | 23,857 s |
| Corrigido | 18.900 | 315 s | 124 / 95 | 765 | Nível 5, 100 × 15 HP | 25,108 s |
| Legado com DR 0,8× velocidade e 1,2× raio | 720 | 12 s | 2 / 0 | 16 | Fora da janela | 0,153 s |

Ambos os replays longos chegaram ao fim e executaram os oito eventos. A carga em CPU usou HP controlado, seed 2101, passos de 1/60 s e ações 1 a 8 alternadas a cada 45 decisões. As medições incluem observação e serialização dos dados usados no hash. A diferença observada de parede entre os dois replays foi de 5,2% com F em execução. Como a carga da máquina e as populações mudaram, essa medição serve como referência local. Uma estimativa de throughput de treino exige carga dedicada.

Os dois hashes legados coincidiram byte a byte com a coleta anterior às alterações em `c7797da`.

- Legado 315 s `f213aeea6dfa2a5e1dfec75b1d1563fa7d3803756f41db9a671541886a6589e1`.
- Legado com DR 12 s `34b00810172c5d8429e565d088b84d4aec022804125ff0533a5acce8536bd653`.
- Corrigido 315 s `1d72305a7124d11eb59f0f7e2654334ebe7686334d84994c0cba1eb5686ccc11`.

O hash interno usado para verificar ramificações também inclui campos do estado Python que foram acrescentados nesta revisão. Para equivalência entre commits, a referência é o hash externo de snapshot, percepção e RNG acima.

E `step-02999808` e F `step-01424896` passaram por carregamento de arquitetura, cenário e 68 estados de parâmetros no Adam em cada política. Um episódio de 0,6 s por modo em cada checkpoint validou o fluxo de inferência e preservou os hashes do modelo, manifesto, pesos em memória e Adam. F foi exercitado com os multiplicadores 0,8 e 1,2. O controle MLP histórico `step-06085120` abriu com o encoder versão 1 e 5.816 entradas. A retomada com o cenário arquivado passou na validação estática e a troca para o corrigido foi rejeitada.

| Fonte local | SHA-256 |
| --- | --- |
| `contact-validation` / `events.jsonl` | `c50e573afc631647d88115e6928766a0891ee098d4872778b0a21c7afa2b2f78` |
| `contact-validation` / `entities.jsonl` | `da7746406f60bf87049f16c4d67d56cbc914352088dd20e2cff63fb787631891` |
| Cenário arquivado em E e F | `361f86aa9569e640fa306d960c4fd088eb072fca35b8777a5052a9aa733ccb9e` |
| E / `manifest.json` | `296e6170d6f71b63daaa452c2869abc43a551c2375ecc8424a93f3c04c055d01` |
| E / `model.zip` | `ac13e3803a4eabed4f5b58d7080912466b80f16e54ca35c361301c469b4fe2f5` |
| F / `manifest.json` | `855c54e5fda12bcb31affbe06c808984c862435e8071086fdb95b92481cc8eeb` |
| F / `model.zip` | `8a812b24397ae1435207fc28a1d16fc43559a7d5fe7ad271bca5e86eafc76f3f` |

A conferência offline em Python 3.12.6, com uma thread numérica, teve **137 testes aprovados em 21,57 s**, incluindo os 20 testes novos. O teste de publicação que executa PPO com oito subprocessos ficou fora desta rodada para preservar a carga de F.

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
Set-Location (Join-Path $project 'runs\.worktrees\contact-fidelity-v1')
$py = Join-Path $project '.venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B -m pytest -o addopts='' -q -p no:cacheprovider tests/test_contact_fidelity.py tests/test_sim.py tests/test_fixed_time.py tests/test_progression.py tests/test_multiweapon.py tests/test_rl_profile.py tests/test_observation_v2.py tests/test_rl_encoder.py tests/test_domain_randomization.py tests/test_survival_diagnostics.py -k 'not test_eight_workers_publish_and_resume_domain_counts'
```

## Reavaliação manual de E e F

Após concluir e arquivar a comparação original, use o mesmo par de checkpoints de orçamento igual, condições, seeds 2101–2120 e modos de inferência. O painel antigo conserva seus rótulos somente para a física arquivada. Nas duas variantes corrigidas, os contrafactuais amostrados durante a avaliação usam a física nova. Compare física e observação em contrastes separados, mantendo a métrica de HP e os dados por onda. O lock da fila impede a bateria concorrente com F e o CSV térmico continua sujeito aos limites existentes. As seeds 3001–3010 estão reservadas.

Com o ambiente PowerShell acima, defina as variáveis. O exemplo executa apenas a condição 1,0× para raio e velocidade com o orçamento de 2.999.808. Para repetir todas as condições da comparação original, remova `--condition original` nos dois comandos. Para outro orçamento, informe o par de checkpoints correspondente. Use diretórios de saída novos.

```powershell
$runs = Join-Path $project 'runs\rl-fresh-training'
$e = Join-Path $runs 'E-v2g-xp050-gamma999\checkpoints\step-02999808'
$f = Join-Path $runs 'F-v2g-dr-v1\checkpoints\step-02999808'
$out = Join-Path (Get-Location) 'reports\rl-contact-fidelity-v1'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
$profile = 'config/forest_rl_contact_fidelity_v1.json'
$shared = @('--control', $e, '--randomized', $f, '--root', $runs, '--hwinfo-csv', $csv, '--jobs', '2', '--contact-profile', $profile, '--condition', 'original')
& $py -B -m scripts.evaluate_domain_randomization @shared --contact-mode corrected-legacy --output (Join-Path $out 'corrected-legacy')
& $py -B -m scripts.evaluate_domain_randomization @shared --contact-mode corrected-defensive --allow-defensive-transfer --output (Join-Path $out 'corrected-defensive')
```

`--plan` imprime as condições e o contrato da avaliação. Para reprodução visual com o encoder legado e o cenário corrigido, a CLI existente do visualizador aceita `--checkpoint $e --playback-config $profile --seed 2101 --hitboxes`. O efeito das correções sobre kiting, calibração em outros modos, ordem nativa nas aglomerações e validade com offsets não medidos permanece experimental. A avaliação em física corrigida complementa o contraste congelado E–F sem misturar as duas referências.
