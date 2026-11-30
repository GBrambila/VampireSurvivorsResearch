# Bateria G de estabilidade do PPO

Oito braços partem de F-best em `step-02789888`, com 2.789.888 transições herdadas. Cada braço recebe 1.007.616 transições novas e a fila inicial soma 8.060.928. A execução é sequencial, com oito ambientes por braço. Os destinos ficam em `runs/rl-battery-g` **dentro do worktree RL V2**.

## Configuração e contrastes

| Braço | LR constante | Rollout agregado | Passos por ambiente | Minibatch | Épocas | GAE λ | Adam por rollout | Adam por 1M | Adam no orçamento |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G1-lr005-b512 | 0,00005 | 2.048 | 256 | 512 | 4 | 0,95 | 16 | 7.812,5 | 7.872 |
| G2-lr001-b512 | 0,00001 | 2.048 | 256 | 512 | 4 | 0,95 | 16 | 7.812,5 | 7.872 |
| G3-lr010-b512 | 0,00010 | 2.048 | 256 | 512 | 4 | 0,95 | 16 | 7.812,5 | 7.872 |
| G4-lr001-b128 | 0,00001 | 2.048 | 256 | 128 | 4 | 0,95 | 64 | 31.250 | 31.488 |
| G5-lr005-b256 | 0,00005 | 2.048 | 256 | 256 | 4 | 0,95 | 32 | 15.625 | 15.744 |
| G6-lr005-b512-e2 | 0,00005 | 2.048 | 256 | 512 | 2 | 0,95 | 8 | 3.906,25 | 3.936 |
| G7-lr005-b512-r8192 | 0,00005 | 8.192 | 1.024 | 512 | 4 | 0,95 | 64 | 7.812,5 | 7.872 |
| G8-lr005-b512-gae098 | 0,00005 | 2.048 | 256 | 512 | 4 | 0,98 | 16 | 7.812,5 | 7.872 |

A matriz usa Deep Sets V2-G, encoder defensivo v3 de 6.200 entradas, física Contact Fidelity V1 e o cenário Mad Forest de 315 s com Antonio e Chicote (`Character01` e `HorizontalSlash` no simulador). A física avança a 60 Hz e uma ação cobre até quatro ticks, nominalmente 15 decisões/s. Recompensa de 0,5 por XP bruto, 0,1 por segundo simulado e −2 por morte. Gamma 0,999, entropia 0,01, clip range 0,2, coeficiente de valor 0,5, clipping global de gradiente 0,5 e normalização das vantagens por minibatch. A loss de valor usa MSE com `clip_range_vf=null` e `target_kl=null`. O Adam é carregado integralmente e só o LR de seus grupos é ajustado. O DR herda a seed 41.280.927, 50% de episódios nominais e multiplicadores independentes uniformes entre 0,8 e 1,2 para velocidade e raio nos demais episódios. A seed de inicialização do PPO é 7.123.

| Comparação | Fator avaliado |
|---|---|
| G1, G2 e G3 | LR com minibatch 512 |
| G4 e os dois braços históricos de rollout 2.048 | LR com minibatch 128 |
| G1, G5 e histórico lr005 | Minibatch com LR 0,00005 |
| G2 e G4 | Minibatch com LR 0,00001 |
| G1 e G6 | Épocas |
| G1 e G7 | Rollout e intervalo entre atualizações |
| G1 e G8 | Estimador GAE |

O contraste G1–G7 mantém a densidade nominal de passos Adam e coleta quatro vezes mais transições entre otimizações. Com decisões de quatro ticks, cada ambiente simula cerca de 17,07 s por rollout de 2.048 e 68,27 s por rollout de 8.192. Morte e interrupções para upgrades podem encurtar a coleta contínua. O horizonte aproximado do desconto `1/(1−gamma)` é de 1.000 decisões, cerca de 66,67 s. O horizonte aproximado dos resíduos TD do GAE, `1/(1−gamma × lambda)`, é de 19,63 decisões com λ 0,95 e 47,66 com λ 0,98, cerca de 1,31 e 3,18 s. Truncamento do buffer, terminações e bootstrap influenciam o estimador. O episódio abrange até 315 s.

A busca nos 994 manifestos PPO históricos locais do checkout principal encontrou zero duplicações da configuração completa. Os dois braços históricos de rollout 2.048 têm minibatch 128 e LR 0,0001 ou 0,00005. Os contrastes por orçamento usam 0 e +499.712, as avaliações arquivadas que coincidem com os marcos G. Os resultados existentes de +100.352, +249.856 e +409.600 permanecem em seus respectivos passos. A estabilidade de desempenho e o efeito do tamanho da atualização continuam hipóteses.

## Origem e auditoria

| Item verificado | Valor |
|---|---|
| Manifesto F-best | `48e2871bfd97b711c9af56f6ef22e987c6df49324d07f1e680b09da06b9a060a` |
| Modelo F-best | `2e3c343239402f016cbca7fa8c4bfb402bc2dbab84045ee7ce03721764fea3aa` |
| Pesos do ator e crítico | `42c84cd5afdb049fec19cb74e5725dfd1828b11c0f523f4047267b5e5fdd1ecf` |
| Adam, desconsiderando apenas o LR no hash | `1534e8fb0923d61f4a854b68ee3192347f746392b404fd3cf95f133328a05e9c` |
| Cenário resolvido com Contact Fidelity V1 | `103e3647830930f9568320f130e8517567feb7d2c9b9ef6fbca42cb6d28b90e6` |
| Cursores herdados | `[193, 199, 209, 199, 207, 201, 200, 211]`, total 1.619 |
| Estado herdado do Adam e PPO | 68 estados de parâmetros, 87.184 passos Adam, 21.796 épocas PPO |

F-best foi treinado com física histórica e encoder geométrico v2. A migração muda a semântica dos centros e da geometria defensiva, com layout, espaços e ações equivalentes. Essa mudança de distribuição pode influenciar a adaptação inicial. Os oito braços usam o mesmo procedimento. A avaliação inicial é reutilizada da primeira publicação de `contact-v3-rollout2048-lr005`, mediante os hashes do modelo e do manifesto, igualdade dos pesos carregados, cenário e encoder, settings, seeds e fase inicial. Ela mede 279,78 s de sobrevida média, 171,878 de retorno e 291 XP brutos em cinco episódios.

- O SB3 2.7.1 calcula o resíduo TD com desconto e máscara de terminação, acumula os resíduos com gamma × λ e usa vantagem + valor anterior como alvo de retorno. Um rollout que termina durante um episódio usa o valor da última observação para bootstrap. Uma truncagem externa usa o valor da observação terminal, separado do reset vetorizado. Morte e término natural do cenário são terminais. O perfil de 315 s chega ao término natural se o agente estiver vivo naquele instante. A suíte verifica também horizontes externos menores e o caso de morte. [Coleta do SB3 2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/common/on_policy_algorithm.html)
- A recompensa por transição usa o tempo realmente avançado, aproximadamente +0,006667 num grupo completo de quatro ticks, mais XP e eventual penalidade. Até 31,5 de recompensa de sobrevivência no cenário. A configuração usa vantagens normalizadas por minibatch e MSE de valor com peso 0,5. São dois extratores, dois ramos MLP e duas saídas, com o Adam e o teto global de norma compartilhados. A explained variance é uma estatística do buffer calculada com os alvos e valores daquele rollout. [Otimização PPO no SB3 2.7.1](https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/ppo/ppo.html)
- As nove ações são sempre válidas. O encoder usa máscaras de presença e validade nos campos observados. Na carga e na retomada são conferidos formato e semântica do encoder, opções efetivas do SB3, tamanho do buffer, gamma e λ do buffer, LR constante no schedule e no Adam, integridade e contadores dos momentos. Em checkpoints publicados, pesos e momentos precisam estar finitos, e os passos Adam devem coincidir com épocas, minibatches e transições registrados. O `VecCheckNan` também valida as transições da coleta. Explained variance indefinida por variância zero do alvo é registrada como ausente.
- A partição de coleta é sempre 1000–1999, inclusive após várias voltas dos cursores. Desenvolvimento usa 2001–2005 e a avaliação independente usa 2101–2120. O intervalo final reservado é 3001–3010. RNG ambiental, sorteios de DR e RNG de ações da avaliação usam estados distintos. Painel, reutilização de avaliação inicial e testes preservam os estados de Python, NumPy e Torch do treinador. Retomar reinicia os episódios ativos com os próximos cursores e reinicializa os RNGs da sessão conforme o protocolo da RL V2. As trajetórias posteriores podem divergir de uma sessão contínua.

## Marcos, diagnósticos e artefatos

| Novas transições | Transições totais | Publicação |
|---:|---:|---|
| 0 | 2.789.888 | Desenvolvimento inicial e painel |
| 8.192 | 2.798.080 | Painel |
| 32.768 | 2.822.656 | Painel |
| 98.304 | 2.888.192 | Desenvolvimento e painel |
| 245.760 | 3.035.648 | Desenvolvimento |
| 499.712 | 3.289.600 | Desenvolvimento |
| 753.664 | 3.543.552 | Desenvolvimento |
| 1.007.616 | 3.797.504 | Desenvolvimento e conclusão |

A fila avalia a cada 600 s ativos e publica checkpoints a cada 300 s ativos entre avaliações. Quando dois gatilhos coincidem no mesmo passo, uma publicação inclui os resultados dos dois. A proteção térmica usa HWiNFO e exclui outras filas pelo lock compartilhado. A leitura recente de 90 °C, a faixa sustentada de 85 °C por 30 s ou a perda de leitura recente encerram a operação. Cada sessão pode rodar por até 18 horas ativas. O progresso segue até o orçamento, salvo interrupção operacional, térmica ou manual.

Os manifestos dos marcos de painel registram a KL categórica exata de `π_inicial` para `π_atual` no painel, variação total, trocas de argmax, margem de probabilidade, entropia, massa segura, deriva do crítico e L2 dos pesos do ator e crítico. São 4.096 estados e 557 perturbações congelados, agrupados pelas ondas 1 e 2 e pelas condições defensivas disponíveis. Os rótulos de segurança medem ausência de dano e morte em quatro ticks da física arquivada. Os vetores preservam a geometria histórica. A approximate KL de `ppo-stability.jsonl` mede o afastamento da política de coleta durante a otimização daquele rollout.

| Caminho na bateria | Conteúdo |
|---|---|
| `<braço>/transfer-plan.json` | Identidade publicada do plano antes da primeira avaliação |
| `<braço>/monitor.json` | Status, `latest`, `best` por retorno e `best_survival` por sobrevida média |
| `<braço>/development.jsonl` | Episódios por seed e agregados, HP e ondas, taxas de alcance, ações e motivos de encerramento |
| `<braço>/checkpoint-publications.jsonl` | Publicações intermediárias |
| `<braço>/ppo-stability.jsonl` | Dois primeiros rollouts, marcos do painel e amostras a cada 16.384 transições novas acumuladas |
| `<braço>/checkpoints/step-*/manifest.json` | Cenário, pesos, proveniência, PPO efetivo, contadores, tempos, temperatura, coleta e painel quando aplicável |
| `<braço>/sessions/*.json` e `training.json` | Episódios de coleta e relatório da sessão com progresso e tempos |
| `logs/<braço>/*.log` | Saída completa espelhada no terminal, incluindo episódios individuais |
| `independent-cache/*.json` | Episódios dos dois modos por checkpoint com identidade e protocolo verificados |

O desenvolvimento usa física nominal corrigida e inferência determinística. Registra sobrevivência, retorno, XP total e bruto, XP/min, nível, abates, HP aos 15, 30, 60, 90 e 120 s incondicional e entre sobreviventes, dano e contatos por minuto exposto em cada onda, frequências de ação e alcance de 180, 240, 300 e 315 s. Uma conclusão aos 315 s mede sucesso no horizonte do cenário.

Os manifestos guardam segmentos agregáveis em faixas de 32.768 novas transições, por física nominal e randomizada. Contam episódios iniciados, concluídos, atravessando limites e ativos no fim, além de episódios descartados ao retomar. Cada decisão pertence à onda onde começa, com exposição em segundos distribuída pelas ondas efetivamente atravessadas. Os histogramas usam HP e XP acumulado ao fim da decisão. A média de episódios concluídos é atribuída à faixa do término. A cadeia do `monitor.json` distingue publicações válidas de tentativas interrompidas.

## Comparação e avaliação independente

O relatório de curvas calcula sobrevivência, retorno e XP bruto nos marcos comuns e em todas as avaliações. AUC é a área trapezoidal dividida pelo total de transições coberto por pares adjacentes com dados. A saída indica a cobertura, preserva lacunas como `null` e mostra a sobrevivência também como fração do horizonte. Os três últimos marcos só geram média quando os três existem. Drawdown mede a queda em relação ao maior resultado anterior, e recuperação é o primeiro marco observado que volta à condição inicial após cair. A versão por todas as avaliações é sensível à cadência. Examine finais e últimos marcos conjuntamente com AUC, HP, exposição, XP, retorno e regressões.

A seleção `finais` usa F-best original e os oito checkpoints de +1.007.616, com 360 episódios se o cache estiver vazio. `bests` usa os melhores por retorno dentro do primeiro orçamento, mesmo após uma extensão. `historicos` inclui best e final de lr005 e o controle histórico em +499.712. `marco-499712` reúne os oito braços e os controles históricos naquele mesmo orçamento. Cada painel usa sementes 2101–2120, nos modos determinístico e estocástico, física nominal corrigida, encoder v3, horizonte de 315 s e a mesma recompensa de desenvolvimento. O modo estocástico usa `torch.Generator` de CPU por seed e `torch.multinomial`, com estado separado do simulador.

O relatório contém episódios, diferenças por seed e modo, proporção de vitórias em sobrevida frente a F-best, quantis inferiores, HP, XP, dano por onda, exposição e conclusão. Os ICs de 95% para as diferenças médias vêm de 10.000 reamostragens pareadas de seeds. O cache vincula hashes do modelo, manifesto, episódios, código, versões e protocolo. Os relatórios independentes antigos usam a coleta instrumentada de contrafactuais, por isso esta avaliação tem cache próprio. A reutilização das seeds 2101–2120 oferece evidência de triagem. A seleção entre oito configurações e uma única seed de treinamento por braço limitam a generalização. Uma comparação confirmatória requer replicações com novas seeds de treinamento e o painel final reservado.

## Comandos PowerShell

Configure no terminal que vai rodar a fila. Para monitorar ou abrir o visualizador em outro terminal, repita este bloco.

```powershell
$project = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$worktree = Join-Path $project 'runs\.worktrees\rl-infrastructure-v2'
$py = Join-Path $project '.venv\Scripts\python.exe'
$csv = Join-Path $project 'reports\rl-parallel\thermal-training.csv'
$source = Join-Path $project 'runs\rl-fresh-training\F-v2g-dr-v1\checkpoints\step-02789888'
Set-Location $worktree
$env:PYTHONPATH = Join-Path $worktree 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$plan = 'reports/rl-infrastructure-v2/battery-g.json'
$out = Join-Path $worktree 'runs\rl-battery-g'
$queue = @('-B', '-m', 'scripts.run_contact_training', '--project', $project, '--plan', $plan, '--hwinfo-csv', $csv)
$eval = @('-B', '-m', 'scripts.evaluate_battery_g', '--project', $project, '--plan', $plan, '--hwinfo-csv', $csv, '--jobs', '4')
$arm = 'G7-lr005-b512-r8192'
$run = Join-Path $out $arm
```

Confira a atualização do CSV, a leitura e os oito destinos antes de executar.

```powershell
$before = (Get-Item -LiteralPath $csv -ErrorAction Stop).LastWriteTimeUtc
Start-Sleep -Seconds 6
if ((Get-Item -LiteralPath $csv -ErrorAction Stop).LastWriteTimeUtc -le $before) {
    throw 'O CSV do HWiNFO parou de atualizar.'
}
& $py -B -m vs_sim.research.parallel_bench --checkpoint $source --n-envs 1 --check-thermal --require-thermal --hwinfo-csv $csv
if ($LASTEXITCODE -ne 0) { throw 'A conferência térmica falhou.' }
& $py @queue --dry-run
```

Execute manualmente uma das operações abaixo. Para iniciar ou retomar a fila inteira, use o primeiro comando, que pula braços cujo orçamento já foi publicado. Use Ctrl+C uma vez e aguarde o término do rollout e a publicação. Uma parada térmica pode descartar desde o último checkpoint.

```powershell
& $py @queue --execute
& $py @queue --arm $arm --execute
```

Se o monitor indicar falha ou estiver desatualizado após uma queda do processo, confira o log e valide a recuperação explícita daquele braço. O lock precisa estar livre.

```powershell
& $py @queue --arm $arm --recover-failed --dry-run
if ($LASTEXITCODE -eq 0) { & $py @queue --arm $arm --recover-failed --execute }
```

Escolha uma única meta acumulada de extensão, divisível por 8.192. Repita o mesmo comando para retomar até ela.

```powershell
& $py @queue --arm $arm --until-new 1998848 --execute
& $py @queue --arm $arm --until-new 2998272 --execute
& $py @queue --arm $arm --until-new 4997120 --execute
```

Em outro terminal, leia o monitor e siga o log do braço selecionado.

```powershell
Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $run 'monitor.json')
$log = Get-ChildItem -LiteralPath (Join-Path $out "logs\$arm") -Filter '*.log' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content -Encoding UTF8 -LiteralPath $log.FullName -Tail 30 -Wait
```

O visualizador local segue `latest` ou `best`. Use **L**, **B**, **R** e os colchetes para selecionar e reiniciar episódios. O comando com `--run` abre o melhor checkpoint publicado por retorno.

```powershell
& $py -B -m vs_sim.viewer --follow $run --seed 2001
& $py -B -m vs_sim.viewer --run $run --seed 2001
```

O relatório comparativo aceita a bateria em andamento. As avaliações independentes são operações manuais separadas e exigem os respectivos checkpoints publicados. A primeira seleção é `finais`.

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
& $py -B -m scripts.summarize_battery_g --project $project --plan $plan --output (Join-Path $out "comparacao-$stamp.json")
& $py @eval --set finais --output (Join-Path $out "independente-finais-$stamp.json")
& $py @eval --set bests --output (Join-Path $out "independente-bests-$stamp.json")
& $py @eval --set historicos --output (Join-Path $out "independente-historicos-$stamp.json")
& $py @eval --set marco-499712 --output (Join-Path $out "independente-499712-$stamp.json")
```

## Medições e validação

Os históricos entregaram cerca de 220–265 transições/s ativas. O braço lr005 mediu 265,03 ativas e 227,42 de parede pelo tempo até o relatório de sessão. No controle histórico, o treino ativo mais o tempo medido nas avaliações chega a cerca de 193 transições/s, uma referência que exclui parte da inicialização. Para cada G, 220–265 transições/s ativas indicam aproximadamente **1h03–1h16**, e 185–230 transições/s de parede indicam **1h13–1h31**. Para oito agentes completos, isso equivale a **8h27–10h11 ativas** e **9h44–12h06 de parede**. Densidade das ondas alcançadas, duração dos episódios, tamanho do minibatch e custo da avaliação podem mover a taxa. Os smokes alcançam fases iniciais e medem custo de integração, com utilidade limitada para a estimativa de produção.

O buffer de 2.048 usou 48,50 MiB em arrays. O de 8.192 usou 194,00 MiB. Na retomada do smoke G7, a soma amostrada da árvore da fila e do treino atingiu 2,80 GiB de working set e 2,58 GiB privados durante coleta e otimização. Durante a avaliação com quatro processos, atingiu 4,03 GiB de working set e 3,73 GiB privados. A retomada ocorreu entre marcos do painel congelado. A máquina tinha 31,9 GiB físicos e cerca de 11,3 GiB livres na conferência. Uma faixa de 5–6 GiB oferece margem de planejamento para os buffers, o painel e as fases mais densas. Working sets somados podem contar páginas compartilhadas mais de uma vez.

- Nos oito braços, a carga do F-best real preservou os hashes de pesos e Adam normalizado, os 68 estados e os cursores. As ações iniciais coincidiram em 160 observações de física corrigida, em modo determinístico e com dois geradores de ações controlados. Os arquivos de verificação ficam em `runs/battery-g-validation/origin-validation.json` no worktree.
- G7 executou um rollout real de 8.192 e retomou por mais um até 16.384, com 87.184 → 87.248 → 87.312 passos Adam. Foram 14,82 e 14,67 s ativos, dos quais 7,56 e 7,39 s de otimização. As duas sessões publicaram checkpoints com o mesmo LR efetivo. O painel inicial teve divergência zero. Aos +8.192, a KL acumulada foi 0,002689 e a variação total média foi 0,02460 no painel-base.
- G8 executou um rollout real de 2.048 com GAE 0,98, quatro épocas e 16 passos Adam, chegando a 87.200. O diagnóstico registrou LR 0,00005, approximate KL 0,000352 e norma pós-clipping p95 aproximadamente 0,5. São medidas de smoke.
- Os smokes usaram Python 3.12.6 e HWiNFO ativo, com pico de 79,0 °C. O teste de sensor ausente encerrou com `sensor_unavailable` antes da criação da run. Os testes de limite sustentado, emergência e interrupção durante avaliação ou minibatch fazem parte da suíte. Os 67 arquivos auditados de F-best e das runs históricas mantiveram os hashes. Os locks da fila e das duas runs históricas estavam livres.
- A suíte direcionada da base passou com 64 testes. Na alteração, os testes parametrizados fizeram uma atualização real do SB3 por configuração em ambientes de teste, conferiram o LR em cada minibatch e recarregaram o Adam de cada braço. Também cobriram bootstrap, efeitos do painel sobre RNG, recuperação inicial, exposição por onda, relatórios incompletos e avaliação pareada nos dois modos. A suíte final passou com **708 testes e 2 pulados**.
