# PPO de 180 segundos com acompanhamento

O [experimento de 180 segundos](../../config/rl_ppo_180s.json) usa o [perfil experimental](../../config/forest_rl_315s.json), quatro ticks a 60 Hz por decisão e a mesma arquitetura PPO em CPU do primeiro experimento. A rede é inicializada com a seed 7123 em uma execução nova. A recompensa é `0,10 × segundos ativos + 0,20 × XP bruto coletado − 2,00 em caso de morte`. O histórico do experimento de 60 segundos está no [relatório inicial](RL_IMPLEMENTATION_REPORT.md).

O teto padrão é de 500.000 transições. Como a atualização usa rollouts completos de 512, esse teto agenda 499.712 transições. O treino pode encerrar antes, com o limite padrão de 7.200 segundos de treino ou por interrupção. `--transitions` e `--max-wall-seconds` ajustam esses limites.

Os launchers, os comandos e as referências medidas para o [segundo treino de 180 segundos](RL_180S_V2.md) usam a calibração das hordas e a pasta `runs/rl-180s-v2`.

## Reprodução histórica

Os comandos abaixo leem o cenário salvo no primeiro treino de 180 s. Use a raiz do projeto e a `.venv` no PowerShell. As configurações permanentes do PyCharm estão no [guia da execução atual](RL_180S_V2.md).

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m vs_sim.viewer --run runs/rl-180s --seed 2001
& $py -m vs_sim.research.evaluate --run runs/rl-180s --split development --only-agent
```

Para recriar um treino do zero ou regenerar suas baselines, exporte `scenario` e `experiment` do manifesto. Use o `step-00000000` para a primeira execução de 180 s. Para a execução de 60 s, use `runs/rl-initial/checkpoints/step-00012288/manifest.json`. Escolha diretórios de exportação e de treino novos para cada repetição.

```powershell
$manifest = 'runs/rl-180s/checkpoints/step-00000000/manifest.json'
$exportDir = 'reports/rl-180s-repro'
@'
import json
from pathlib import Path
import sys

manifest = json.loads(Path(sys.argv[1]).read_bytes())
export_dir = Path(sys.argv[2])
export_dir.mkdir(parents=True, exist_ok=False)
for key in ('scenario', 'experiment'):
    (export_dir / f'{key}.json').write_text(json.dumps(manifest[key], indent=2), encoding='utf-8')
'@ | & $py - $manifest $exportDir
& $py -m vs_sim.research.train --config "$exportDir/scenario.json" --experiment "$exportDir/experiment.json" --output runs/rl-180s-repro
& $py -m vs_sim.research.evaluate --config "$exportDir/scenario.json" --experiment "$exportDir/experiment.json" --split development
```

`--follow runs/rl-180s-repro` acompanha a repetição em outro terminal e inicia no último checkpoint publicado. O launcher **Acompanhar melhor PPO** continua aceitando o argumento `--follow-best` como alias.

| Tecla | Controle no acompanhamento |
| --- | --- |
| **L** | Seleciona **LATEST**, o último checkpoint publicado |
| **B** | Seleciona **BEST**, o maior retorno médio de desenvolvimento |
| **[** e **]** | Selecionam **HISTORICAL** e navegam pelas avaliações do histórico da run |
| **R** | Reinicia na mesma seed e aplica o checkpoint pendente no modo automático |
| **Espaço**, **+** e **−** | Pausam e ajustam a velocidade |
| **T** | Alterna as três avaliações mais recentes e as ações da última avaliação |
| **Esc** | Fecha a janela |

Em **LATEST** e **BEST**, a troca ocorre em segundo plano ao terminar a partida ou ao pressionar **R**. Em **HISTORICAL**, escolher outro checkpoint reinicia a partida na mesma seed e velocidade. O histórico usa o `development.jsonl` e a publicação do `monitor.json`. O HUD mostra o modo, o checkpoint em reprodução, seu retorno e XP médios de desenvolvimento, além do estado da partida. A primeira imagem de cada troca tem tempo zero.

### Interromper, retomar e avaliar

Use **Ctrl+C** no terminal do treino e aguarde o rollout em andamento, a avaliação final e a publicação. O visualizador pode continuar aberto. A retomada pela pasta usa o checkpoint mais recente publicado, com o orçamento restante. `--transitions` define um novo teto adicional àquele passo e pode ser usado para ampliar uma execução concluída. A retomada restaura os pesos, o otimizador, o contador de transições e o cursor de seeds. Ela começa em um episódio novo.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m vs_sim.research.train --resume runs/rl-180s-repro
# Para estender a execução com outro orçamento
& $py -m vs_sim.research.train --resume runs/rl-180s-repro --transitions 32768

# Ao encerrar a seleção, avalie o melhor checkpoint nas seeds reservadas
& $py -m vs_sim.research.evaluate --run runs/rl-180s --split evaluation --only-agent --output reports/rl-180s-final-best.json
```

Cada `--output` de avaliação exige um arquivo novo. Para abrir um checkpoint específico, use `--checkpoint` com a pasta que contém `model.zip` e `manifest.json`. Para retomar um checkpoint compatível em outra execução, combine `--resume <checkpoint>` com `--output <pasta-nova>`. Use arquivos de modelo locais e confiáveis.

## Avaliação e publicação

- O treinador avalia a política deterministicamente no início, ao fim do treino e aproximadamente a cada 300 segundos dedicados à coleta e à otimização. Ele espera uma fronteira de rollout para avaliar. O tempo de avaliação e gravação fica fora do relógio de treino. `--eval-interval-seconds` permite reduzir o intervalo para verificação.
- Cada avaliação usa episódios independentes nas seeds 2001–2005, com o horizonte e as regras do treino. As seeds de avaliação final, 3001–3010, ficam reservadas para depois da seleção. A política de maior retorno médio de desenvolvimento é publicada como a melhor. Um empate mantém a primeira publicação com aquele retorno.
- Cada checkpoint tem um `manifest.json` com cenário, versão do encoder, ações, seeds, configuração e avaliação associada. O diretório fica visível por renomeação depois da gravação. Uma substituição atômica de `monitor.json` publica as referências `latest` e `best`, que podem apontar para diretórios diferentes.
- `development.jsonl` recebe uma linha por avaliação, com agregados, episódios, contagens e proporções das nove ações, tempo decorrido e transições/s. `training.json` é o relatório da sessão mais recente, com as sessões anteriores preservadas em `sessions/`. Um bloqueio de escrita por pasta permite que o visualizador leia enquanto um único treinador publica.
- Se o sistema encerrar o processo à força, o visualizador usa a última publicação completa. O status pode mostrar a fase anterior até uma retomada. O encerramento por sinal tratado pelo treinador grava a avaliação final e o status de interrupção.

## Resultados nas seeds de desenvolvimento

A avaliação de 180 segundos das referências está em `reports/rl-180s-development-baselines.json`.

| Referência | Retorno médio | Sobrevida média | Mediana | XP médio | Horizonte |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repouso | −0,36 | 10,84 s | 10,42 s | 2,8 | 0/5 |
| Aleatória | −0,15 | 11,30 s | 10,68 s | 3,6 | 0/5 |
| Circular | 2,97 | 36,86 s | 36,03 s | 6,4 | 0/5 |
| Leste | 18,74 | 154,61 s | 146,43 s | 24,4 | 1/5 |
| Sudeste | 4,35 | 53,87 s | 50,48 s | 4,8 | 0/5 |
| Sul | 4,78 | 60,57 s | 61,23 s | 3,6 | 0/5 |
| Sudoeste | 2,84 | 41,17 s | 38,43 s | 3,6 | 0/5 |
| Oeste | 15,79 | 142,32 s | 131,10 s | 15,8 | 1/5 |
| Noroeste | 6,55 | 68,27 s | 70,15 s | 8,6 | 0/5 |
| Norte | 9,39 | 88,27 s | 93,17 s | 12,8 | 0/5 |
| Nordeste | 7,71 | 73,14 s | 71,37 s | 12,0 | 0/5 |

O treino curto em `runs/rl-180s-monitor-smoke/` fez 1.536 transições e retomou por mais 512. Com intervalo de 1 s, foram publicadas cinco avaliações. Os pesos mudaram nas duas sessões. O treinador mediu 4,91 s de treino e 28,66 s de parede incluindo avaliações e publicações, com aproximadamente 417 transições/s durante o treino. O custo foi medido com partidas curtas e um visualizador headless em outro processo.

| Transições | Avaliação | Retorno médio | Sobrevida média | Distribuição dominante |
| ---: | --- | ---: | ---: | --- |
| 0 | Inicial | 5,37 | 60,92 s | Noroeste (62,1%) |
| 512 | Periódica, melhor | 7,71 | 73,14 s | Nordeste (100%) |
| 1.024 | Periódica | −0,36 | 10,84 s | Repouso (100%) |
| 1.536 | Final da primeira sessão | −0,36 | 10,84 s | Repouso (100%) |
| 2.048 | Final da retomada | −0,36 | 10,84 s | Repouso (100%) |

O melhor PPO empatou com nordeste fixo. Leste e oeste fixos tiveram retorno e sobrevida maiores. Nenhum checkpoint do treino curto chegou a 180 s nas cinco seeds. Esse orçamento verifica o acompanhamento e a retomada. O experimento prolongado e a avaliação final nas seeds reservadas ficam para a execução manual.

## Artefatos e verificação

- Melhor checkpoint do treino curto em `runs/rl-180s-monitor-smoke/checkpoints/step-00000512`. O mais recente está em `runs/rl-180s-monitor-smoke/checkpoints/step-00002048`. A reavaliação do melhor está em `reports/rl-180s-monitor-smoke-best.json`.
- Logs de verificação em `reports/rl-180s-monitor-smoke-train.log`, `reports/rl-180s-monitor-smoke-viewer.log` e `reports/rl-180s-monitor-smoke-viewer-async.log`. Com o driver SDL dummy, o visualizador aguardou a primeira publicação, manteve o checkpoint ativo durante a partida e iniciou os novos checkpoints com tempo zero. A renderização continuou enquanto os pesos carregavam.
- A suíte passou com **484 testes**. Os casos adicionados cobrem avaliação periódica, ordenação pelo retorno médio, leitura durante gravação, seleção na fronteira de episódios, interrupção, retomada e equivalência dos pesos finais com e sem monitoramento. O replay de movimento manteve erro máximo de **0,00008281 u**, dentro do limite de 0,0002 u.
- Os hashes dos modelos e manifestos dos três checkpoints em `runs/rl-initial/` foram conferidos antes e depois. Os commits locais `c9bc893`, `d9ed517` e `a2678c0` registram o monitoramento, a retomada e a reprodução na branch `research/rl-observation-v2`. A configuração preexistente `.run/Simulador.run.xml` segue no índice com o mesmo conteúdo.
