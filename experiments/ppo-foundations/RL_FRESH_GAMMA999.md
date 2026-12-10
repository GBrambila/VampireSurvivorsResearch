# Braço D do PPO

`D-v2g-xp10-gamma999` usa a configuração integral de B com `ppo.gamma` alterado de `0.995` para `0.999`. O perfil mantém a V2-G, seed PPO 7123, inicialização do zero, recompensa XP 10, sobrevivência 0,1/s e penalidade por morte 2. Os dois usam oito ambientes, 64 passos por ambiente, batch 128 e quatro épocas. O cenário, as seeds, a política de upgrades e o limite de tempo vêm do mesmo protocolo. [Perfil D](../../config/rl_ppo_fresh_v2g_xp10_gamma999.json) · [Referência B](../../config/rl_ppo_fresh_v2g_xp10.json).

O gamma maior dá mais peso às recompensas futuras. Após 150 decisões, o fator de desconto sobe de aproximadamente 47% em B para 86% em D. A hipótese é que isso favoreça preservar HP e obter XP mais tarde. O comportamento depende da política aprendida, do crítico e das vantagens com GAE lambda 0,95.

## Execução e retomada

Execute na raiz do simulador, em PowerShell, depois que a fila A/B/C liberar a trava. O alvo é acumulado. O mesmo comando parte do zero em D ou continua a partir do último checkpoint D publicado e validado. O diretório é `runs/rl-fresh-training/D-v2g-xp10-gamma999` e os logs ficam em `runs/rl-fresh-training/logs/D-v2g-xp10-gamma999/`.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m scripts.fresh_training_queue --arm D --until 3000000
```

Acrescente `--plan` para conferir a seleção e os passos restantes. O launcher `.ps1` aceita `-Arm D -Until 3000000`. A seleção padrão permanece A, B e C. D usa a trava, os checks de retomada e o monitor térmico da fila existente. [Launcher](../../scripts/run_fresh_training.ps1) · [Fila](../../scripts/fresh_training_queue.py).

| Marco nominal | Passo de B e D |
|---:|---:|
| 100 mil | 99.840 |
| 250 mil | 249.856 |
| 500 mil | 499.712 |
| 1 milhão | 999.936 |
| 2 milhões | 1.999.872 |
| 3 milhões | 2.999.808 |

## Comparação futura

Selecione checkpoints já publicados do mesmo marco. Exemplo para 1 milhão, em PowerShell. Se o marco tiver um sufixo de publicação, use o caminho associado a ele em `development.jsonl`.

```powershell
$root = 'runs/rl-fresh-training'
$out = 'reports/rl-fresh-training-experiment/gamma999'
$step = 'step-00999936'
$bd = @(
    '--checkpoint', 'b', "$root/B-v2g-xp10/checkpoints/$step",
    '--checkpoint', 'd', "$root/D-v2g-xp10-gamma999/checkpoints/$step"
)
& $py -B -m scripts.evaluate_fresh_experiment @bd --output "$out/$step-episodes" --jobs 1
& $py -B -m scripts.diagnose_geometry_panel @bd --output "$out/$step-panel.json"
# Diagnóstico complementar de contatos e eficiência ofensiva
& $py -B -m scripts.diagnose_survival @bd --output "$out/$step-combat" --jobs 1
```

- Nas seeds independentes 2101–2120, compare sobrevivência média, mediana, mínimo, P05 e P10, nos dois modos de inferência. Use HP aos 30 e 60 s com mortes valendo zero e em separado entre sobreviventes. Em `episodes.jsonl`, conte mortes antes de 30 s e de 60 s por modelo e modo. Use XP total, XP/min, abates, nível e XP por HP perdido para medir progressão junto com a preservação de HP. Cruze isso com frequência das ações, sequências de movimento, distância percorrida e deslocamento líquido para identificar fuga acompanhada de perda de progressão.
- No painel arquivado, `1 − safe_original_mixed` mede a frequência de argmax perigoso entre estados que admitem ações seguras e perigosas nos quatro ticks rotulados. Separe por onda e compare também a massa de probabilidade segura. Para investigar contatos evitáveis nas trajetórias e medir dano causado, o diagnóstico de sobrevivência já ramifica casos selecionados e grava `damage_dealt` e `damage_dealt_per_attack` em `episodes.jsonl`. O dano usa a perda efetiva de HP do inimigo e a eficiência divide pelo número de golpes emitidos, inclusive os que erraram. Use esse diagnóstico mais caro após a comparação principal. [Diagnóstico de sobrevivência](../../scripts/diagnose_survival.py).
- Para o crítico, consulte `last_training_metrics` em `sessions/*.json`. Compare `train/explained_variance` e `train/value_loss` nos pontos com sessões terminadas e observe flutuações entre elas. Esses valores usam os alvos de retorno do gamma de cada braço. Os checkpoints intermediários entre términos de sessão registram avaliações físicas, com granularidade distinta da série do crítico.

As seeds finais 3001–3010 permanecem reservadas. Essas métricas e os checkpoints do novo braço vão informar se dar mais peso às recompensas futuras favorece a defesa e preserva a progressão.

## Verificação

Os 10 testes direcionados passaram. A comparação dos JSONs confirmou que D difere de B apenas em gamma. O teste dinâmico usou o construtor real de treino e oito ambientes no mesmo processo, com uma thread numérica e zero decisões. Conferiu gamma no PPO e no buffer de rollout, clip 0,2, Adam vazio e hashes iniciais idênticos nos dois modelos. O teste de despacho confirmou A/B/C como padrão e D isolado quando selecionado. O planejamento do launcher confirmou o alvo de 2.999.808. A validação cobriu também as regressões leves da fila e as métricas offline.
