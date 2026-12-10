# Estabilidade do PPO

F caiu de 266,24 para 144,68 s nas mesmas cinco seeds de desenvolvimento entre o melhor checkpoint e o final. No painel 2101–2120, na física histórica, a sobrevida passou de 246,19 para 175,91 s em modo determinístico e de 204,97 para 147,40 s em modo estocástico. O ganho de F-best sobre F-latest aparece nos dois modos. Os 20 cenários independentes já foram usados em decisões científicas. [Seleção](CHECKPOINT_SELECTION_REPORT.md)

## Mudanças da política congelada

O painel contém 4.096 estados e 557 perturbações do arquivo de representação, com os mesmos rótulos de segurança imediata. A tabela usa os 4.096 estados. A massa segura usa somente os estados mistos, onde ao menos uma ação evita dano e outra causa dano nos próximos quatro ticks. Os valores do crítico têm a escala de retorno do PPO.

| Checkpoints comparados | TV média | KL anterior → posterior | Argmax mudou | Massa segura | Δ valor absoluto médio |
|---|---:|---:|---:|---:|---:|
| F 2.789.888 → 2.962.944 | 0,3010 | 0,3991 | 41,55% | 0,7647 → 0,7446 | 3,62 |
| F 2.962.944 → 2.997.248 | 0,1515 | 0,1018 | 21,90% | 0,7446 → 0,7368 | 2,82 |
| F 2.997.248 → 2.999.808 | 0,0484 | 0,0091 | 7,45% | 0,7368 → 0,7402 | 1,29 |
| E 2.372.608 → 2.999.808 | 0,3645 | 0,5867 | 48,85% | 0,7375 → 0,7590 | 3,12 |

Nas cinco seeds de desenvolvimento, F 2.962.944 obteve 160,10 s, F 2.997.248 obteve 94,30 s e F-latest recuperou para 144,68 s em apenas cinco rollouts. Isso mostra sensibilidade das trajetórias ao argmax em um painel pequeno. A mudança de distribuição entre o melhor e os checkpoints posteriores, a queda da massa segura e o contraste estocástico fora do desenvolvimento também apontam perda de competência nas condições observadas. A deriva de E ajuda a interpretar TV e KL como medidas de mudança de política, com a competência avaliada pelas partidas e pelos rótulos físicos.

O PPO registrou apenas as métricas da última atualização das sessões históricas. Em F, approximate KL de 0,00147, clip fraction de 0,00537, value loss de 0,254 e explained variance de 0,9944 descrevem o último buffer. Em E, 0,00137, 0,00146, 1,906 e 0,9310, respectivamente. Os valores arquivados do crítico no painel permitem medir deriva. Faltam alvos de retorno pareados, normas de gradiente, vantagens e KL por minibatch na janela em que F caiu. A estabilidade do crítico e a agressividade das atualizações permanecem hipóteses. [Histórico](../../../reports/rl-infrastructure-v2/historical-training.json) · [Painel E](../../../reports/rl-infrastructure-v2/stability-e-panel.json) · [Painel F](../../../reports/rl-infrastructure-v2/stability-f-panel.json)

## Exposição e custo

Nas partidas concluídas dos primeiros 500 mil passos de F, a sobrevida média foi 81,9 s na física original e 84,7 s na variada. Entre 2,5M e 3M, foi 151,1 e 138,1 s. Os logs de conclusão foram pareados por ordem e seed com `training.json`. O pareamento capta a mudança de exposição, com alguns episódios iniciados antes da faixa em que terminaram. A execução de F acumulou 1.533.929 transições originais e 1.465.879 variadas segundo o manifesto final. Densidade por tick, tempo em espera de workers e frequência efetiva da CPU não foram registrados durante a coleta histórica.

## Próximo teste controlado

A comparação proposta altera o rollout agregado de 512 para 2.048. Isso muda a duração por ambiente de 64 para 256 decisões, de 4,27 para 17,07 s a 15 Hz. Com gamma 0,999 e lambda 0,95, o fator de decaimento do GAE por decisão é 0,94905. A soma geométrica equivale a cerca de 19,6 decisões ou 1,31 s. O rollout maior muda a cobertura, os limites de bootstrap e a composição dos lotes. O impacto sobre crédito temporal depende também do crítico, da experiência coletada e do desconto. A janela de recuperação de XP observada na partida humana, tipicamente 15–20 s, motiva o teste.

O diagnóstico leve amostra `ppo-stability.jsonl` a cada 16.384 novas transições da sessão. São 32 rollouts no braço de 512 e oito no de 2.048. Registra saídas do SB3, distribuições de vantagens, recompensas do buffer com bootstrap de truncamento, retornos e valores, normas pós-clipping das atualizações Adam e distância L2 da mudança de parâmetros. Os limites de avaliação e decisão de modelos usam checkpoints com o mesmo orçamento de novas transições. [Plano de operação](TRAINING_PLAN.md)
