# Consolidação da infraestrutura RL

A branch `research/rl-infrastructure-v2` parte de `f1f16e7`, que descende de `f6a4e55` e `c7797da`. O checkout principal e os worktrees históricos ficaram disponíveis para reprodução. Os dois braços novos têm como origem comum **F-best, em 2.789.888 transições**, no perfil corrigido de 315 s com encoder defensivo v3.

| Entrega | Resultado |
|---|---|
| Fidelidade | Contact Fidelity V1 e DR integrados à coleta, avaliação, checkpoints e viewer. A física histórica e a observação v2 continuam selecionáveis. |
| Observação e política | O manifesto valida a especificação semântica inteira. A V2-G mantém 268.698 parâmetros, 6.200 entradas, nove ações, 60 Hz físicos e 15 Hz decisórios. |
| Custo do PPO | O rollout em CPU reutiliza a área NumPy isolada que o SB3 produz ao amostrar. As comparações de física e rede preservaram trajetórias, métricas, pesos e Adam. |
| Avaliações | Até quatro processos de avaliação, com pesos congelados, mesmas cinco seeds de desenvolvimento e resultados na ordem original. A avaliação serial histórica continua disponível. |
| Publicação | Avaliação a cada 600 s ativos e nos marcos. Checkpoints intermediários independentes a cada 300 s ativos. `best` continua restrito ao melhor retorno avaliado. `latest` pode apontar para um ponto intermediário válido. |
| Transferência | Adaptação explícita para física corrigida e encoder v3, com hashes, contador herdado, novas transições e opção de preservar ou reiniciar Adam. A retomada tradicional verifica o contrato e o perfil originais. |
| Operação | A fila em PowerShell usa exclusão mútua compartilhada com A–F, verifica o resultado de cada braço e exige sensor atual. Os comandos de produção são manuais. |

## Decisões

- **Desempenho.** Prioridade para otimizações verificáveis. Reaproveitamos a redução de trabalho em separação e censo de Performance V1, removemos uma cópia do minibatch e paralelizamos a avaliação. Uma tentativa adicional de pré-empacotar raios na separação manteve os hashes e perdeu desempenho na maioria das janelas. A assinatura computacional e o custo de manutenção favoreceram o solver existente. [Desempenho e reprodução](../../../reports/rl-infrastructure-v2/PERFORMANCE_REPORT.md)
- **Pesos.** Na física histórica, F-best obteve 246,19 s determinísticos e 204,97 s estocásticos em 20 seeds. Na física corrigida v3 obteve 210,49 s e 202,89 s, ante 165,83 s e 166,33 s de E-latest. As condições física e observacional foram comparadas separadamente. [Seleção e fidelidade](CHECKPOINT_SELECTION_REPORT.md)
- **Estabilidade.** A regressão de F-latest também aparece em inferência estocástica. O painel congelado mostra mudança de distribuição e queda de massa segura. As métricas históricas de otimização identificam o último buffer, e a causa da regressão fica em aberto. O braço experimental altera somente o rollout, de 512 para 2.048. Recompensa, gamma, GAE, entropia, clipping, minibatch, épocas, taxa de aprendizado, DR, arquitetura, oito ambientes e seeds são comuns. [Estabilidade](PPO_STABILITY_REPORT.md)
- **Operação térmica.** A máquina forneceu CPU (Tctl/Tdie) recente num CSV de vírgula durante os ensaios. A política estrita interrompe em 90 °C, em 85 °C sustentados por 30 s ou quando a leitura se perde. O modo opcional histórico continua usando a leitura atual e avisa se a fonte fica indisponível. [Plano e comandos](TRAINING_PLAN.md)

## Adoção

Para executar os braços, use o worktree desta branch e a venv do checkout principal. A revisão contém o código consolidado e o plano completo. O checkout principal está em `6e94923` e tem alterações locais do usuário. Esse commit e a revisão isolada descendem de `40b89ff`. Uma adoção futura deve integrar as duas linhas pelo fluxo de Git do projeto. Para iniciar o treino agora, use diretamente o worktree isolado. [PowerShell e orçamentos](TRAINING_PLAN.md)

O contrato defensivo v3 continua restrito ao simulador até validação de transferência com medições do JEV. As regras de arma, gemas, integração, morte, spawns e progressão vêm do mesmo núcleo usado pelo viewer. Os estados intermediários são usados somente em bancadas. O horizonte de 315 s e os limites de calibração impedem extrapolar competência a outros mapas e equipamentos.

## Validação operacional

| Smoke isolado | Treino inicial | Retomada | Último passo publicado |
|---|---:|---:|---:|
| Longo, rollout 512 e Adam preservado | 8.192 | 512 | 2.798.592 |
| Experimental, rollout 2.048 e Adam preservado | 8.192 | 2.048 | 2.800.128 |
| Controle diagnóstico, rollout 512 e Adam reiniciado | 8.192 | | 2.798.080 |

Os dois braços preservados começaram com hashes de pesos e de Adam idênticos aos de F-best, incluindo os passos registrados no Adam e os cursores. Depois da retomada, o Adam prosseguiu por 16 atualizações de minibatch no longo e 64 no experimental, na taxa de 0,0001. Os contadores de episódios e transições registraram coleta nas duas condições de DR. A avaliação inicial teve os mesmos cinco episódios nos três smokes, descontado o cronômetro. A publicação e a retomada foram conferidas pelos manifestos, pelos pesos serializados e pelo monitor. O controle com Adam reiniciado confirma a operação alternativa e tem orçamento insuficiente para selecionar um otimizador. [Hashes, métricas e cursores](../../../reports/rl-infrastructure-v2/transfer-validation.json)

A suíte integral teve **689 testes aprovados, dois pulados e nenhuma falha**. Incluiu a integração com oito workers e DR, transferência e retomada, estabilidade das avaliações e proteção térmica. Os dois testes pulados procuram checkpoints MLP em um caminho relativo do worktree. Os dois modelos foram carregados e executados diretamente em seus caminhos históricos com o código consolidado. A execução anterior encontrou duas regressões, no uso opcional do sensor e no ponto de extensão da avaliação serial. Ambas foram corrigidas antes da suíte integral. [Verificação dos MLP](../../../reports/rl-infrastructure-v2/historical-mlp-validation.json)

Na retomada experimental, o CSV seguiu atualizando e a pré-checagem mediu 54,4 °C. As bancadas PPO consolidadas chegaram a 72,5 °C e o painel independente de maior carga chegou a 75,1 °C. A auditoria posterior conferiu 10 locks livres e os hashes dos diários, monitores, relatórios e checkpoints best/latest de A–F. Os destinos de produção seguem disponíveis para criação pela fila.

## Destinos

- [Configurações reproduzíveis](../../../reports/rl-infrastructure-v2/training-configurations.json)
- [Validação dos checkpoints](../../../reports/rl-infrastructure-v2/checkpoint-integrity.json) e [contrastes pareados](../../../reports/rl-infrastructure-v2/checkpoint-selection.json)
- [Bancadas PPO e de coleta](../../../reports/rl-infrastructure-v2/benchmark-results.json), [profiling por fase](../../../reports/rl-infrastructure-v2/profiling-results.json) e [smokes e validação final](../../../reports/rl-infrastructure-v2/transfer-validation.json)
- [Auditoria do treino A–F](../../../reports/rl-infrastructure-v2/historical-training.json) e [painéis de deriva E](../../../reports/rl-infrastructure-v2/stability-e-panel.json) e [F](../../../reports/rl-infrastructure-v2/stability-f-panel.json)
- `selection-original/`, `selection-corrected-legacy/` e `selection-corrected-defensive/` guardam os episódios comprimidos por seed e modo. Os checkpoints e logs de smoke ficam em `runs/transfer-smokes-8192/` no worktree.
