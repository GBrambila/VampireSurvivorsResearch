# Contexto permanente do projeto

## Finalidade

O simulador e o JEV são projetos independentes com o objetivo comum de desenvolver uma IA capaz de jogar Vampire Survivors original em nível especialista, eventualmente superar jogadores humanos experientes e generalizar entre personagens, armas, equipamentos, inimigos e mapas.

O simulador permite desenvolver, treinar e avaliar políticas em tempo acelerado, com código, cenários e recursos próprios. Os primeiros cinco minutos de Mad Forest em modo Normal foram a referência inicial de calibração. Cada experimento define seu cenário, horizonte, algoritmo e arquitetura. As interfaces devem permitir a ampliação do conteúdo e a evolução independente das decisões de gameplay e progressão.

## Projetos e responsabilidades

| Projeto | Responsabilidades |
| --- | --- |
| **Simulador** em `C:\Projetos\VampireSurvivorsResearch\vs-simulator` | Reprodução funcional, física, colisões, combate, inimigos, ondas, progressão e equipamentos. Calibração por evidências do jogo original. Ambiente de RL, arquiteturas neurais, políticas, encoder, adaptador de observações, recompensas e hiperparâmetros. Infraestrutura de treinamento, checkpoints, continuidade do aprendizado, visualização, avaliação, benchmarks, diagnóstico comportamental e análise de fidelidade Sim-to-Real. |
| **JEV** em `C:\Projetos\jev-vampire-survivor-main\jev-vampire-survivor-main` | Instrumentação BepInEx e Unity IL2CPP, extração de informações, telemetria e gravações experimentais. Publicação e transporte de observações, bridge externo, agendamento da inferência, execução de comandos no jogo original, watchdog, `action_timeouts`, proteções operacionais e diagnóstico da execução real dos comandos. |

O simulador pode fornecer políticas, encoders e adaptadores ao bridge. O uso desses artefatos no jogo original, inclusive por comandos normais de teclado, pertence ao JEV. O trabalho neste repositório consulta o JEV em modo somente leitura. [Limites de atuação e encaminhamento](../AGENTS.md#identidade-e-limites-de-atuação)

## Arquitetura

- O núcleo headless avança em tempo de simulação. `src/vs_sim/config.py` lê e valida a configuração, `sim.py` mantém o estado e as regras e os módulos de domínio implementam combate, entidades e progressão. A CLI e os benchmarks executam o núcleo sem gráficos. O visualizador cuida do teclado e da renderização.
- `reset(seed)` reinicia estado e RNG. `step(ação, dt)` recebe um passo de tempo finito e positivo, respeita o limite do cenário e devolve um `StepResult`. `advance_ticks` repete uma ação em passos fixos até o limite solicitado ou o terminal. `result()` resume o episódio e `snapshot()` serve para comparar trajetórias. A restauração integral de um episódio exigiria também o estado do RNG e os próximos IDs, ausentes no snapshot. [Interface temporal](ROADMAP.md#interface-temporal)
- `src/vs_sim/rl.py` oferece a interface de simulação de baixo nível. `src/vs_sim/research/` implementa a observação estruturada, o encoder e a integração com políticas e ferramentas de aprendizado. A pilha neural é opcional para o núcleo e o visualizador manual. A simulação e a inferência offline são executáveis sem o checkout do JEV, bridge, DLLs ou instalação do jogo. [Instalação e uso](../README.md)

## Contratos Sim-to-Real

- A referência de integração é o **objeto decodificado** de observação. No checkout do JEV, consulte `AI_OBSERVATION_HANDOFF.md`, `contracts/ai-observation-v2.md`, `contracts/ai-observation-v1.md` e os respectivos esquemas `contracts/ai-observation.v2.schema.json` e `contracts/ai-observation.v1.schema.json`. O simulador mantém recortes reais e esquemas versionados para validação offline. [Proveniência das fixtures](../tests/fixtures/observation_contract/README.md) · [Implementação da percepção](../experiments/ppo-foundations/RL_IMPLEMENTATION_REPORT.md#percepção-e-encoder)
- A política recebe somente dados causais observáveis no jogo original, com unidades, eixos, cobertura, máscaras e estados de disponibilidade explícitos. Mantenha transporte, instrumentação, seed, RNG, agenda futura de spawns, IDs internos e origem real ou sintética fora das entradas neurais. Dados internos podem servir a diagnóstico, recompensa e validação.
- Verifique o esquema de telemetria e a especificação do tensor em `Encoder.specification()` ao validar uma política. Observações reais e sintéticas semanticamente equivalentes devem produzir as mesmas entradas neurais, inclusive as máscaras. Versione mudanças semânticas mesmo se a dimensão do tensor permanecer igual. Coordene entre os projetos as mudanças de campos compartilhados. [Encoder e compatibilidade](../experiments/ppo-foundations/RL_ARCHITECTURE_REPORT.md#contrato-da-observação)

## Princípios experimentais

- Priorize fidelidade funcional e estratégica sobre reprodução visual. Fundamente a calibração em fontes rastreáveis e medições reproduzíveis. Distinga parâmetros confirmados por evidência direta, inferidos de evidência indireta, aproximados para uso experimental e desconhecidos. Registre a justificativa e o alcance de cada valor no perfil ou no relatório técnico.
- Desenvolva incrementalmente, com desempenho headless, determinismo e modularidade como requisitos. Preserve trajetórias para a mesma configuração, seed e sequência de ações e passos de tempo. Em otimizações, verifique equivalência e meça com cargas representativas. Reaproveite ferramentas, gravações e evidências já validadas. [Metodologia](VALIDATION.md)
- Compare políticas aprendidas e referências heurísticas sob condições equivalentes. As referências da CLI servem para verificar a simulação e estabelecer baselines. Use partições distintas de treino, desenvolvimento e avaliação independente. Reserve as seeds de avaliação final para depois da seleção.
- Preserve perfis, replays, configurações efetivas, checkpoints e relatórios. Em retomadas ou migrações, registre a origem e as condições de compatibilidade. Mantenha o horizonte, o estado do treinamento, as métricas e a reprodução de cada experimento em seus manifestos, guias e relatórios.

## Onde consultar

- [AGENTS.md](../AGENTS.md) orienta a atuação do Codex. [README.md](../README.md) descreve a instalação, os perfis e o uso local.
- [GAME_SPEC.md](GAME_SPEC.md) reúne referências do jogo. [VALIDATION.md](VALIDATION.md) registra metodologia e bancadas. [ROADMAP.md](ROADMAP.md) e [FIDELITY_ROADMAP.md](FIDELITY_ROADMAP.md) registram as etapas iniciais de desenvolvimento e calibração.
- Os guias e relatórios de cada experimento ficam na respectiva revisão do simulador. Consulte os manifestos de execução em `runs/` e as análises em `reports/` no checkout ou worktree de origem.
