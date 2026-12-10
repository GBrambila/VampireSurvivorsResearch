# Roadmap de desenvolvimento

Este roteiro registra a formação do núcleo e o primeiro ciclo de aprendizado por reforço. Os experimentos iniciais de personagem, ataque horizontal e primeira onda têm um histórico próprio. [Roadmap de fidelidade](FIDELITY_ROADMAP.md) · [Contexto permanente](PROJECT_CONTEXT.md)

1. **Estabilizar o combate (concluído).** Corrigidos o acúmulo de ataques sem inimigos e o ataque e a coleta do jogador após dano letal. No perfil legado, `damage_taken` soma o dano nominal dos contatos processados, inclusive o excedente acima do HP restante. [Testes de regressão](../tests/test_sim.py)
2. **Estabilizar tempo, entradas e colisões (concluído).** Dividir passos nas fronteiras das ondas, validar entradas, detectar tangência e interseções no trajeto e usar passos fixos de 1/60 s no visualizador. A detecção de contato e coleta do perfil legado usa o trajeto dentro de cada subpasso. Inimigos e orbes recém-criados passam a interagir a partir do surgimento. A ordem de contato, ataque e coleta foi preservada. A API `step(ação, dt)` continua aceitando passos variáveis.
3. **Modularizar combate, inimigos e ondas (concluído).** Implementar armas configuráveis, ataque direcional em área, orientação por movimento e comportamentos de inimigos. Exercitar as regras com testes isolados e um cenário original em JSON. Calibração empírica de geometria, timings e distribuições de ondas segue como trabalho de validação.
4. **Validar progressão (concluído).** A coleta, o XP e a subida de nível do modelo atual têm [testes reproduzíveis](../tests/test_progression.py) para os dois perfis de configuração. Escolhas de melhoria, passivos e evoluções seguem como mudanças próprias.
5. **Medir fidelidade e desempenho a cada etapa.** Telemetria reproduzível, comparação com dois pontos públicos documentados, carga headless de 300 s, profiling e instalação por wheel foram verificados. A comparação completa das trajetórias com partidas de referência depende de séries observadas em condições equivalentes. Procedimentos e resultados em [VALIDATION.md](VALIDATION.md).
6. **Preparar integração externa (concluído).** O adaptador `vs_sim.rl.SimulationEnv` expõe observações imutáveis e ações discretas ou contínuas para replays determinísticos.
7. **Validar o primeiro ciclo neural (concluído).** O perfil experimental, a projeção v2, o ambiente Gymnasium, o PPO e a reprodução visual compõem um ciclo offline verificável. O [relatório de RL](../experiments/ppo-foundations/RL_IMPLEMENTATION_REPORT.md) registra compatibilidade, resultados e lacunas para transferência.

Os procedimentos de trabalho, validação e registro de alterações estão nas diretrizes do projeto. [AGENTS.md](../AGENTS.md)

A revisão da etapa 3 estabeleceu o contrato de retorno dos seletores e cobriu as oito direções, as bordas da área e as entradas inválidas. A adoção de novas hitboxes e padrões de ataque depende de cenários e evidências específicos.

## Interface temporal

A operação `advance_ticks(ação, ticks) -> StepResult` mantém a mesma ação por até `ticks` chamadas equivalentes a `step(ação, 1/60)`. O número de ticks é inteiro não negativo. Zero devolve o resultado atual sem consumo de tempo ou RNG. Um terminal encerra o lote e devolve o primeiro resultado terminal. Cada tick usa as regras atuais de fronteira de onda e recorte no fim do episódio.

`step(ação, dt)` conserva a semântica e a assinatura atuais. Um chamador que precise converter tempo de parede ou uma duração fracionária em ticks deve manter o saldo fora do núcleo. Os [testes](../tests/test_fixed_time.py) comparam resultados, snapshots e RNG em lotes, transição de onda, zero ticks e encerramento.
