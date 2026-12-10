# Diretrizes do simulador Vampire Survivors

## Identidade e limites de atuação

- Trabalhe no simulador em `C:\Projetos\VampireSurvivorsResearch\vs-simulator`. Este projeto desenvolve e avalia políticas em um ambiente independente, com implementação e recursos próprios. O objetivo compartilhado com o JEV é chegar a um agente especialista no jogo original, capaz de generalizar entre personagens, armas, equipamentos e mapas. [Contexto e responsabilidades](docs/PROJECT_CONTEXT.md)
- Consulte o JEV em `C:\Projetos\jev-vampire-survivor-main\jev-vampire-survivor-main` exclusivamente para leitura, quando o ambiente permitir. Preserve seus arquivos, configurações, branches, worktrees, dependências e artefatos. Pedidos de permissão para escrita devem se limitar ao simulador.
- O JEV opera a observação e a execução no jogo original. Ao identificar um problema de sua responsabilidade, registre no relatório pertinente a evidência, o impacto no simulador ou na transferência, os arquivos e campos envolvidos, o comportamento esperado e o encaminhamento sugerido ao responsável.
- Documente e coordene com o JEV qualquer alteração em contratos compartilhados antes de adotá-la. Preserve a semântica dos campos existentes e versione mudanças incompatíveis. [Contratos Sim-to-Real](docs/PROJECT_CONTEXT.md#contratos-sim-to-real)
- Mantenha o jogo original fechado durante o trabalho do Codex. A instalação de DLLs e a operação no jogo ficam a cargo do responsável pelo ambiente real.
- Escreva e responda em português brasileiro, respeitando a terminologia técnica do projeto. ChatGPT atua no planejamento, na análise e na revisão. Codex atua na implementação, na investigação técnica, nos testes e na documentação local.

## Antes de trabalhar

- Confira a branch, os worktrees e as alterações locais. Preserve as mudanças do usuário e os worktrees usados por treinamentos ativos. Use commits descritivos, limitados à tarefa, e registre a verificação correspondente.
- Leia o contexto, as referências de mecânica, a metodologia e o histórico técnico. Confira o comportamento no código e nos testes antes de implementar. [PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) · [GAME_SPEC.md](docs/GAME_SPEC.md) · [VALIDATION.md](docs/VALIDATION.md) · [ROADMAP.md](docs/ROADMAP.md)
- Consulte o checkout principal para a edição de referência das instruções ao trabalhar em um worktree histórico. Ao criar worktrees, use a revisão técnica adequada à tarefa. Registre qualquer pendência de propagação documental que exija conciliar branches divergentes ou aguardar o fim de uma execução.
- Use o ambiente Python 3.12 validado localmente e pytest para o código do projeto. Peça aprovação antes de alterar dependências ou serviços externos. [Instalação](README.md#instalação-windows) · [Ambiente e verificações](docs/VALIDATION.md#testes-locais)

## Implementação e verificação

- Mantenha dados calibráveis na configuração. Para alterações de mecânica, registre a fonte ou medição reproduzível, a versão e a plataforma, as condições, as unidades e os casos de borda. Identifique as aproximações com sua justificativa e as lacunas como desconhecidas.
- Preserve o núcleo headless independente de Pygame, do relógio de parede, de operações de entrada e saída durante `step` e das dependências opcionais de aprendizado. Reutilize os mecanismos existentes quando atenderem ao caso.
- Preserve os contratos de `Simulation.reset`, `step`, `advance_ticks`, `result` e `snapshot`, salvo mudança prevista pela tarefa. Use o RNG da instância, desempates estáveis e passos fixos em testes de replay e desempenho.
- Execute a suíte antes e depois de alterações de código e cubra as regressões específicas pertinentes. Para mudanças exclusivamente documentais, confira a coerência das instruções, os links e o diff. [Metodologia de validação](docs/VALIDATION.md)
- Meça alterações no custo por passo com cargas headless comparáveis. Registre cenário, seed, `dt`, passos, tempo simulado, tempo de parede e ondas alcançadas. Respeite os locks de execução e as proteções térmicas e operacionais do experimento. [Desempenho headless](docs/VALIDATION.md#desempenho-headless) · [Paralelismo e monitoramento térmico](docs/RL_CPU_PARALLEL.md)

## Experimentos e artefatos

- Selecione explicitamente o cenário de treinamento ou avaliação. Preserve os perfis legados como referência de regressão. `waves_0_5min.json` é o perfil provisório do MVP. [Configuração legada](config/waves_0_5min.json) · [Perfis disponíveis](README.md#perfil-jogável-padrão)
- Reaproveite configurações, gravações, evidências e testes. Justifique qualquer repetição de trabalho validado. Preserve replays, resultados e checkpoints históricos. Use destinos próprios para novos experimentos, migrações e testes.
- Registre cenário resolvido, versões dos contratos e do encoder, seeds, parâmetros e resultados nos manifestos e relatórios do experimento. Mantenha as seeds de avaliação final reservadas até concluir a seleção de políticas. [Princípios experimentais](docs/PROJECT_CONTEXT.md#princípios-experimentais)
