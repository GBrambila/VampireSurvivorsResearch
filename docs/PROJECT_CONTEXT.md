# Contexto do projeto

## Objetivo

Este é um simulador computacional independente para pesquisa. Os primeiros cinco minutos de Mad Forest, em modo Normal, servem como referência externa para comparação. As prioridades são fidelidade mecânica, determinismo, desempenho headless e código modular e testável. O objetivo de longo prazo é aprender uma política capaz de superar jogadores experientes e generalizar entre personagens, armas, equipamentos, inimigos, builds e mapas. A transferência para o jogo será avaliada por meio da percepção de telemetria e dos comandos normais de teclado.

## Percepção e aprendizado

- O simulador tem implementação, cenários e recursos próprios. O núcleo avança em tempo de simulação e independe da interface gráfica e da pilha neural. A revisão de física exige fonte rastreável ou medição reproduzível. Use hipóteses explicitamente configuradas quando a evidência ainda for insuficiente.
- O plugin experimental em `C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main` é uma referência de leitura. O handoff `AI_OBSERVATION_HANDOFF.md`, o contrato `contracts/ai-observation-v2.md` e os esquemas `contracts/ai-observation.v2.schema.json` e `contracts/ai-observation.v1.schema.json` definem o objeto decodificado. O simulador e a inferência devem funcionar sem esse checkout, o bridge, DLLs ou o jogo. A abertura do jogo e a instalação de DLLs são ações manuais fora deste fluxo.
- A plataforma neural recebe somente características observáveis pelos dois produtores, com escala, coordenadas, cobertura e disponibilidade explícitas. Dados de instrumentação, RNG, agendamento futuro, IDs internos e origem da amostra ficam fora da política. A validação compara os objetos aos esquemas e aos recortes registrados, e testa se valores semanticamente equivalentes geram entradas iguais no encoder.
- Restrinja o conteúdo de cada experimento mediante configuração. Preserve perfis, equipamentos e replays existentes. Compare políticas aprendidas com referências simples, sob as mesmas regras e em seeds reservadas. As referências não supervisionam as ações da rede. Mantenha resultados, lacunas de transferência e os passos para reprodução no relatório experimental.
- O perfil de aprendizagem atual cobre até 315 segundos, com movimentação aprendida e progressão externa à política. Preserve as interfaces entre simulação, observação e treinamento para ampliar mapas, equipamentos e comportamentos e permitir decisões de gameplay e progressão separadas.

## Ambiente e arquitetura

- O manifesto aceita Python 3.11 ou superior. As versões usadas para validar a Etapa 5.1 estão em [VALIDATION.md](VALIDATION.md#testes-locais).
- `src/vs_sim/config.py` lê e valida o JSON. `sim.py` contém o estado e as regras. `cli.py` oferece controles headless, `viewer.py` trata a entrada de teclado e a renderização e `benchmark.py` mede execuções headless. A suíte fica em `tests/`.
- `reset(seed)` reinicia o estado e o RNG da instância. `step(ação, dt)` avança com o passo recebido e devolve um `StepResult`. Vetores de movimento cuja norma excede 1 são reduzidos à norma 1. `result()` resume os contadores e o estado terminal. `snapshot()` registra posições, temporizadores e contagens para comparação. Ele omite o estado do RNG e o próximo ID, ambos necessários para retomar um episódio em andamento.
- O padrão da CLI e do benchmark é `dt = 1/60 s`. O núcleo aceita passos finitos positivos e limita cada chamada à duração restante. O visualizador avança em passos fixos de 1/60 s. O limite de 50 ms acumulados por frame vale para os perfis legados sem câmera calibrada quando executados fora do modo de desenvolvimento. Para reproduzir trajetórias, mantenha a configuração, a seed e a sequência ordenada de ações e de passos de tempo.

## Mecânicas do MVP

Todos os valores abaixo são parâmetros do simulador. A fonte é [waves_0_5min.json](../config/waves_0_5min.json). Consulte [GAME_SPEC.md](GAME_SPEC.md) para referências do jogo.

- O jogador começa em `(0, 0)` num plano sem obstáculos ou limites, com 100 HP, velocidade de 120 unidades/s e raio de 12 unidades. A arma provisória `nearest_target_proxy` causa 10 de dano instantâneo ao inimigo mais próximo dentro de 260 unidades, com cooldown de 1 s.
- `bat`, `zombie`, `ghost` e `skeleton` usam a mesma perseguição retilínea e o mesmo cooldown individual de contato de 0,55 s. Cada tipo tem HP, velocidade, dano, raio e XP próprios na configuração.
- O spawn usa um orçamento acumulado de `taxa × dt`, posições radiais entre 390 e 520 unidades do jogador, sorteio ponderado de tipos e um teto global de vivos. As cinco janelas de 60 s têm taxas de 1,8, 2,2, 2,7, 3,2 e 3,8 spawns/s e tetos de 70, 95, 125, 155 e 190. A composição de cada janela consta no JSON.
- Inimigos mortos deixam orbes imóveis. A coleta ocorre a até 28 unidades e o próximo nível exige `5 + 4 × nível` de XP. Subir de nível atualiza os contadores. O episódio termina por morte ou sobrevivência até 300 s.

## Resultados e pendências

A suíte inicial passou com seis testes em 0,23 s. No benchmark inicial com as seeds 1–10, política circular e `dt = 1/60 s`, foram 39.345 passos e 655,750 s simulados em 1,231 s de parede, ou 532,8× o tempo real. As partidas duraram de 52,82 s a 81,58 s e alcançaram no máximo a segunda onda. No cenário controlado com HP elevado, duas execuções com seed 1 chegaram a 300 s em 18.000 passos, com igualdade dos resultados por passo e dos snapshots finais.

- Na primeira etapa do roadmap, o temporizador passou a limitar o tempo acumulado sem inimigos e o passo passou a pular o ataque do jogador e a coleta após dano letal. Os dois casos têm testes de regressão. `damage_taken` mantém o dano nominal acumulado dos contatos processados no passo, inclusive o excedente acima do HP restante.
- Na segunda etapa, cada chamada que cruza uma fronteira de onda passou a ser dividida em subpassos. A colisão de contato e a coleta agora incluem o trajeto dentro de cada subpasso, com margem para arredondamento na tangência. Inimigos e orbes que acabaram de surgir não podem interagir retroativamente com o caminho já percorrido. A ordem de dano de contato, ataque e coleta é mantida em cada subpasso.
- A validação rejeita ações malformadas, números não finitos, pesos negativos, cooldown de arma não positivo e limiar de XP que não permite progressão. Frames de 0 ms não disparam atualizações do núcleo.
- O módulo `weapons.py` oferece seleção por proximidade e por retângulo direcional. O cenário [research_demo.json](../config/research_demo.json) exercita ataques múltiplos, rumo do jogador e três comportamentos de inimigos. Seus números são sintéticos. O JSON legado mantém seus parâmetros e comportamento padrão.
- Cada passo percorre inimigos e orbes. A arma percorre os inimigos a cada tentativa e orbes não coletados persistem. O carregamento padrão usa o JSON do checkout durante o desenvolvimento ou a cópia empacotada ao instalar a wheel. A suíte verifica a igualdade dos dois arquivos.

As diretrizes permanentes estão em [AGENTS.md](../AGENTS.md), os cenários de verificação em [VALIDATION.md](VALIDATION.md) e a ordem planejada em [ROADMAP.md](ROADMAP.md). Na revisão inicial, esta pasta e sua pasta pai estavam fora de um repositório Git.
