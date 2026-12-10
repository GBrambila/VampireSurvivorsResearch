# Diretrizes do vs_mad_forest_sim

## Escopo

- Desenvolva um simulador independente para pesquisa, com código, cenários e recursos próprios. Use os primeiros cinco minutos de Mad Forest como referência externa de comparação.
- Priorize fidelidade, execução headless rápida, determinismo e código modular, testável e expansível.
- Mantenha aprendizado por reforço e suas dependências opcionais fora do núcleo. As políticas da CLI servem como referências de execução e verificação.
- Use `docs/PROJECT_CONTEXT.md` para o contrato com a telemetria e os limites de observação da política. Trabalhe com o plugin somente para leitura e não abra o jogo nem instale DLLs automaticamente.
- Escreva a documentação e responda em português brasileiro.

## Antes de implementar

- Consulte `docs/PROJECT_CONTEXT.md`, `docs/GAME_SPEC.md`, `docs/VALIDATION.md` e `docs/ROADMAP.md`. Use o contexto como ponto de partida e confira o comportamento no código e nos testes.
- Use o ambiente Python 3.12 verificado neste workspace, documentado em `docs/VALIDATION.md`. Siga as convenções do código existente e use pytest para testes do projeto.
- Peça aprovação antes de alterar dependências ou fazer mudanças em serviços externos. Quando houver um repositório Git, use commits descritivos e associe cada correção à verificação correspondente.

## Fidelidade e parâmetros

- Trate a configuração atual em `config/waves_0_5min.json` como aproximação do MVP. Mantenha essa indicação enquanto houver valores provisórios.
- Use parâmetros do jogo de referência somente com fonte rastreável ou medição reproduzível. Registre a versão e a plataforma, as condições relevantes, as unidades e o método de medição. Marque lacunas como desconhecidas.
- Aproximações configuráveis podem sustentar uma primeira implementação jogável. Identifique-as como provisórias, registre sua justificativa e mantenha distinta a evidência documental.
- Mantenha dados calibráveis na configuração. Ao alterar ondas, combate, colisões, coleta ou XP, registre a evidência que sustenta a mudança e os casos de borda relevantes.

## Núcleo e interfaces

- Preserve o núcleo headless independente de Pygame, do relógio de parede e de operações de entrada e saída durante `step`. Deixe a leitura e a validação de configuração em `config.py`, as políticas de execução na CLI e a entrada de teclado e a renderização no visualizador.
- Preserve o determinismo para a mesma configuração, seed e sequência ordenada de ações e passos de tempo. Use o RNG da instância para eventos simulados e defina desempates estáveis. Use um `dt` fixo em testes de reprodução e comparações de desempenho.
- Preserve os contratos de `Simulation.reset`, `step`, `result` e `snapshot` e o comportamento das entradas existentes, salvo quando a tarefa solicitar sua alteração. Reutilize as estruturas atuais quando preservarem a correção.
- Mantenha as alterações limitadas à tarefa. Em análises e mudanças de documentação, preserve o comportamento da simulação.

## Verificação

- Execute a suíte antes e depois de alterações. Cubra regressões específicas de determinismo, transições de onda, limites de spawn, temporizadores, colisões ou encerramento quando a suíte atual deixar o caso descoberto.
- Meça o desempenho headless em cenários comparáveis quando alterar o custo por passo. Registre seed ou intervalo de seeds, `dt`, passos, segundos efetivamente simulados e tempo de parede. Confira se a carga medida alcança as ondas que se pretende comparar.

Execute os comandos na raiz do projeto, com Python 3.11 ou superior e a instalação editável descrita no `README.md`. O extra `dev` inclui as dependências de testes e do visualizador.

```powershell
python -m pytest
python -m vs_sim.benchmark --episodes 10 --seconds 300
python -m vs_sim.cli --seconds 300 --seed 1 --policy circle --json
python -m vs_sim.viewer --seed 1
```

## Perfil jogável atual

- O visualizador abre `forest_attributes_315s.json` por padrão. Consulte `docs/ATTRIBUTE_MODEL.md` para esse perfil e `experiments/calibration/REFERENCE_PROFILE.md` para o cenário legado `mad_forest_reference.json`.
- Use `config/forest_rl_315s.json` explicitamente no experimento de movimentação. Registre as versões dos contratos e do encoder, o cenário resolvido, as seeds e os resultados fora do contexto permanente.
- Priorize calibração e implementação concreta das mecânicas de referência. Preserve os perfis legados como regressão. A ausência de medição não impede hipóteses configuráveis claramente rotuladas.
