# Interface externa de inferência V1

`vs_sim.research.transfer.MovementPolicy.load(Path(...))` abre um checkpoint PPO publicado e confiável em CPU. O leitor oficial confere manifesto, SHA-256 dos pesos e do cenário, layout inteiro do encoder, opções de arquitetura e mapa das ações. O carregador restaura o arquivo em memória. A transferência usa a política em avaliação, com pesos congelados e inferência sem gradientes. O formato SB3 pode desserializar objetos Python e deve vir de uma origem confiável.

`transform(observação_v2_decodificada, contato_v1)` produz o tensor com o encoder do checkpoint. `decide(tensor)` devolve a ação e as probabilidades na ordem oficial de `vs_sim.rl.Action`. A escolha é determinística por padrão. `stochastic=True, seed=...` usa o mesmo sorteio categórico da reprodução oficial. `period_s` deriva de `action_ticks × DT`. O caller externo confirma que o pacote foi recebido e decide quando aplicar a ação.

A seleção de adaptador usa a dupla versão do encoder e contrato de observação. A primeira implementação atende ao encoder 3 e a `sim_defensive_observation.v1`. Um checkpoint de outra arquitetura usa esse adaptador se a arquitetura for aceita pelo carregador oficial e compartilhar o contrato. Um novo contrato exige um adaptador explícito. Essa interface funciona com dicionários Python e tem o jogo, o UDP e a entrada de teclado fora de suas dependências.

O encoder 4 usa `sim_defensive_observation.v2` e aceita o argumento opcional `obstacles` em `transform`. O complemento ausente gera máscaras zero para as distâncias. O adaptador mantém a projeção defensiva de contato e as ações existentes. [Formato e requisitos do complemento](../reports/obstacle-encoder-v4/REPORT.md#requisitos-para-a-observação-futura-do-jev)

O adaptador recebe a projeção v2 para campos de contexto, pins e regiões. O objeto `transfer` de versão 1 acrescenta `player`, `enemies` e `priority`. Cada linha física contém centro mundial e semi-eixos. As linhas seguem a ordem dos pins v2. O adaptador acrescenta os deslocamentos de centros físicos em `defensive_xy_u` e fornece o tamanho dos corpos observado nesse instante. O encoder oficial calcula folga, velocidade relativa, velocidade radial e máscaras. Replays v2 históricos aceitam `contato=None` e deixam a folga e a projeção radial por pin indisponíveis. O jogo publica as velocidades nativas no mesmo ponto dos centros e conserva as posições dos Transforms para o censo visual.

Execute as verificações com o ambiente RL existente. Indique um checkpoint defensivo publicado para ativar a comparação com a política oficial.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:VS_SIM_TRANSFER_TEST_CHECKPOINT = '<diretório do checkpoint publicado>'
python -B -m pytest -o addopts='' -q -p no:cacheprovider tests/test_sim_to_real.py
```

O relatório de execução e a documentação completa do envelope v5 ficam no projeto JEV em `SIM_TO_REAL_V1.md` e `contracts/sim-to-real-v1.md`.

## Checkpoints PPO recentes no bridge

O checkout de transferência antigo (`eed0e96`) não reconhece `hp_potential_v1_gamma` ao
montar `RewardWeights` a partir do manifesto. A falha ocorre antes da carga da rede.
O worktree `ppo-experiments-v1` contém o leitor atualizado e incorpora o adaptador
e os testes de `eed0e96` com a mesma API pública.

Na sessão PowerShell que executa o bridge, use o `src` inteiro deste worktree.
A chamada do bridge continua sendo `MovementPolicy.load(checkpoint, stochastic=..., seed=...)`.

```powershell
$Sim = 'C:\Projetos\VampireSurvivorsResearch\vs-simulator'
$Jev = 'C:\Projetos\jev-vampire-survivor-main\jev-vampire-survivor-main\artifacts\sim-to-real-v1\jev'
$Worktree = Join-Path $Sim 'runs\.worktrees\ppo-experiments-v1'
$Checkpoint = Join-Path $Worktree 'runs\ppo-experiments\g5-refine-entropy003\checkpoints\step-06453760'
$Python = Join-Path $Sim '.venv\Scripts\python.exe'
$env:PYTHONPATH = "$(Join-Path $Jev 'bridge');$(Join-Path $Worktree 'src')"
& $Python -B -c 'from vs_sim.research import transfer; print(transfer.__file__)'
```

A validação usou o ambiente RL existente, com Python 3.12.6, NumPy 2.2.6,
Gymnasium 1.2.3, PyTorch 2.7.1+cpu e Stable-Baselines3 2.7.1.
Em `step-06453760`, o teste encontrou paridade exata das ações determinísticas e
das nove probabilidades em 100 observações simuladas. O sorteio com a mesma seed
também coincidiu. Duas amostras de gameplay em envelope v5 com contato v1
passaram pelo decodificador e pela função de inferência do bridge em memória,
com a mesma paridade. O checkpoint histórico `step-04518400` carregou nesse
mesmo worktree. Os seis testes direcionados passaram e os arquivos do
checkpoint recente conservaram seus hashes.

O G5 testado conserva o encoder v3 com 6.200 valores, cotas 32/512 e 15 Hz nominais.
O ensaio do bridge foi offline. Para gameplay ao vivo, a interface existente
continua exigindo envelope v5 com contato v1 e cotas compatíveis.
