# Fidelidade de Mad Forest com JEV v0.19.2

A revisão acrescenta dois ajustes opcionais ao perfil que já inclui o crescimento do Whip e o reposicionamento de chefes. As simulações históricas continuam resolvendo os cenários originais. O perfil combinado usa o mesmo encoder v3, física de 60 Hz e quatro ticks por decisão. [Perfil combinado](../../../config/forest_rl_487s_fidelity_v2.json) · [Revisão anterior](../../mechanics/whip-relocation-v1/REPORT.md)

## Obstáculos

A sessão `20261202-204320-351df5980d6e4c85975bf303e72efe9f` registrou quatro instâncias ativas de um tile de 20,48 × 20,48 u, sem inversão, com 64 × 64 células de 0,32 × 0,32 u. Todas as oito camadas tiveram cobertura completa dos slots, 3.024 por instância de `Walls` e 2.538 por instância de `PlayerWall`. O resumo final registrou 228 passes completos, nenhum erro de leitura e nenhum registro rejeitado. [Eventos da coleta](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-204320-351df5980d6e4c85975bf303e72efe9f/events.jsonl>) · [Guia do produtor](/C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/artifacts/sim-to-real-v1/jev/MAD_FOREST_CALIBRATION.md)

- Cada cópia contém 22 células em `Walls` e 24 em `PlayerWall`, com uma coordenada comum. As primeiras incluem células isoladas e pares adjacentes. A principal estrutura da segunda ocupa um perímetro de 2,56 × 1,60 u com abertura de 0,64 u ao sul. Os 45 retângulos distintos foram registrados com suas faces. A conversão para os eixos do simulador troca as faces de Y e usa a origem de tile `(-9,533331; -9,421670)` u em relação ao nascimento do jogador. [Geometria versionada](../../../config/mad_forest_obstacles_v1.json)
- A revisão do layout permaneceu em 1. As origens avançaram e retornaram em múltiplos de 20,48 u com as mesmas páginas de células e faces. O replay percorreu 265,86 u até 317,97 s, com posições nativas entre −13,70 e 35,76 u em X e −138,42 e −6,20 u em Y. A extensão periódica reproduz o padrão observado. O simulador consulta apenas a vizinhança varrida pelo corpo e mantém tabelas de um tile. [Replay](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-204320-351df5980d6e4c85975bf303e72efe9f/input-replay.jsonl>) · [Colisão e consulta](../../../src/vs_sim/obstacles.py)
- Após a inicialização, 84 registros de `Walls` expuseram vínculos ativos com jogadores e inimigos e 84 de `PlayerWall` apenas com jogadores. Os vínculos tinham `overlapOnly=false` e nenhum callback de processamento. Entre 13.940 centros de inimigos vivos com corpo ativo amostrados, 154 estavam em células exclusivas de `PlayerWall` e nove estavam em `Walls`. A amostragem de entidades, aproximadamente a 1 Hz, deixa em aberto o instante de entrada e as exceções por tipo ou estado. [Entidades da coleta](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-204320-351df5980d6e4c85975bf303e72efe9f/entities.jsonl>)
- O replay sustenta o uso da caixa delimitadora (AABB) contra as faces. No frame 4440, o jogador pressionou para sul e ficou parado contra a extremidade de um par em `Walls`, com 0,01222 u de folga pelo critério círculo-retângulo. A resolução varre X e Y, usa o centro e o raio físico calibrados e impede que a separação empurre um inimigo por uma face. Spawns, teletransportes, gemas e ataques mantêm suas regras. Um corpo nascido já sobreposto pode sair, sem sorteios extras de spawn.
- A comparação de 18.719 passos isolados partiu da posição e da velocidade pré-física registradas. Entre 629 passos com desvio livre ou ajuste de colisão acima de 0,0002 u, a mediana do erro caiu de 0,01511 para 0,000010 u. O modelo ficou abaixo de 0,0002 u em 439 casos, ante três em movimento livre. O P95 residual de 0,01001 u limita a equivalência em cantos e na fase do corpo. Quatro passos do replay viraram testes. [Testes de contato](../../../tests/test_forest_obstacles.py)

O viewer consulta os mesmos retângulos da física. Azul indica `Walls`, marrom indica `PlayerWall` exclusivo. As direções bloqueadas no último passo aparecem no campo existente `base.player.blocked_sides`. A velocidade zera no eixo bloqueado, como nos frames 1928 e 3431 de `weapon-diagnostics.jsonl` da primeira sessão. O contrato do bridge fornece `solid_bodies=null` para esse caminho, e o encoder v3 não lê a lista de lados bloqueados. A política percebe o movimento resultante e as posições das entidades. O mapa de diagnóstico permanece fora do vetor neural. [Projeção da observação](../../../src/vs_sim/research/observation.py) · [Observação no bridge](/C:/Projetos/jev-vampire-survivor-main/jev-vampire-survivor-main/artifacts/sim-to-real-v1/jev/bridge/vampirejev/ai_observation.py:92)

## Whip

A sessão `20261202-205826-6e6f3222921747d5827921f1c2d933d3` habilitou `WhipCalibration`. Foram confirmados 44 disparos e 58 golpes, 30 no nível 1 e 28 no nível 2. Os 52 impactos têm par por `collision_id` e interseção círculo-retângulo com os corpos nativos. A menor folga em módulo foi 0,00013 u. O crescimento chega a aproximadamente 1/6 da largura no primeiro passo positivo e à largura plena em cerca de 0,10 s. [Diagnóstico de armas](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-205826-6e6f3222921747d5827921f1c2d933d3/weapon-diagnostics.jsonl>)

- As 14 emissões adicionais ocorreram 100,00–116,67 ms após o primeiro golpe, com lado oposto à orientação na própria emissão. As sequências 35, 37 e 43 tiveram inversão entre golpes e ambos ficaram do mesmo lado. A associação usou `prior_fire_candidate_id`, ordem dos eventos e inputs do mesmo frame. Entre 57 golpes com pose de emissão, o centro ficou a ±0,64 u em X da origem publicada e a 0,16 ou 0,32 u acima, conforme o índice. O centro no mundo variou no máximo 0,000001 u durante a vida amostrada. O simulador já reproduzia essas regras. [Inputs da coleta](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-205826-6e6f3222921747d5827921f1c2d933d3/input-replay.jsonl>)
- Os projéteis 18 e 57 atingiram no frame de emissão com largura e altura iguais a zero, um índice físico após `pool_return`. O ponto estava 0,02110 e 0,04266 u dentro do círculo alvo, respectivamente. A opção `whip_emission_contact` usa a interseção existente no instante simulado de emissão, mesmo com dimensões zero. O efeito cobre os casos observados sem alterar timer, orientação, reancoragem, crescimento ou regra de um dano por alvo. [Perfis e testes](../../../tests/test_whip_fidelity.py) · [Implementação](../../../src/vs_sim/attacks.py)
- Todos os impactos foram letais no registro. A fase exata da leitura de orientação no mesmo passo, o knockback após hits não letais e a duração de nível 6–8 continuam em aberto. A coleta de nível 1–2 sustenta a correção pontual e preserva as demais propriedades nesse perfil.

## Validação e desempenho

Passaram 128 testes direcionados em 15,26 s. Cobrem repetição e retorno a coordenadas negativas, quatro faces, danos de contato junto à parede, células exclusivas e compartilhadas, abertura da estrutura, renderização em superfície offscreen, observação v2/v3, Whip e reposicionamento V1, transferência e paridade de inferência. O viewer abriu os dois modos do perfil combinado, manual e com checkpoint, usando o driver SDL dummy. O replay histórico com seed 719 manteve o SHA-256 `fe342aa9041c538980d41b4221178a8ba62b0efef7e05cebf6f41c0d8ab2db01` até 486,8 s. A execução ampla inicial acionou também fixtures PPO temporárias. As verificações finais e os ensaios com checkpoints reais dispensaram atualizações de pesos.

A bancada usa o Ryzen 5 5600, um processo com uma thread numérica, encoder v3 e seeds 1101–1103. Cada trajetória usa HP controlado e 29.220 ticks em 487 s, alternando direção sustentada com combate circular. As janelas fixam quantidade, espécies e tamanho inicial da horda para distinguir o custo computacional das mudanças de trajetória. A bancada verifica o lock compartilhado e o HWiNFO estrito. [Bancada](../../../reports/mad-forest-fidelity-v2/benchmark.py)

A medição anterior às alterações em `8fd0fe6` deu 295,3 decisões/s, com faixa de 287,6–301,2. A base intercalada, usada no denominador abaixo, repetiu os mesmos resultados físicos e variou de 278,7 a 289,6 decisões/s. A bancada final registrou 54,8 °C no início, 68,0 °C em média e 69,6 °C de pico. [Amostras e ensaio instrumentado](../../../reports/mad-forest-fidelity-v2/benchmark-results.json)

| Perfil | Decisões/s, mediana (mín–máx) | Variação | Ticks/s, mediana | Mediana da população média |
| --- | ---: | ---: | ---: | ---: |
| Base Whip + reposicionamento V1 | 281,6 (278,7–289,6) | Referência | 1.126 | 54,8 |
| Contato na emissão | 278,1 (270,9–286,4) | −1,2% | 1.113 | 55,5 |
| Obstáculos | 251,3 (247,0–261,8) | −10,7% | 1.005 | 59,5 |
| Contato na emissão + obstáculos | 262,8 (255,0–265,0) | −6,7% | 1.051 | 59,2 |

- **Whip.** A variação pareada foi de −6,4% a +1,7%. A bancada anterior à simplificação da consulta de paredes deu +2,6% pela mediana. A troca de sinais entre pares e rodadas não indica uma regressão consistente por contato na emissão.
- **Obstáculos.** As trajetórias ficaram com 4,7 inimigos adicionais em média pela diferença das medianas e registraram de 886 a 1.011 abates, ante 632 a 721. As janelas com 32, 80 e 301 inimigos variaram de −4,4% a +3,6% no tempo por decisão, incluindo observação e encoder. A consulta final evita construir tuplas e reescrever posições quando o corpo passa livre. Os resultados físicos coincidiram com os da primeira versão da consulta nessas trajetórias.
- **Custo direto.** Na seed 1101 instrumentada, o tempo total passou de 26,59 para 29,67 s. As 1.797.566 consultas de parede somaram 1,55 s, com 108.812 correções. A separação passou de 12,33 para 12,50 s. A rotina de acerto do Whip passou de 0,31 para 0,40 s, com mais golpes ativos na trajetória. O restante reúne outras alterações de carga e a instrumentação. A bancada mede simulação e observação, sem estimar throughput do PPO paralelo.

## Operação

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$Python = Resolve-Path '../../../.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $Python -B -m vs_sim.viewer --config config/forest_rl_487s_fidelity_v2.json --seed 2001 --hitboxes
& $Python -B -m vs_sim.viewer --checkpoint runs/ppo-experiments/g5-fidelity-xp020-origin/checkpoints/step-07305728 --playback-config config/forest_rl_487s_fidelity_v2.json --seed 2001 --hitboxes
```

Para ramificar um checkpoint, declare `scenario: "config/forest_rl_487s_fidelity_v2.json"` no JSON declarativo, apontando `source_checkpoint` à origem e `output` a uma execução nova. Use `transfer: "preserve"` para manter o Adam ou `"reset_optimizer"` para iniciar Adam com os mesmos pesos de ator e crítico. O cenário muda o trânsito do jogador, o contato e a exposição das hordas, com efeito esperado nos alvos de valor. A escolha do Adam pertence ao futuro experimento. Rode `scripts/ppo_experiment.py validate --config <arquivo>` antes de iniciar manualmente. O manifesto incorpora o tile resolvido, a opção do Whip e o hash do cenário de origem em `experiment_run.scenario_transfer`. O carregamento de checkpoint usa esses dados sem depender de arquivos do JEV. [Configuração declarativa](../../../docs/RL_PPO_EXPERIMENTS.md#compatibilidade-da-transferência)

O teste de transferência partiu de `g5-fidelity-xp020-origin/step-07305728`. Os dois modos mantiveram pesos, 7.305.728 transições, cursor 3.076 e inferência de ator e crítico idêntica em 40 tensores do perfil novo. O modo `preserve` manteve o hash e os 157.744 passos do Adam. O modo `reset_optimizer` iniciou Adam vazio. Duas publicações temporárias carregaram pela `MovementPolicy` com 6.200 campos, 268.698 parâmetros e 15 decisões/s. Os hashes e datas de modificação de manifesto e pesos de origem coincidiram antes e depois. O dry-run aceitou 249.856 transições adicionais em 122 rollouts e projetou o passo 7.555.584.

Exemplo de configuração para validar depois de escolher como tratar o Adam. Salve em um JSON novo no diretório `config/`.

```json
{
  "format_version": 1,
  "name": "g5-mad-forest-fidelity-v2",
  "source_checkpoint": "runs/.worktrees/ppo-experiments-v1/runs/ppo-experiments/g5-fidelity-xp020-origin/checkpoints/step-07305728",
  "scenario": "config/forest_rl_487s_fidelity_v2.json",
  "output": "runs/ppo-experiments/g5-mad-forest-fidelity-v2",
  "transfer": "preserve",
  "overrides": {
    "ppo": {"transitions": 249856},
    "evaluation_timesteps": [],
    "panel_timesteps": []
  }
}
```

O exemplo demonstra a sintaxe de `preserve`. Os dois modos foram testados e a escolha precisa ser declarada na configuração da nova execução. Para reproduzir as medições de desempenho com o HWiNFO em gravação, inclua o worktree no `PYTHONPATH` temporariamente.

```powershell
& $Python -B scripts/ppo_experiment.py validate --config config/ppo-mad-forest-fidelity-v2.json
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
& $Python -B reports/mad-forest-fidelity-v2/benchmark.py --project ../../.. --output runs/benchmark-fidelity-v2-repeticao.json
```

## Medições restantes

A resolução por eixos e o offset constante dos jogadores são aproximações. Uma captura curta por passo em cantos, com os AABBs do jogador e de um inimigo antes e depois da colisão e as faces aceitas, esclareceria a diferença de até um passo de movimento. A amostra de inimigos não permite determinar quando condições especiais ignoram paredes ou como o spawn rejeita sobreposições. Para o Whip, um alvo que sobreviva a um hit com knockback permitiria medir deslocamento e duração do efeito. Nenhuma dessas lacunas interfere no carregamento dos checkpoints históricos.

## Integridade das fontes

| Sessão ou checkpoint | Arquivo | SHA-256 |
| --- | --- | --- |
| JEV `204320` | `events.jsonl` | `f2646786d2c82c5edec21e11189dd9a523334f109b9eae9b74500d19ebfc1e27` |
| JEV `204320` | `input-replay.jsonl` | `ffc5e8068d8782e7288bb7a012ddb05feed6ac2ff9961590848562fb377c52ff` |
| JEV `204320` | `entities.jsonl` | `bafdb76f816aab96940b87f5f29655f623f88f2e8c2e53550e5870fcd17523ea` |
| JEV `205826` | `weapon-diagnostics.jsonl` | `d5dbb5e5483a9208d6ce48ec72f94ea4de1ecf2f8c86fdf5305222caae997785` |
| JEV `205826` | `input-replay.jsonl` | `133113f43a3f6991124716f6a83eb0e7ead6f2ad2eb74d00b44a4d8df2a6a681` |
| `step-07305728` | `manifest.json` | `9d37b0268793ee42a0a1a7de597e6e00ed44d95bb3dba8083f2e1f2374a3c7c5` |
| `step-07305728` | `model.zip` | `28221fb39becd7d1e04375ac6c8db9721471b8caa9680e442d59c0c4333e6bfb` |
