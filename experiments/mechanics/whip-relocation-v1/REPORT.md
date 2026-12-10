# Fidelidade V1 do Whip e do reposicionamento

A revisão parte de `7d9dbf1` no worktree `runs/.worktrees/ppo-experiments-v1`. Os experimentos arquivados continuam resolvendo o cenário original. Os perfis de [Whip](../../../config/forest_rl_487s_whip_v1.json), [reposicionamento](../../../config/forest_rl_487s_relocation_v1.json) e [ambos](../../../config/forest_rl_487s_whip_relocation_v1.json) permitem comparações separadas. A física e as decisões continuam a 60 e 15 Hz.

## Whip

O commit `85afdb2` aplica o crescimento linear existente de 0,10 s ao nível 1. A hitbox tem área zero na emissão, alcança 0,7625 u no primeiro passo a 60 Hz e chega à largura plena de 1,47 u no sexto passo. A emissão e o teste de colisão continuam ancorados à origem de cada golpe. Cooldown, Amount, orientação e as vidas de 216, 200 e 183 ms por faixa de nível são preservados. [Diagnóstico anterior](../whip-fidelity-sim-to-real/REPORT.md) · [Implementação](../../../src/vs_sim/attacks.py)

A interseção usa a menor distância do centro físico ao retângulo do golpe, incluindo os cantos, e o raio físico calibrado. Tipos sem curva de offset, como o 8, conservam a âncora mundial como aproximação. Nos 25 impactos pareados do diagnóstico, o retângulo nativo amostrado intersectou 12 círculos centrados na âncora, 17 com a calibração do simulador e 19 com os centros nativos amostrados. O caso 11769/210 passa de folga de +0,0656 a −0,0304 u. Esses números descrevem concordância geométrica em amostras próximas do evento. Quatro amostras permanecem 0,0018–0,0048 u além do retângulo até com o centro nativo. A cobertura do tipo 8 e a fase exata da captura limitam a comparação. [Casos reproduzidos](../../../tests/test_whip_fidelity.py) · [Diagnóstico de colisão](../whip-fidelity-sim-to-real/REPORT.md#critério-de-colisão-e-knockback)

O comportamento em dimensão zero segue a regra existente do simulador. A evidência de hits no frame da emissão continua ambígua quanto à fase em que o nativo lê a geometria. A diferença de vida nos níveis 6–8 segue registrada, com mediana nativa de cerca de 200 ms para os 183 ms simulados. A ordem de leitura da orientação e o knockback aguardam medições por passo. [Duração e viradas nativas](../whip-fidelity-sim-to-real/REPORT.md#geometria-duração-e-dano)

## Reposicionamento

Foram lidos 5.184 snapshots da sessão JEV `20261202-083353-0d5e855289ef4a47a06dd394f873cbf5`, de duas partidas de Antonio em Mad Forest. A junção por partida e frame Unity usou a posição do jogador de `input-replay.jsonl`. Em snapshots consecutivos separados por até 0,35 s, 86 saltos de pelo menos 1 u conservaram tipo, ID, HP, DeathSeed e StageEventId e ficaram sem eventos de nascimento, morte ou despawn no intervalo. A mediana entre snapshots ativos foi 0,1167 s. [Entidades](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-083353-0d5e855289ef4a47a06dd394f873cbf5/entities.jsonl>) · [Eventos](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-083353-0d5e855289ef4a47a06dd394f873cbf5/events.jsonl>) · [Posição do jogador](</C:/Program Files (x86)/Steam/steamapps/common/Vampire Survivors/BepInEx/recordings/20261202-083353-0d5e855289ef4a47a06dd394f873cbf5/input-replay.jsonl>)

| Tipo | Tipo simulado | Saltos | IDs distintos com salto | Tratamento V1 |
| --- | --- | ---: | ---: | --- |
| 3 | `EliteEnemy01` | 33 | 3 | Reposiciona o chefe das ondas iniciais. |
| 53 | `EliteEnemy02` | 18 | 1 | Reposiciona o chefe dos 300 s. |
| 8 | `GroundEnemy02` | 15 | 2 | Despawn histórico. |
| 13 | `FastEnemy01` | 10 | 1 | Despawn histórico. |
| 18 | `HeavyEnemy01` | 10 | 2 | Despawn histórico. |

Os chefes partiram de 96,0–100,9% do limite normalizado, usando as âncoras dos snapshots pareados. Os 51 retornaram ao retângulo de despawn, 46 ficaram fora da câmera e 37 caíram na faixa de spawn neste cruzamento. O salto mediano foi de 5,99 u. Os mesmos três tipos comuns também aparecem em 576 eventos de despawn próximos à periferia, com HP positivo na última amostra disponível a até dez frames do evento. A seleção nativa de quais indivíduos comuns persistem continua indeterminada. O chefe tardio `EliteEnemy01Late`, também do tipo 3, conserva a regra própria de persistência do evento de 420 s, fora da cobertura da sessão.

O critério V1 acrescenta uma lista de tipos elegíveis à rotina de remoção existente. Ao cruzar o retângulo de 10,2144 × 7,296 u pela âncora mundial, o chefe elegível recebe posição pela rotina periférica de spawn, usando o mesmo RNG com a mesma seed. A rotina usa os retângulos de 8,046 × 5,31 e 8,796 × 6,06 u e a câmera de 8,10 × 4,56 u. O corpo do chefe cabe fora da câmera no perfil V1. A posição muda no mesmo objeto, preservando ID, HP, histórico de hits e cooldown. O diagnóstico `relocated` é separado de spawns, remoções e abates. Formação, expiração e proteção espacial mantêm precedência. O retorno pela periferia e a comparação pela âncora no passo da remoção são aproximações. [Rotina](../../../src/vs_sim/encounter.py) · [Testes](../../../tests/test_enemy_relocation.py)

## Validação e desempenho

Passaram 178 testes direcionados do Whip e 250 testes após integrar as duas mudanças. A verificação final excluiu 15 casos que executam atualizações PPO em fixtures. A reprodução legada com seed 719 e ações circulares coincidiu bit a bit com a de `7d9dbf1` em 7.305 decisões, até 486,8 s. O SHA-256 `fe342aa9041c538980d41b4221178a8ba62b0efef7e05cebf6f41c0d8ab2db01` cobre estado, RNG, métricas e tensor v3 amostrados.

Na bancada headless, cada variante executou três partidas de 487 s com seeds 1101–1103, HP controlado, trechos de caminhada e combate circular, e encoder v3. Todas avançaram 29.220 ticks por partida. As taxas incluem simulação, observação e encoder em um único processo. A coluna percentual usa a mediana legada como denominador. HWiNFO registrou 58,9 °C no início, média de 71,3 °C e pico de 74,6 °C. [Amostras e temperatura](../../../reports/whip-relocation-v1/benchmark-results.json)

| Perfil | Decisões/s, mediana (mín–máx) | Variação | Ticks/s, mediana | População média |
| --- | ---: | ---: | ---: | ---: |
| Legado | 305,1 (279,6–307,8) | Referência | 1.220 | 53,9 |
| Whip V1 | 297,4 (294,7–321,9) | −2,5% | 1.189 | 54,0 |
| Reposicionamento V1 | 254,1 (251,8–259,1) | −16,7% | 1.016 | 57,4 |
| Ambos | 287,3 (248,5–291,6) | −5,8% | 1.148 | 55,1 |

- **Whip.** Por seed, a variação foi de −3,4% a +6,4%. As janelas de população fixa, com 32, 80 e 301 inimigos, também apresentaram variações nos dois sentidos. Esses ensaios não estabeleceram uma regressão consistente.
- **Reposicionamento.** A rotina de remoção com 158 inimigos e dois saltos forçados por passe levou 24,0 µs por passe, contra 20,1 µs removendo os dois. Na trajetória instrumentada da seed 1102, o tempo de parede passou de 23,57 a 27,56 s. A separação espacial respondeu por 3,42 s do acréscimo de 3,99 s. A remoção acrescentou 0,018 s. A partir de 300 s, Mantichana esteve presente em 14% das decisões no legado e em 100% com reposicionamento, aumentando a população média de 72,5 a 81,2 e o maior raio médio de 0,154 a 0,192 u. O raio controla a largura das células da separação. A carga adicional acompanha a nova composição da trajetória. [Perfil instrumentado](../../../reports/whip-relocation-v1/relocation-profile.json) · [Grade espacial](../../../src/vs_sim/spatial.py)

A bancada mede o ambiente com ações fixas e HP controlado. O custo durante PPO depende das populações que a política visitar e do paralelismo. A repetição preserva perfis e seeds e usa o lock e a proteção HWiNFO existentes.

```powershell
$Python = Resolve-Path '../../../.venv/Scripts/python.exe'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
& $Python -B reports/whip-relocation-v1/benchmark.py --project ../../.. --output runs/benchmark-fidelity-repeticao.json
```

## Transferência futura

A configuração declarativa aceita `scenario` explícito em ramificações quando o cenário resolvido apenas acrescenta as opções de fidelidade. O plano congela o novo hash e o leitor verifica se a remoção dessas opções recupera exatamente o hash da origem. O manifesto registra as adições em `experiment_run.scenario_transfer`. O mesmo encoder v3, as ações e a interface `MovementPolicy` atendem aos perfis originais e aos novos. [Experimentos PPO](../../../docs/RL_PPO_EXPERIMENTS.md#compatibilidade-da-transferência) · [Contrato do bridge](../../../docs/SIM_TO_REAL_V1.md)

O checkpoint real `g5-refine-entropy003/step-06453760` foi usado para validar os dois modos de Adam. Ator, crítico, contador de 6.453.760 passos e cursor 2.875 foram confirmados na inicialização. Para cada modo, 40 observações deram probabilidades e valores idênticos aos do modelo de origem no mesmo tensor. O modo `preserve` manteve o hash do Adam e os 144.432 passos. `reset_optimizer` produziu Adam vazio. Checkpoints temporários publicados com o cenário combinado carregaram pela `MovementPolicy`, com período de 1/15 s. Os hashes e datas de modificação dos arquivos de origem coincidiram antes e depois. A validação terminou antes de qualquer atualização da política.

Preservar Adam oferece continuidade dos momentos de atualização. Reinicializar Adam preserva ator e crítico, mas descarta momentos estimados na dinâmica original. As novas trajetórias, os tempos de dano e a pressão de inimigos podem mudar os alvos de valor. Uma comparação controlada pode partir do mesmo checkpoint e manter o restante do plano igual. A escolha fica para o próximo experimento.

Para uma futura ramificação, salve o JSON abaixo em `config/ppo-next-experiment.json` ou em outro arquivo passado a `--config`. Preencha `transfer` com `preserve` ou `reset_optimizer` antes de validar. O orçamento é múltiplo de 2.048, e a primeira avaliação usa o ambiente corrigido.

```json
{
  "format_version": 1,
  "name": "g5-fidelity-v1",
  "source_checkpoint": "runs/.worktrees/ppo-experiments-v1/runs/ppo-experiments/g5-refine-entropy003/checkpoints/step-06453760",
  "scenario": "config/forest_rl_487s_whip_relocation_v1.json",
  "output": "runs/ppo-experiments/g5-fidelity-v1",
  "transfer": "<escolha o tratamento do Adam>",
  "overrides": {
    "ppo": {"transitions": 249856},
    "evaluation_timesteps": [],
    "panel_timesteps": []
  }
}
```

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$Python = Resolve-Path '../../../.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $Python -B scripts/ppo_experiment.py validate --config config/ppo-next-experiment.json
# Comandos para execução futura, após revisão do plano validado.
& $Python -B scripts/ppo_experiment.py start --config config/ppo-next-experiment.json
& $Python -B scripts/ppo_experiment.py resume --run runs/ppo-experiments/g5-fidelity-v1
& $Python -B -m vs_sim.viewer --checkpoint runs/ppo-experiments/g5-refine-entropy003/checkpoints/step-06453760 --seed 2001 --playback-config config/forest_rl_487s_whip_relocation_v1.json
```

## Próximas medições

Uma captura de poucos contatos com os dois corpos e o `StepIndex` da interseção deve esclarecer hits limítrofes, dimensões zero, vida tardia e o efeito de um hit não letal. Para estender a regra aos comuns, a medição útil vincula a decisão de reciclagem ou despawn ao ID, à população por tipo e ao retângulo efetivo naquele passo. A amostra atual sustenta retorno à periferia, com distribuição e elegibilidade dos comuns em aberto.
