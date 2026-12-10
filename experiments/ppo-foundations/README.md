# PPO foundations

**Objective.** Validate the offline training workflow, establish baselines and compare policies, architectures and longer horizons.

| Study | Method and finding | Sources |
| --- | --- | --- |
| PPO at 60, 180 and 315 s | The initial model reached 60 s in eight of ten held-out episodes and chose northeast on every decision. Later studies included fixed directions as baselines and monitored longer runs. The first result supports the workflow and identifies a fixed-direction strategy. | [First PPO result](RL_IMPLEMENTATION_REPORT.md#resultados-do-experimento), [monitored 180 s run](RL_MONITORING.md), [180 s repeat](RL_180S_V2.md), [315 s study](RL_315S.md) |
| Architecture and throughput | Diagnose MLP ordering sensitivity, introduce set processing and benchmark CPU collection. Preserve architecture-specific checkpoint compatibility and workload definitions. | [MLP diagnostics](RL_ARCHITECTURE_REPORT.md), [Deep Sets V1](RL_DEEP_SETS.md), [V2](RL_DEEP_SETS_V2.md), [V2-G](RL_DEEP_SETS_V2_G.md), [CPU benchmarks](../../docs/RL_CPU_PARALLEL.md), [performance study](rl-performance-v1/REPORT.md) |
| Fresh-training V2-G factorial | In 315 s runs, B/D used XP 10 and C/E used XP 0.50. B/C used gamma 0.995 and D/E used 0.999. Fresh E led C/D on the independent panel. Safe-action recovery under physics perturbations remained unconfirmed. | [Factorial](RL_FRESH_ARM_E.md), [arm D](RL_FRESH_GAMMA999.md), [integrated E audit](../human-benchmarks/README.md) |
| G5 at 487 s and declarative PPO | Record transfer and optimizer state under longer-horizon settings. Defensive reward, XP 0.10 continuation and domain randomization have separate protocols. | [G5](g5-long-horizon-v1/REPORT.md), [XP 0.10](g5-long-horizon-xp010-v1/REPORT.md), [infrastructure](rl-infrastructure-v2/REPORT.md), [checkpoint selection](../../reports/rl-infrastructure-v2/checkpoint-selection.json), [domain randomization](rl-domain-randomization-v1/REPORT.md) |

**Reproduce.** Pin the [315 s scenario](../../config/forest_rl_315s.json), [fresh E definition](../../config/rl_ppo_fresh_v2g_xp050_gamma999.json) or [G5 plan](../../reports/g5-long-horizon-v1/training-plan.json). Use the original checkpoint and command. [Declarative PPO](../../docs/RL_PPO_EXPERIMENTS.md) documents compatible runs.

**Limits.** Short-horizon results and individual training streams provide limited evidence of generalization. These lettered arms precede the numbered [V4 learning arms](../03-progressive-learning/README.md).

**Revisions.** `62a68d6`, `61fb41c`, `3259e70`, `565f72a`, `642d6d2`, `0caeb68`, `d61b8cd`, `7c5f4cb`, `cf69a23`, `718c292`.

The two relocated reports checked by the retention audit retain their source bytes. For current code paths, see the [architecture diagnostics](../../scripts/diagnose_ppo.py), [encoder](../../src/vs_sim/research/encoder.py) and [geometry migration verification](../../scripts/verify_geometry_migration.py).
