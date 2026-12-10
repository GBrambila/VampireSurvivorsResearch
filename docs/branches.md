# Branches and historical revisions

Start new development from `main`. The PPO research branch uses the same organized simulator and guides. `docs/repository-organization` records the organization work.

The research snapshots keep their experiment-specific implementation and point to the evidence available in each branch. Each tag below records the exact tip before the documentation rollout. Use the commit required by a frozen protocol when it names a more specific revision.

| Branch | Preserved tag | Original tip | Evidence |
| --- | --- | --- | --- |
| `main` | `pre-organization/main` | `e1fd1e5` | [Calibration baseline](../experiments/calibration/README.md) |
| `research/ppo-experiments-v1` | `pre-organization/research/ppo-experiments-v1` | `07b23db` | [PPO V4 study index](../experiments/README.md) |
| `research/contact-fidelity-v1` | `pre-organization/research/contact-fidelity-v1` | `f6a4e55` | [Contact fidelity](../experiments/calibration/rl-contact-fidelity-v1/REPORT.md) |
| `research/domain-randomization-v1` | `pre-organization/research/domain-randomization-v1` | `c7797da` | [Domain randomization](../experiments/ppo-foundations/rl-domain-randomization-v1/REPORT.md) |
| `research/g5-long-horizon-v1` | `pre-organization/research/g5-long-horizon-v1` | `7c5f4cb` | [G5 long horizon](../experiments/ppo-foundations/g5-long-horizon-v1/REPORT.md) |
| `research/g5-long-horizon-xp010-v1` | `pre-organization/research/g5-long-horizon-xp010-v1` | `cf69a23` | [G5 XP 0.10 continuation](../experiments/ppo-foundations/g5-long-horizon-xp010-v1/REPORT.md) |
| `research/rl-infrastructure-v2` | `pre-organization/research/rl-infrastructure-v2` | `d2b0b11` | [PPO infrastructure and stability](../experiments/ppo-foundations/rl-infrastructure-v2/REPORT.md) |
| `research/rl-observation-v2` | `pre-organization/research/rl-observation-v2` | `f7a89a5` | [Human benchmark and exact arm E replay at `6e94923`](../experiments/human-benchmarks/README.md#reproduction-and-compatibility) |
| `research/rl-performance-v1` | `pre-organization/research/rl-performance-v1` | `f1f16e7` | [CPU performance](../experiments/ppo-foundations/rl-performance-v1/REPORT.md) |

Restore the matching artifacts in an isolated checkout when reproducing archived work. Keep the original paths and frozen hashes. [Archive preservation](../experiments/README.md#archive-preservation)
