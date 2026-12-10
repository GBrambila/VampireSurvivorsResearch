# Experiment index

Reports and evidence are indexed at their original paths. Each report describes the scenario, protocol and scope of its findings. Some linked evidence belongs to the original checkout or a local run archive.

| Research line | Reports |
| --- | --- |
| Initial Mad Forest calibration | [60-second reference](../REFERENCE_PROFILE.md), [spatial calibration](../FOREST_CALIBRATED.md), [map calibration](../MAP_CALIBRATION.md), [five-minute expansion](../FOREST_EXPANDED.md), [swarm calibration](../SWARM_CALIBRATION.md) |
| Combat and progression | [Horizontal Slash](../HORIZONTAL_SLASH.md), [progression](../PROGRESSION.md), [multiple weapons](../MULTIWEAPON.md), [attributes](../ATTRIBUTE_MODEL.md) |
| PPO baselines and architectures | [First PPO experiment](../RL_IMPLEMENTATION_REPORT.md), [180-second follow-up](../RL_180S_V2.md), [315-second PPO](../RL_315S.md), [architecture diagnostics](../RL_ARCHITECTURE_REPORT.md), [Deep Sets V1](../RL_DEEP_SETS.md), [V2](../RL_DEEP_SETS_V2.md), [V2-G](../RL_DEEP_SETS_V2_G.md) |
| Fresh-training arms | [Arm D](../RL_FRESH_GAMMA999.md), [arm E setup](../RL_FRESH_ARM_E.md). The integrated arm E and human benchmark reports are indexed below. |
| Fidelity, performance and longer horizons | [Contact fidelity](../reports/rl-contact-fidelity-v1/REPORT.md), [domain randomization](../reports/rl-domain-randomization-v1/REPORT.md), [RL performance](../reports/rl-performance-v1/REPORT.md), [RL infrastructure](../reports/rl-infrastructure-v2/REPORT.md), [G5 at 487 seconds](../reports/g5-long-horizon-v1/REPORT.md), [G5 with XP 0.10](../reports/g5-long-horizon-xp010-v1/REPORT.md), [Whip fidelity](../reports/whip-fidelity-sim-to-real/REPORT.md), [relocation](../reports/whip-relocation-v1/REPORT.md), [Mad Forest fidelity V2](../reports/mad-forest-fidelity-v2/REPORT.md), [V4 obstacle encoder](../reports/obstacle-encoder-v4/REPORT.md) |
| PPO V4 optimization and representation | [Declarative PPO validation](../reports/ppo-experiments-v1/VALIDATION.md), [optimizer equivalence](../reports/ppo-policy-diagnostics/UPDATE_EQUIVALENCE.md), [representation](../reports/ppo-policy-diagnostics/REPRESENTATION_V4.md), [decoding probes](../reports/ppo-policy-diagnostics/DECODING_V4.md), [frozen policy comparison](../reports/ppo-policy-diagnostics/POLICY_COMPARISON.md) |
| PPO V4 learning studies | [Research synthesis](../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md), [progressive clipping](../reports/ppo-policy-diagnostics/PROGRESSIVE_CLIPPING.md), [late-experience weighting](../reports/ppo-policy-diagnostics/LATE_EXPERIENCE_WEIGHTING_V4.md), [authentic-state curriculum](../reports/ppo-policy-diagnostics/CURRICULUM_V4.md), [selective KL retention](../reports/ppo-policy-diagnostics/SELECTIVE_KL_RETENTION_V4.md), [counterfactual preferences](../reports/ppo-policy-diagnostics/COUNTERFACTUAL_PREFERENCE_V4.md) |
| Specialization and hierarchy | [Defensive specialist protocol](../reports/ppo-policy-diagnostics/DEF_V1.md), [hierarchy feasibility](../reports/ppo-policy-diagnostics/HIERARCHICAL_POLICY_PRELIMINARY_V4.md), [frozen-window pilot and smoke](../reports/ppo-policy-diagnostics/hierarchical-policy-v4/REPORT.md). An end-to-end switching policy requires separate evaluation. |

## Arm E and human benchmark

Read these documents from commit `6e94923` on `research/rl-observation-v2`. Their paths belong to that revision.

```text
git show 6e94923:reports/rl-human-benchmark-and-arm-e/REPORT.md
git show 6e94923:reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md
git show 6e94923:reports/rl-human-benchmark-and-arm-e/JEV_DATA_GAPS.md
```

## Archive preservation

The preservation register in the documentation worktree's ignored `runs/preservation-stage-1/` records original paths, hashes and restoration information. Physical relocation remains blocked by the independent backup of **7,657 unique contents (9.92 GiB)**, recovery of **four historical code versions** referenced by two archived V4 retention plans, and independent preservation of **five source versions** already recovered from local Git objects. Keep checkpoints, recordings, resolved configurations, reserved seed partitions and frozen manifests with their provenance.
