# Experiment index

Tracked evidence uses relative links. **Local archive** paths are relative to the original repository root and can be resolved through the recovery catalog. A frozen plan and checkpoint manifest identify the effective settings.

See the [branch and revision index](../docs/branches.md) for the Git references that preserve each research snapshot.

| Group | Scope |
| --- | --- |
| [Calibration](calibration/README.md) | Mad Forest profiles, measurements and fidelity limits |
| [Mechanics](mechanics/README.md) | Combat, progression, equipment and obstacles |
| [Observation](observation/README.md) | Telemetry contracts and encoder migrations |
| [PPO foundations](ppo-foundations/README.md) | Baselines, architecture, fresh training and infrastructure |
| [Human benchmarks](human-benchmarks/README.md) | Human recording, arm E comparison and JEV data gaps |
| [01 · Optimization](01-optimization/README.md) | Update equivalence, clipping and critic calibration |
| [02 · Representation](02-representation/README.md) | Observation boundaries and feature probes |
| [03 · Progressive learning](03-progressive-learning/README.md) | Refinement, temporal weighting, curriculum and retention |
| [04 · Counterfactual learning](04-counterfactual-learning/README.md) | Action preferences and evaluation guardrails |
| [05 · Hierarchical policy](05-hierarchical-policy/README.md) | Complementarity and the defensive specialist |
| [Sim-to-Real](sim-to-real/README.md) | Offline inference and live transfer questions |

## Arm E and human benchmark

The unnumbered V2-G fresh-training arms B–E used a 315-second profile. The numbered V4 arms A1–F2 used a 487-second profile and separate protocols. The [human benchmark index](human-benchmarks/README.md) links to the integrated reports and the original Observação v2 Git sources.

Preserve the `research/rl-observation-v2` reference in the future publication for exact replay and access to the original research guidance. [Publication checks](../docs/publication.md#historical-git-references)

## Archive preservation

The backup archive contains 7,666 objects, including nine recovered historical sources. The operator reported full integrity verification and a sample restore. The index audit confirmed the persisted catalog, object count, nine source hashes and restored sample. Use the local recovery catalog to map original paths to verified objects. Preserve paths used by frozen plans and keep reserved partitions bound to the original studies. [Experimental methodology](../docs/methodology.md)

## Paths used by archived analysis

The [retention audit](../scripts/analyze_ppo_retention.py) reads and hashes `RL_ARCHITECTURE_REPORT.md`, `RL_DEEP_SETS_V2_G.md` and the reports listed in `PREVIOUS_REPORTS`. The [archived evidence matrix](../reports/ppo-policy-diagnostics/retention-analysis-v4/matriz-evidencias.json) also uses relative paths under `reports/ppo-policy-diagnostics/`. The [Deep Sets V2 report](../RL_DEEP_SETS_V2.md), [obstacle migration report](../reports/obstacle-encoder-v4/REPORT.md), [infrastructure performance report](../reports/rl-infrastructure-v2/PERFORMANCE_REPORT.md) and [late weighting protocol](../reports/ppo-policy-diagnostics/LATE_EXPERIENCE_WEIGHTING_V4.md) keep the relative paths used by those sources.

The [human fidelity report](../reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md) uses its original location for the audit and its relative links to the companion notes and [swarm calibration](../SWARM_CALIBRATION.md).
