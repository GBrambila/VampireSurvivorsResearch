# Human benchmarks

**Objective.** Use a recorded human trajectory to identify observed movement and mechanics, and compare them with the 315 s V2-G fresh-training policies.

**Method and results.** Compare fresh E with C and D at the same transition budget on 20 independent seeds. E survived longer, kept more HP and collected more total XP, with a smaller gain in collection rate. Safe-action recovery under radius or speed perturbations remained unconfirmed. The human recording reached 456.07 s and confirmed returns to the same gem IDs. For 13 selected episodes, median time from departure to first collection was 16.78 s. The audit found 30 native versus 42 simulated HP in the 300 s siege and offsets between published positions and physical centers. [Later calibration](../calibration/README.md)

**Limits.** The human evidence is one trajectory. Confirmed returns establish observed behavior, while their strategic value, coverage outside the camera and transfer to other conditions remain open. Fresh E is separate from V4 E1/E2.

## Original Git sources

Commit `6e94923` on `research/rl-observation-v2` holds the integrated results, fidelity audit, JEV data gaps and executable analysis. Its descendant `f7a89a5` consolidates the permanent guidelines and context. The [integrated report](../../reports/rl-human-benchmark-and-arm-e/REPORT.md), [fidelity audit](../../reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md) and [JEV data gaps](../../reports/rl-human-benchmark-and-arm-e/JEV_DATA_GAPS.md) are available at their original paths.

```text
git show 6e94923:reports/rl-human-benchmark-and-arm-e/REPORT.md
git show 6e94923:reports/rl-human-benchmark-and-arm-e/FIDELITY_REPORT.md
git show 6e94923:reports/rl-human-benchmark-and-arm-e/JEV_DATA_GAPS.md
git show 6e94923:scripts/diagnose_human_benchmark.py
git show 6e94923:scripts/diagnose_arm_e.py
git show 6e94923:tests/test_human_benchmark_diagnostics.py
git show f7a89a5:AGENTS.md
git show f7a89a5:PROJECT_CONTEXT.md
```

## Reproduction and compatibility

Use `6e94923` and the [original reproduction procedure](../../reports/rl-human-benchmark-and-arm-e/REPORT.md#reprodução-e-validação) for an exact rerun. In the **local archive**, retain `recordings/human-benchmark/` and `reports/rl-human-benchmark-and-arm-e/` together. The latter contains `comparison.json`, `fidelity-summary.json`, `kiting-maneuvers.json` and the generated figures. The fidelity audit also uses the archived `reports/rl-survival-diagnostics-v2-7m/REPORT.md`. Restore those files to their original relative paths in an isolated reconstruction and use a fresh output directory. Match the checkpoint identities, horizon and recording hashes.

The [human analysis CLI](../../scripts/diagnose_human_benchmark.py), [arm E analysis CLI](../../scripts/diagnose_arm_e.py), [summarizer](../../scripts/summarize_human_benchmark.py), [plotting CLI](../../scripts/plot_human_benchmark.py) and [fixture tests](../../tests/test_human_benchmark_diagnostics.py) retain the exact source blobs from `6e94923`. Use the [RL environment](../../docs/installation.md) for the diagnostics. Plotting additionally requires Matplotlib. The human CLI accepts an explicit `--source` recording path. Its original optional JEV checkout path is used to fingerprint provenance files if present.

The current PPO reader loads the tested archived V2-G and V4 checkpoints with their respective encoder layouts. Exact replay of the archived trajectories has a separate revision requirement. In a four-action synthetic check with the same legacy profile and seed, sampled transition metrics matched across revisions, while the pickle-based state digest differed. The current simulator includes additional serialized fields for obstacles, damage lock and wall blocking. Keep the historical simulator and diagnostics at `6e94923` wherever the protocol checks terminal hashes. The consolidated tree keeps the current state digest and PPO implementation.
