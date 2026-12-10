# Experimental methodology

## Design and evidence

1. State the hypothesis, target outcome, comparison and decision rule before selecting a policy. Distinguish implemented mechanisms, measurements from a particular protocol, hypotheses and future goals.
2. Record calibration provenance with game build, platform, mode, units, sampling method and uncertainty. Label parameters as measured, inferred, approximate or unknown. Compare simulator and reference traces under matched conditions. [Mechanics reference](../GAME_SPEC.md) · [Calibration and validation](../VALIDATION.md)
3. Freeze the resolved scenario, horizon, step size, action cadence, upgrades, reward, architecture, encoder, observation contract and tool versions. Record the revision, training budget, seeds, runtime and any transfer of weights or optimizer state.
4. Use development seeds for iteration and keep the independent and final partitions separate. Reserve final seeds until the comparison and selection are fixed. Match seeds and conditions between policies. Report training-stream variation separately from evaluation-seed variation where the design supports both.
5. Preserve the command, checkpoint selection, manifests, SHA-256 digests, replay evidence and results. Include survival, HP or damage, XP, encounter coverage and uncertainty alongside reward. Label a smoke run, restored window or short pilot with its actual scope.

## Reproducibility

For a behavior-preserving change, compare trajectories under the same profile, seed, actions and time steps. For a performance change, record the hardware, scenario, policy, `dt`, steps, simulated and wall time, and waves reached. Document controlled conditions such as increased HP. [Headless benchmarking method](../VALIDATION.md#desempenho-headless)

Keep original experiment paths available while frozen plans refer to them. Record the source revision and destination of any derived evidence, without rewriting the source manifest. The [experiment index](../experiments/README.md#archive-preservation) records the outstanding preservation work for moving the historical archive.
