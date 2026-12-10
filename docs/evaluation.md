# Evaluation

Use the [RL environment](installation.md) and run from the repository root. Choose the split explicitly. The CLI defaults to `evaluation`, the final split from the experiment configuration.

In these examples, `python` means the interpreter from that environment. In PowerShell, use `& $python` if you set the variable from the installation guide.

## Heuristic baseline check

```powershell
python -B -m vs_sim.research.evaluate --config config/forest_rl_315s.json --experiment config/rl_ppo_315s_xp050.json --split development --horizon 1
```

This short check exercises the reference policies. Use the full, matched horizon and observation settings for a scientific comparison.

## Published PPO checkpoint

With a compatible local run, replace `<run-directory>` with its path. The first command compares the PPO policy with the reference policies on development seeds. The second displays the run's best published checkpoint with the [viewer and RL extras](installation.md).

```powershell
python -B -m vs_sim.research.evaluate --run "<run-directory>" --which best --split development --inference deterministic
python -B -m vs_sim.viewer --run "<run-directory>" --seed 1
```

For an auditable comparison, use `--checkpoint` with a fixed published step directory instead of the mutable run selector. Add `--output` with a new JSON path to persist the evaluation report. The evaluator loads the checkpoint's scenario, encoder and experiment settings by default. Record any explicit override. Use the same settings and seeds when comparing deterministic or stochastic inference across policies.

The `independent` split selects a fixed diagnostic panel and rejects overlap with the experiment's own partitions. Keep the `evaluation` split for the declared final assessment after selection. Record survival, HP, XP and relevant behavior alongside return and aggregate scores. Report comparison uncertainty at the seed or training-stream level supported by the design. [Methodology](methodology.md)
