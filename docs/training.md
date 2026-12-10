# PPO training

Use [`scripts/ppo_experiment.py`](../scripts/ppo_experiment.py) with a format v1 JSON declaration. Install `.[rl]` and run from a Git checkout so the plan can record its source revision. Use a new output directory under that checkout's `runs/` for every new experiment. [Installation](installation.md)

In these examples, `python` means the interpreter from that environment. In PowerShell, use `& $python` if you set the variable from the installation guide.

## Validate a fresh definition

Save the following as `config/ppo-example.local.json`. Git ignores local declarations with this suffix. The example reuses the tracked 315-second experiment definition and sets an exact two-rollout budget.

```json
{
  "format_version": 1,
  "name": "ppo-example",
  "scenario": "config/forest_rl_315s.json",
  "experiment": "config/rl_ppo_315s_xp050.json",
  "output": "runs/ppo-experiments/ppo-example",
  "overrides": {"ppo": {"transitions": 1024}}
}
```

```powershell
python -B scripts/ppo_experiment.py validate --config config/ppo-example.local.json
```

Validation resolves the scenario, experiment, output and effective settings and reports thermal readiness. A continuation also checks the source checkpoint and its hashes. The tracked [G5 declaration](../config/ppo-next-experiment.json) illustrates a continuation that requires the historical checkpoint and panel referenced in the file.

## Start and resume

```powershell
python -B scripts/ppo_experiment.py start --config config/ppo-example.local.json
python -B scripts/ppo_experiment.py resume --run runs/ppo-experiments/ppo-example
```

Start and resume require fresh HWiNFO readings and acquire the shared training lock. Check the planned scenario, budget, output and sensor first. The aggregate rollout size must be divisible by the number of environments and the batch size. Use separate project paths for the editable declaration and frozen run data. The run publishes `experiment-run.json` and checkpoints. Resume uses the frozen plan and latest published checkpoint, with the run-local pointer as the default when `--run` is omitted. Branch to a new output for a changed budget or configuration.

For a continuation, record whether the transfer preserves Adam, resets it or transfers only the actor. Changes to an observation contract or encoder require a compatible migration or a fresh policy. [Full declaration format and operational requirements](../RL_PPO_EXPERIMENTS.md#formato-da-declaração-v1) · [Thermal monitoring](../RL_CPU_PARALLEL.md#monitoramento-térmico)
