# Vampire Survivors Research Simulator

This independent simulator supports research on movement policies for Vampire Survivors. It provides a fast, deterministic headless environment for studying survival, combat, and experience collection under controlled conditions. Mad Forest in Normal mode was the initial calibration target. The research goal is to develop policies that generalize across scenarios and ultimately transfer to the original game.

<a id="instalação-windows"></a>

## Quick start

From the repository root on Windows, create an environment with Python 3.12, the version used for the documented reference runs.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e .
& $python -m vs_sim.cli --config config/research_demo.json --seconds 12 --seed 1 --policy circle --json
```

For manual play, install the viewer extra, which supplies Pygame and NumPy. Use WASD or the arrow keys to move and Esc to exit.

```powershell
& $python -m pip install -e '.[viewer]'
& $python -m vs_sim.viewer --seed 1
```

Install `.[viewer,rl]` to play PPO checkpoints. Use a Git clone with `.[dev,rl]` for the full test suite. [Installation guide](docs/installation.md)

<a id="perfil-jogável-padrão"></a>

## Simulator and reinforcement learning

- **Headless simulation.** JSON profiles define scenarios, combat, waves and progression. The CLI defaults to the legacy 300-second MVP profile. The manual viewer defaults to the 315-second attribute profile. Research scenarios are explicit, including the 487-second Mad Forest profiles used in later PPO studies.
- **Policy research.** The optional RL stack provides Gymnasium environments, Stable-Baselines3 PPO, MLP and Deep Sets policies, versioned observation encoders, checkpoint publication, evaluation and playback. [Training guide](docs/training.md) · [Evaluation guide](docs/evaluation.md)
- **Sim-to-Real.** The simulator supplies checkpoints and CPU inference. JEV is a separate project that collects telemetry and operates the bridge and actions in the original game. Local simulation and offline inference run with the simulator checkout and the applicable dependencies. [Sim-to-Real guide](docs/sim-to-real.md)

## Evidence and limits

**Confirmed within the reported protocols.** The PPO V4 audit reproduced the tested optimizer updates against Stable-Baselines3. A separate offline study reported matching actions and probabilities between official playback and the bridge inference path for a defensive PPO checkpoint. [PPO update equivalence](reports/ppo-policy-diagnostics/UPDATE_EQUIVALENCE.md) · [Offline transfer validation](docs/SIM_TO_REAL_V1.md#checkpoints-ppo-recentes-no-bridge)

**Research hypotheses and goals.** Progressive refinement, curriculum learning, retention, counterfactual preferences and hierarchical policies have separate protocols and evidence. Some checks use short restored windows with selected states. Generalization and robust live transfer remain research goals. Scenario fidelity depends on the version, platform, telemetry coverage and mechanics represented by each profile. [Experiment index](experiments/README.md) · [Experimental methodology](docs/methodology.md)

## Repository guide

| Path | Contents |
| --- | --- |
| [`docs/`](docs/README.md) | Architecture, setup, training, evaluation, methodology and transfer |
| [`experiments/`](experiments/README.md) | Index of historical research and its evidence |
| [`src/vs_sim/`](src/vs_sim) | Simulator, CLI, viewer and optional research stack |
| [`config/`](config) | Scenario and experiment profiles |
| [`scripts/`](scripts) · [`tests/`](tests) | Research tools, tests and reference fixtures |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution, validation and experiment preservation |
