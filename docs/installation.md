# Installation

The package declares Python 3.11 or newer. The documented Windows reference environment uses Python 3.12.6. Run these commands from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e .
```

Install the extras needed for the task.

| Command | Use |
| --- | --- |
| `& $python -m pip install -e '.[viewer]'` | Pygame viewer |
| `& $python -m pip install -e '.[rl]'` | PPO, evaluation, offline inference and checkpoint tooling |
| `& $python -m pip install -e '.[viewer,rl]'` | Visual playback of PPO checkpoints |
| `& $python -m pip install -e '.[dev,rl]'` | Full development environment including tests and viewer |

The extras and versions are defined in [`pyproject.toml`](../pyproject.toml). Once installed, the module entry points also have console aliases `vs-sim`, `vs-view` and `vs-bench`. Use the current checkout's environment when switching between research revisions.

## Local checks

```powershell
& $python -m vs_sim.cli --config config/research_demo.json --seconds 12 --seed 1 --policy circle --json
& $python -m vs_sim.benchmark --config config/research_demo.json --episodes 3 --seconds 12
& $python -m vs_sim.viewer --config config/forest_attributes_315s.json --seed 1
```

The demo is a synthetic scenario. Choose a [documented research profile](../experiments/README.md) for any experiment whose results will be compared with historical measurements. [Reference versions and prior checks](../VALIDATION.md#testes-locais)
