# Architecture

The simulation owns the authoritative world state and the instance RNG. [`config.py`](../src/vs_sim/config.py) loads and validates the profile. [`sim.py`](../src/vs_sim/sim.py) advances the rules for encounters, movement, combat and progression. `Simulation.step` runs on simulation time, independently of rendering, wall-clock pacing, file I/O and optional RL dependencies.

| Interface | Purpose |
| --- | --- |
| `reset(seed)` | Reset the episode and its RNG |
| `step(action, dt)` | Apply one action over a finite positive step and return a `StepResult` |
| `advance_ticks(action, ticks)` | Repeat an action at 60 Hz and stop at the first terminal result |
| `result()` and `snapshot()` | Summarize state and compare trajectories. A snapshot alone lacks the RNG state and next entity IDs required for full restoration. |

Reproduce a trajectory by matching the resolved profile, seed, actions and time steps. The [temporal API record](../ROADMAP.md#interface-temporal) describes terminal and zero-tick behavior.

The headless [CLI](../src/vs_sim/cli.py) and [benchmark](../src/vs_sim/benchmark.py) drive the same core as the [Pygame viewer](../src/vs_sim/viewer.py). The default CLI and benchmark scenario is `waves_0_5min.json`. Manual viewer mode defaults to `forest_attributes_315s.json`. Packaged JSON profiles in [`src/vs_sim/data/`](../src/vs_sim/data) support installed use and mirror the corresponding checkout profiles in [`config/`](../config).

[`vs_sim.rl`](../src/vs_sim/rl.py) exposes the low-level environment and action IDs. [`vs_sim.research`](../src/vs_sim/research) builds the structured observation, encodes features and masks, wraps the simulator for Gymnasium, and manages PPO training, evaluation and playback. The movement policy uses nine actions, including idle and eight directions. The experiment sets the horizon and ticks per decision. Four ticks per decision at 60 Hz yield a nominal 15 Hz policy cadence. See the [observation and transfer boundaries](sim-to-real.md).
