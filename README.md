# Vampire Survivors Research

A simulation-first reinforcement learning project focused on developing intelligent agents capable of mastering *Vampire Survivors*.

**Long-term goal:** train an agent in a fast, functionally faithful simulator, transfer its learned behavior to the original game, and ultimately outperform skilled human players under comparable conditions.

> **Research in progress.** The simulator and PPO training infrastructure are operational. Reliable transfer to the original game and expert-level performance remain research objectives, not demonstrated achievements.

## Why build a simulator?

Training directly in a commercial game can be slow, difficult to reproduce, and expensive to scale. An independent simulator enables accelerated training, controlled experiments, deterministic replays, and systematic comparisons between policies without requiring the original game to run.

The objective is not a pixel-perfect recreation. The simulator prioritizes the mechanics that influence strategic decisions: movement, collision geometry, enemy behavior, crowd formation, weapon timing, experience collection, equipment progression, and survival. Approximation is acceptable when it does not undermine the transferability of learned behavior.

## Project architecture

The wider research project consists of two separate codebases:

| Component | Responsibility |
| --- | --- |
| **VS Simulator (this repository)** | Python-based simulation, calibration, visualization, reinforcement learning, and controlled policy evaluation. |
| **JEV / BepInEx integration** | Separate instrumentation and game bridge for collecting telemetry from the original game and supporting real-game agent validation through normal game inputs. |

```mermaid
flowchart TD
    Game[Original Vampire Survivors] --> Bridge[JEV / BepInEx bridge]
    Bridge --> Data[Telemetry and experimental calibration]
    Data --> Sim[Independent Python simulator]
    Sim <--> RL[Reinforcement learning]
    RL --> Eval[Policy evaluation and selection]
    Eval -. Planned sim-to-real validation .-> Bridge
```

The simulator can be used independently of the game bridge. Installing or launching the original game is not required for simulator training.

## Core capabilities

- Headless simulation with an optional interactive Pygame viewer.
- Seeded scenarios, deterministic replay, configurable game mechanics, and automated tests.
- Mad Forest-inspired scenarios with enemy waves, combat, experience gems, and equipment progression.
- CPU-parallel PPO training using PyTorch, Gymnasium, and Stable-Baselines3.
- Structured observations with entity-aware Deep Sets encoders, regional features, and obstacle information.
- Domain randomization to improve robustness to differences between the simulator and the original game.
- Checkpoint publication, training resumption, experiment manifests, and thermal monitoring for long-running workloads.
- Evaluation in both deterministic and stochastic inference modes, including counterfactual comparisons from restored simulation states.

## Current research

The active PPO benchmark uses a 487-second Mad Forest scenario with the Fidelity V2 physics profile. The V4 observation encoder provides 6,232 numerical features, and the movement policy selects one of nine actions (eight directions or no movement) at 15 decisions per simulated second.

Research has explored observation design, optimizer behavior, gradient clipping, curriculum learning, late-game exposure, policy retention, counterfactual action preferences, and reward shaping. Improvements are assessed across multiple evaluation panels rather than inferred from training reward alone. Several interventions have produced mixed or inconclusive results.

A current direction is **hierarchical reinforcement learning**, with independently trained specialists:

- **Farming specialist:** prioritize experience collection, combat efficiency, and progression.
- **Defensive specialist:** preserve health and survive dangerous situations while maintaining safe offensive opportunities.
- **High-level controller:** select the appropriate specialist according to the current game state.

The hierarchy is a research proposal, not a completed integrated policy. The first defensive pilot has been evaluated, with promising but mixed results across inference modes. Specialist competence and the benefits of switching between policies still need to be established.

## Getting started

The following Windows PowerShell commands are based on the simulator's documented setup. Run them from the repository root in a fresh checkout. Python 3.12.6 is the documented reference version.

```powershell
py -3.12 -m venv .venv
$Py = '.\.venv\Scripts\python.exe'
& $Py -m pip install -e ".[dev]" "pygame==2.6.1" "pytest==8.4.2"
& $Py -m pytest
```

Launch the simulator viewer:

```powershell
& $Py -m vs_sim.viewer --seed 1
```

Use **WASD** or the **arrow keys** to move and **Esc** to exit.

Run a headless simulation and benchmark:

```powershell
& $Py -m vs_sim.cli --config config/research_demo.json --seed 1 --seconds 12 --json
& $Py -m vs_sim.benchmark --config config/research_demo.json --episodes 10 --seconds 12
```

For PPO dependencies, experiment configuration, training, resumption, and thermal monitoring, consult the research guides below. Use the experiment-specific instructions rather than starting a long training run with arbitrary defaults.

## Repository overview

| Path | Purpose |
| --- | --- |
| `src/vs_sim/` | Simulation engine, configuration, CLI, viewer, and RL interface. |
| `src/vs_sim/research/` | Research environments and policy evaluation infrastructure. |
| `config/` | Scenario and experiment configurations. |
| `scripts/` | Experiment orchestration, training, diagnostics, and analysis utilities. |
| `tests/` | Automated validation and regression tests. |
| `reports/` | Research reports and diagnostic outputs. |
| `runs/` | Local experiment outputs and checkpoints, when available. |

## Research documentation

- [Game specification and reference mechanics](GAME_SPEC.md)
- [Simulation validation](VALIDATION.md)
- [Reinforcement learning implementation](RL_IMPLEMENTATION_REPORT.md)
- [PPO experiment configuration](RL_PPO_EXPERIMENTS.md)
- [CPU-parallel training and thermal monitoring](RL_CPU_PARALLEL.md)
- [Deep Sets architecture](RL_DEEP_SETS.md) and [contextualized encoder](RL_DEEP_SETS_V2.md)

Some guides describe earlier milestones; use the configuration and report associated with a particular experiment when reproducing its results.

## Experimental principles

- Prioritize functional fidelity, reproducibility, and computational efficiency.
- Distinguish measured behavior from assumptions and approximations.
- Compare policies under common scenarios, seeds, physics settings, and evaluation rewards.
- Preserve checkpoints and experiment provenance; keep final holdout data separate from development decisions.
- Assess survival, health preservation, lower-tail performance, experience and kill rates, and robustness rather than relying on a single score.
- Validate hypotheses incrementally and report negative or inconclusive results as well as successes.
- Treat simulator performance as evidence for further testing, not proof of real-game performance.

## Scope and limitations

The current benchmark does not represent the full game. Additional characters, weapons, stages, and mechanics require further implementation and calibration. Simulation-to-real differences remain a central challenge, and no claim of superhuman performance is made.

This is an independent research project and is not affiliated with or endorsed by the developers of *Vampire Survivors*. The original game and its associated intellectual property belong to their respective owners.
