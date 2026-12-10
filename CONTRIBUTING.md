# Contributing

Use a Git clone with the tracked scenarios and test fixtures. Follow the [installation guide](docs/installation.md) and install `.[dev,rl]` for the full suite. Use a separate branch or worktree for changes that could overlap with another experiment. Keep commits focused and include the validation results in the change description.

## Validation

Run the tests that cover the change. For simulator changes, run the full suite before and after the change and use a small deterministic replay to check the affected behavior. From the repository root, with the environment's Python selected, run the following commands.

```powershell
python -B -m pytest -p no:cacheprovider
python -B -m vs_sim.cli --config config/research_demo.json --seconds 12 --seed 1 --policy circle --json
```

For packaging changes, check the affected extras in an isolated environment. For documentation changes, check commands, links and the diff. Use synthetic or development seeds for smoke checks. The validation guide identifies the optional archive-dependent tests. [Validation methodology](docs/VALIDATION.md#testes-locais)

## Experimental evidence

Use an explicit scenario and a fresh output directory. Keep local experiment declarations in `config/*.local.json` and captures in `recordings/`. Preserve frozen plans, original paths, checkpoint identities, hashes and reserved seed partitions. Record the resolved scenario, contracts, encoder, source revision and seed split for each result. Include negative and inconclusive findings and record any change to the comparison conditions. [Experimental methodology](docs/methodology.md) · [Experiment index](experiments/README.md)

## Simulator and JEV

Develop and validate the simulator offline. JEV owns telemetry capture and action execution in the original game. Use its separate checkout as a read-only reference. Coordinate shared observation contract changes with the JEV maintainer and version incompatible changes. Original-game operation and DLL installation belong to the real-environment operator. [Sim-to-Real boundaries](docs/sim-to-real.md)
