# Sim-to-Real

The simulator develops and evaluates policies offline. JEV owns telemetry capture, the external bridge, inference scheduling, watchdogs and action execution in the original game. The integration boundary is the decoded observation object. The simulator keeps versioned schemas and selected real fixtures for offline tests. [Fixture provenance](../tests/fixtures/observation_contract/README.md)

Install `.[rl]` in the simulator environment for CPU inference. From the simulator checkout, use the following command to check which module Python loads. [Installation](installation.md)

```powershell
python -B -c "from vs_sim.research import transfer; print(transfer.__file__)"
```

## Observation and policy

Use only causal information observable at decision time and document units, axes, coverage and masks. Keep transport and instrumentation metadata, seeds, RNG, future spawns, internal IDs and source labels outside neural inputs. Equivalent decoded observations from the simulator and the game should produce equivalent features and masks. Check the observation schema and `Encoder.specification()` together. Coordinate changes with the JEV owner and version semantic changes even when tensor dimensions stay the same.

The CPU interface in [`vs_sim.research.transfer`](../src/vs_sim/research/transfer.py) loads a trusted, published PPO checkpoint with `MovementPolicy.load(path)`. It validates the checkpoint and selects an adapter from its encoder version and observation contract. `transform(observation, contact)` encodes a decoded observation and optional contact data. Encoder v4 also accepts an optional `obstacles` argument and masks obstacle distances when they are unavailable. `decide(vector)` returns the action and probabilities. The bridge owns the timing and application of that action. [Interface details and compatibility](../SIM_TO_REAL_V1.md) · [Obstacle channels](../reports/obstacle-encoder-v4/REPORT.md#requisitos-para-a-observação-futura-do-jev)

## Evidence and open questions

Historical offline validation reported parity for a defensive v3 checkpoint over 100 simulated observations and two recorded envelopes in the bridge harness. This establishes agreement for those inputs. Live reliability, calibration across scenarios and useful coverage of the v4 obstacle channels require separate evidence. Compare geometry, clock alignment, entity coverage and missing-data behavior under the intended deployment conditions. [Offline validation record](../SIM_TO_REAL_V1.md#checkpoints-ppo-recentes-no-bridge)
