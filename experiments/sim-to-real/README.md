# Sim-to-Real

**Objective.** Verify that compatible telemetry produces equivalent features and actions through offline inference. Identify fidelity and observability gaps that can affect transfer to the original game.

| Study | Method and evidence | Sources |
| --- | --- | --- |
| Defensive CPU inference | Compare the official playback path and JEV bridge harness for a defensive checkpoint. The study found matching actions and nine probabilities on 100 simulated observations, matching seeded stochastic inference and parity in two sampled captured envelopes. | [Offline validation](../../docs/SIM_TO_REAL_V1.md#checkpoints-ppo-recentes-no-bridge), [adapter](../../src/vs_sim/research/transfer.py), [interface tests](../../tests/test_sim_to_real.py) |
| Contact and Whip fidelity | Match body centers and damage events, then test contact, timing and hit geometry in controlled scenarios. The human audit identified siege HP and physical center discrepancies relevant to defensive interpretation. | [Human benchmark](../human-benchmarks/README.md), [offline contact checks](../calibration/rl-contact-fidelity-v1/REPORT.md#verificações-offline), [Whip](../mechanics/whip-fidelity-sim-to-real/REPORT.md) |
| V4 obstacles | Verify migrated channels and document what the bridge must supply. Explicit masks represent missing distances. | [Obstacle requirements](../../reports/obstacle-encoder-v4/REPORT.md#requisitos-para-a-observação-futura-do-jev), [measurements](../../reports/obstacle-encoder-v4/measurements.json) |

**Reproduce.** Use a trusted published checkpoint and match its resolved scenario, encoder and action cadence. Compare the decoded telemetry, tensor, masks and actions for the same inputs. Keep JEV capture and bridge revisions with the test fixtures. [Transfer guide](../../docs/sim-to-real.md) · [Fixtures](../../tests/fixtures/observation_contract/README.md)

**Limits.** The offline findings apply to the tested checkpoint and inputs. Coverage of obstacle data, latency, dynamic contacts, action timing and generalization require evidence in the intended live conditions.

**Revisions.** `6e94923`, `f6a4e55`, `e5cbebf`, `cf22227`.
