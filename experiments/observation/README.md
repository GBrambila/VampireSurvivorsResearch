# Observation

**Objective.** Validate a versioned policy observation derived from causal telemetry, including units, coverage and masks.

| Revision | Evidence and scope |
| --- | --- |
| `71467d1`, `108cc82` · Observation v2 | Compare implemented fields to recorded fixtures and validate against the local schemas. The initial report records 4,237 validated rows and an unchanged vector hash after sparse-region optimization. [Fixture provenance](../../tests/fixtures/observation_contract/README.md) · [Parity record](../ppo-foundations/RL_IMPLEMENTATION_REPORT.md#percepção-e-encoder) |
| `0caeb68`, `d6f29ad` · V2-G and defensive geometry | Version the geometry inputs and migrate supported checkpoints. The reports verify initial equivalence and optimizer state for the tested origins. [V2-G](../ppo-foundations/RL_DEEP_SETS_V2_G.md) · [Defensive transfer](../../docs/SIM_TO_REAL_V1.md) |
| `cf22227` · Encoder v4 | Add 16 obstacle distances and 16 masks, moving from 6,200 to 6,232 values. Validate migrated weights, learning on the new inputs and headless cost. The bridge masks unavailable obstacle distances. [V4 report](../../reports/obstacle-encoder-v4/REPORT.md) · [Measurements](../../reports/obstacle-encoder-v4/measurements.json) |

**Reproduce.** Match the contract and encoder specification in the checkpoint. Use the [v2 schema](../../tests/fixtures/observation_contract/ai-observation.v2.schema.json), [fixture tests](../../tests/test_observation_v2.py), or [v4 migration commands](../../reports/obstacle-encoder-v4/REPORT.md#comandos) for the corresponding revision. Migrated checkpoints stay in their original run archive.

**Open question.** Internal contact state can make outcomes differ for identical observed V4 inputs. The [representation studies](../02-representation/README.md) measure what the available inputs can still predict.
