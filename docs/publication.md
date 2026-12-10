# Publication preparation

## Historical Git references

Preserve `research/rl-observation-v2` in the future publication. Its history makes the exact V2-G arm E and human benchmark revision `6e94923` and the permanent research guidelines at `f7a89a5` reachable. The original arm E protocol checks terminal hashes against the historical simulator. [Human benchmark reproduction](../experiments/human-benchmarks/README.md#reproduction-and-compatibility)

In a fresh clone of the future publication with the default `origin` remote, verify the reference and its sources.

```text
git merge-base --is-ancestor 6e94923 origin/research/rl-observation-v2
git merge-base --is-ancestor f7a89a5 origin/research/rl-observation-v2
git show 6e94923:scripts/diagnose_arm_e.py
```

## Third-party materials awaiting review

| Files | Known provenance | Review before publication |
| --- | --- | --- |
| [Observation v1 schema](../tests/fixtures/observation_contract/ai-observation.v1.schema.json) and [v2 schema](../tests/fixtures/observation_contract/ai-observation.v2.schema.json) | Copied from `contracts/` in JEV commit `069ad104fa5cf391951bfc77d827679ec72ea0aa`. [Fixture provenance](../tests/fixtures/observation_contract/README.md) | Confirm redistribution permission and any required license notice or attribution with the JEV maintainer. |
| [Live observation 0001](../tests/fixtures/observation_contract/live-0001.json), [live observation 0280](../tests/fixtures/observation_contract/live-0280.json) and [contact validation fixture](../tests/fixtures/contact_validation_v1.json) | The two observation envelopes come from a Windows recording made with JEV plugin 0.18.3. The contact fixture records a separate game session on build 1.16.111 and the original events hash. | Confirm permission to publish the captured excerpts and the scope of session metadata that may be shared. |
| [Weapon telemetry](../experiments/mechanics/data/WEAPON_TELEMETRY.json), [attribute validation](../experiments/mechanics/data/ATTRIBUTE_VALIDATION.json) and [human benchmark report](../reports/rl-human-benchmark-and-arm-e/REPORT.md) | Summaries of recorded game sessions. The weapon and attribute records share a capture described in the [attribute model](ATTRIBUTE_MODEL.md). The human report uses a separate JEV 0.18.3 session. | Confirm authorization and attribution for the derived data and reports. Review original recordings separately if their release is proposed. |
| [Mad Forest obstacle tile](../config/mad_forest_obstacles_v1.json) and [swarm calibration](../experiments/calibration/SWARM_CALIBRATION.md) | Collision geometry and spawn measurements derived from JEV game captures. The [fidelity report](../experiments/calibration/mad-forest-fidelity-v2/REPORT.md) records the obstacle capture and coordinate conversion. | Review authorization and attribution for the derived geometry and telemetry. |
| [Weapon levels](../experiments/mechanics/data/WEAPON_LEVELS.json), [passive levels](../experiments/mechanics/data/PASSIVE_LEVELS.json), [reference profile](../experiments/calibration/REFERENCE_PROFILE.md), [game specification](GAME_SPEC.md) and [map calibration](../experiments/calibration/MAP_CALIBRATION.md) | Gameplay values and references from the Vampire Survivors Wiki, Fandom, JustGameGuides and Prima Games. The weapon table also uses recorded measurements. | Review the terms and attribution for reproduced tables and documentation, and retain the recorded sources. |
