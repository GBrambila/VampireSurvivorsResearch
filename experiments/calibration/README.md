# Calibration

**Objective.** Build comparable Mad Forest scenarios and identify parameters supported by evidence. The studies extend the reference from 60 seconds through the five-minute siege to a 487-second horizon.

| Study | Method and finding | Sources |
| --- | --- | --- |
| First minute | Compare a movement trace and inspect world scale, camera and separation. The calibrated player speed is 0.9075 world units/s. Build and collection metadata for the trace are incomplete. | [Reference](../../REFERENCE_PROFILE.md), [spatial calibration](../../FOREST_CALIBRATED.md), [movement trace](../../tests/fixtures/movement_reference_60s.csv), [profile](../../config/forest_calibrated.json) |
| Five-minute expansion and swarms | Extend the wave schedule and include the siege in the 315 s profile. Compare timings, traversal and expiry of the early bat formations against captures. | [Expansion](../../FOREST_EXPANDED.md), [315 s profile](../../config/forest_calibrated_315s.json), [swarm study](../../SWARM_CALIBRATION.md) |
| Contact and longer horizons | Compare physical centers, contact timing and enemy HP. Contact Fidelity V1 corrected the 300 s siege discrepancy of 42 simulated versus 30 native HP. The 487 s profile uses wave tables and a longer capture. | [Contact audit](../../reports/rl-contact-fidelity-v1/REPORT.md#cerco-dos-300-segundos), [487 s calibration](../../reports/g5-long-horizon-v1/CALIBRATION.md), [source inventory](../../reports/g5-long-horizon-v1/calibration-sources.json), [profile](../../config/forest_rl_487s_v1.json) |

**Limits and reproduction.** Use each report's named profile, source build, seed, time step and tolerances. Telemetry sampling restricts attribution of instantaneous contact events. Map landmarks and obstacle geometry have separate [map](../../MAP_CALIBRATION.md) and [fidelity V2](../../reports/mad-forest-fidelity-v2/REPORT.md) records. [Validation method](../../VALIDATION.md)

**Revisions.** `e1fd1e5` baseline, `8319bb9` swarm comparison, `f6a4e55` contact fidelity, `7c5f4cb` G5 horizon.
