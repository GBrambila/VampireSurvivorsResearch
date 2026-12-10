# Mechanics

**Objective.** Model combat, progression and movement with configurable rules and traceable evidence.

| Study | Method and evidence | Sources |
| --- | --- | --- |
| Horizontal attack, progression and multiple weapons | Exercise attack direction and timing against controlled targets. Compare XP and upgrade behavior with fixed scenarios and documented approximations. | [Horizontal attack](../../HORIZONTAL_SLASH.md), [progression](../../PROGRESSION.md), [multiweapon study](../../MULTIWEAPON.md), [benchmark](../../MULTIWEAPON_BENCHMARK.json) |
| Attributes and equipment | Validate attribute modifiers, combinations and compatibility. The default manual profile uses the resulting attribute model. | [Attribute model](../../ATTRIBUTE_MODEL.md), [profile](../../config/forest_attributes_315s.json), [weapon levels](../../WEAPON_LEVELS.json), [passives](../../PASSIVE_LEVELS.json), [validation data](../../ATTRIBUTE_VALIDATION.json) |
| Whip, relocation and obstacles | Compare attack growth, emission and physical contact, boss relocation near the active boundary and local obstruction. Each intervention has a versioned profile and controlled comparisons. | [Whip fidelity](../../reports/whip-fidelity-sim-to-real/REPORT.md), [relocation](../../reports/whip-relocation-v1/REPORT.md), [obstacles](../../config/mad_forest_obstacles_v1.json), [fidelity V2 benchmark](../../reports/mad-forest-fidelity-v2/benchmark-results.json) |

**Limits and reproduction.** Isolated hits and wave checks support specific rules. Full-run fidelity remains open. Use the reports' exact profiles and controlled inputs, including the [487 s fidelity V2 profile](../../config/forest_rl_487s_fidelity_v2.json) where applicable. [Mechanics sources](../../GAME_SPEC.md)

**Revisions.** `e1fd1e5`, `85afdb2`, `8fd0fe6`, `7f1cdb5`, `9b97d71`.
