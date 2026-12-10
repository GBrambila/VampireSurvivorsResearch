# 05 · Hierarchical policy

**Hypothesis.** A defense policy and a farm policy might specialize in different contexts. A selector could exploit that complementarity if it transfers beyond the development states.

| Study | Method and result | Evidence |
| --- | --- | --- |
| Frozen-window complementarity | Start five policies from 24 frozen states and measure 1, 3 and 10 s windows. Freeze selection before verification. Defense and farm each won twice in four trials, short of three required. The selector passed its own check with a return delta of about +0.118 at 10 s. The joint decision failed. | [Feasibility](../../reports/ppo-policy-diagnostics/HIERARCHICAL_POLICY_PRELIMINARY_V4.md), [pilot](../../reports/ppo-policy-diagnostics/hierarchical-policy-v4/REPORT.md), [manifest](../../reports/ppo-policy-diagnostics/hierarchical-policy-v4/manifest.json), [smoke](../../reports/ppo-policy-diagnostics/hierarchical-policy-v4/smoke.json) |
| DEF-V1 specialist | Continue A1 for 41 rollouts with a penalty proportional to HP lost through damage. The main evaluation cleared both offensive floors. HP120 changed from 81.4 to 72.3 deterministically and from 85.3 to 87.15 stochastically. Mean survival declined in both modes. Evidence of defensive benefit was mixed. | [Protocol](../../reports/ppo-policy-diagnostics/DEF_V1.md), [configuration](../../config/ppo-def-v1.json) |

**Limits and reproduction.** The short windows leave switching costs and long-horizon effects untested. Match the state bank, checkpoints, development rule and verification partitions. The **local archive** holds the consolidated results.

- `runs/.worktrees/ppo-experiments-v1/reports/ppo-policy-diagnostics/hierarchical-policy-v4/summary.json`, SHA-256 `be64eb6e067da83a7712fd7a1d5c88aa410a116890bf917e24589ad1a55519ec`.
- `runs/.worktrees/ppo-experiments-v1/runs/ppo-experiments/v4-def-v1/evaluation/summary.json`, SHA-256 `8260f15c650e68b56fc9d3128c929714b0b6b375a1592f7a489a004618e2d154`.

**Revisions.** `0b4c726` feasibility, `7b1b5bf` pilot, `07b23db` DEF-V1.
