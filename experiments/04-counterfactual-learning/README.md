# 04 · Counterfactual learning

**Hypothesis.** Preferences on authentic states could teach the actor to avoid immediate damage when another action preserves offensive and collection outcomes.

**Method.** Freeze matched four-tick action pairs split by trajectory. F1/F2 continue their V4 A1/A2 controls for 41 rollouts. Compare archived test preferences and paired natural play under common reward and physics. Guardrails cover early HP and deaths, XP/min, kills/min, survival P10, reach of 315 s and return. Preparatory checks verified the neutral control, gradient direction and restart. [Protocol](../../reports/ppo-policy-diagnostics/COUNTERFACTUAL_PREFERENCE_V4.md) · [Support](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/data-support.json) · [Pairs](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/pairs.json) · [Preflight](../../reports/ppo-policy-diagnostics/counterfactual-preference-v4/preparatory-validation.json)

**Result.** The archived decision failed in both streams. Test dominated-action mass increased by about 1.08 and 0.85 percentage points for F1 and F2 respectively, against a required reduction. F2 met the behavioral checks in both modes. Its mode-averaged HP120 delta was +11.95 with a paired interval crossing zero. F1 failed multiple behavioral checks. The result did not support expansion.

**Limits and reproduction.** Four-tick labels leave the strategic value of those choices over longer windows open. Use the frozen plan, checkpoints and controls in the [manual protocol](../../reports/ppo-policy-diagnostics/COUNTERFACTUAL_PREFERENCE_V4.md#execução-manual-em-powershell). The **local archive** result is `runs/.worktrees/ppo-experiments-v1/runs/ppo-experiments/v4-counterfactual-preference-41/evaluation/summary.json`, SHA-256 `1ffbca01d0dfd5ab57b351169799770b1745d21e415d3bc9ad4cdcc72ae29bd7`. F1/F2 are V4 continuations, separate from the F comparison proposed for fresh E in the earlier V2-G report.

**Revision.** `f2a7bf0` records the frozen protocol and executable study.
