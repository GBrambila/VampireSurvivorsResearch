# 03 · Progressive learning

**Question.** Can a continuation from the same V4 origin improve late survival while retaining early defense and offense? The synthesis compares two training streams with paired natural episodes in deterministic and stochastic modes. Its intervals quantify evaluation-seed variation conditional on those streams.

| Arms | Intervention | Findings |
| --- | --- | --- |
| A1/A2 and B1/B2 | Global clipping versus separate actor/critic clipping | A1 declined in both main-panel modes. B2 improved offense and deterministic performance in some slices, while B1 regressed stochastically. [Protocol](PROGRESSIVE_CLIPPING.md) · [Dynamics](../../reports/ppo-policy-diagnostics/LEARNING_DYNAMICS_V4.md) |
| C1/C2 | Double the contribution of late experiences to the actor update | Survival increased relative to A in the four aggregated comparisons. Main-panel stochastic reach of 315 s gained 25 percentage points while XP/min declined. Exposure moved in opposite directions across streams. [Protocol](../../reports/ppo-policy-diagnostics/LATE_EXPERIENCE_WEIGHTING_V4.md) · [Analysis](../../reports/ppo-policy-diagnostics/LATE_WEIGHTING_ANALYSIS_V4.md) |
| D1/D2 | Curriculum with restored authentic states | Late exposure increased. D1 showed strong main-panel stochastic survival at rollout 128, with less late coverage in that slice at rollout 256. D2 lost early HP while gaining XP/min in several slices. [Curriculum](CURRICULUM_V4.md) · [Analysis](../../reports/ppo-policy-diagnostics/CURRICULUM_ANALYSIS_V4.md) |
| E1/E2 | Fork D at rollout 128 and add selective early-state KL | E2 partly recovered relative to D2 final. E1 lost early HP and reach of 315 s despite higher XP/min. Lower KL alone did not establish retention. [Protocol](../../reports/ppo-policy-diagnostics/SELECTIVE_KL_RETENTION_V4.md) · [Analysis](RETENTION_ANALYSIS_V4.md) |

**Conclusion.** No arm met the historical refinement criterion on the main panel. D1 passed on the complementary deterministic slice without replication in the other slices. Sparse late exposure, reward tradeoffs and variable opportunities leave the mechanisms of credit assignment and retention partly open. [Matched comparison](../../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md#comparação-sob-o-mesmo-protocolo) · [Evidence matrix](../../reports/ppo-policy-diagnostics/retention-analysis-v4/matriz-evidencias.json)

**Reproduce.** Pin the common origin and same-stream checkpoint, weights, Adam, workers and curriculum bank. Preserve the frozen plans and evaluation partitions. The **local archive** holds `runs/.worktrees/ppo-experiments-v1/reports/ppo-policy-diagnostics/retention-analysis-v4/results.json`. The two archived KL-neutral proofs require their original source bytes, now recoverable by the SHA-256 in each plan. Use `9226ec6` and the original archive layout for exact retention analysis. [Source path compatibility](../README.md#paths-used-by-archived-analysis)

**Revisions.** `2701f20`, `b196acb`, `296ad0f`, `69cc1d8`, `3a592d4`, `8a7304e`, `cf7e635`, `9226ec6`. The [earlier fresh-training factorial](../ppo-foundations/README.md) is a separate series.
