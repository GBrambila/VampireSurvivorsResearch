# 01 · PPO optimization

**Question.** Did the late V4 regression arise from an optimizer or migration fault, or from valid updates that weakened behavior?

| Study | Finding | Sources |
| --- | --- | --- |
| Update and optimizer audit | Two buffers of 2,048 decisions reproduced 32 Adam steps exactly against SB3. The inspected migration weights and moments matched. The inherited Adam counter amplified early movement of new critic weights, with its effect on regression still open. | [Audit](../../reports/ppo-policy-diagnostics/AUDIT.md), [update equivalence](../../reports/ppo-policy-diagnostics/UPDATE_EQUIVALENCE.md) |
| Frozen comparison and behavioral pilot | Step 15452672 lost 69.74 s of paired deterministic survival relative to 15368704. Larger divergence and more argmax swaps also occurred in stable comparisons. Head swaps and critic probes varied across seed blocks. | [Frozen comparison](../../reports/ppo-policy-diagnostics/POLICY_COMPARISON.md), [behavior](../../reports/ppo-policy-diagnostics/BEHAVIORAL_PILOT.md), [hybrids and critic](../../reports/ppo-policy-diagnostics/CONFIRMATION_AND_CRITIC.md) |
| Selective updates and clipping | Global clipping coupled actor and critic updates. Independent clipping changed the mechanism, but complementary evaluation weakened the original apparent advantage and the longer comparison gave mixed results. | [Selective learning](../../reports/ppo-policy-diagnostics/SELECTIVE_LEARNING.md), [independent clipping](../../reports/ppo-policy-diagnostics/INDEPENDENT_CLIPPING.md), [intermediate clipping](../../reports/ppo-policy-diagnostics/INTERMEDIATE_CLIPPING.md), [confirmation](../../reports/ppo-policy-diagnostics/REPRESENTATION_V4.md#adendo--as-160-avaliações-complementares-da-parte-1) |

**Reproduce.** Pin the original checkpoint and Adam state, rollout segmentation, minibatch order and software. Frozen buffers and panels are in the **local archive** at `runs/.worktrees/ppo-experiments-v1/reports/ppo-policy-diagnostics/`. [Replay tool](../../scripts/diagnose_ppo_update_equivalence.py)

**Limits.** Equivalence covers the tested update path. Critic calibration, credit assignment and exposure remain partly unresolved. [Evidence matrix](../../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md#matriz-de-evidências)

**Revisions.** `37f5c7d`, `4800f50`, `5a1d53c`, `dc4451c`, `9dad82d`, `a899d6f`, `a6b490a`, `96fd94d`, `39691cb`.
