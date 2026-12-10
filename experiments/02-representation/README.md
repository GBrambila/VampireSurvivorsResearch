# 02 · Representation

**Question.** Does V4 retain immediate defensive information, and how do observation boundaries and the decision head affect its use?

- **Order and boundaries.** Internal permutation preserved the tested argmax actions. Selection and regional boundaries could change outputs for nearly identical physics. Regional mixing attenuated some changes and slightly reduced safe-action mass on the sampled risk states. Its sustained behavioral effect remains open. [Representation](../../reports/ppo-policy-diagnostics/REPRESENTATION_V4.md) · [Regional mixing](../../reports/ppo-policy-diagnostics/REGIONAL_MIX_V4.md)
- **Decoding.** For step 15368704 the actor's linear damage probe AUROC rose from 0.737 to 0.766 after pooling, while AUPRC fell from 0.307 to 0.284. Linear access weakened further downstream and nonlinear probes retained signal. Probe capacity and input dimension limit comparisons across layers. [Decoding](../../reports/ppo-policy-diagnostics/DECODING_V4.md)
- **Partial observability.** Holding V4 fixed while changing the internal contact lock produced different HP outcomes. That local ambiguity leaves the strategic value of memory and new policy heads open. [Ambiguity evidence](../../reports/ppo-policy-diagnostics/DECODING_V4.md#o-que-a-observação-permite-prever)

**Reproduce.** Keep the frozen states, labels, trajectory-level partitions and checkpoint identities. The **local archive** includes `runs/.worktrees/ppo-experiments-v1/reports/ppo-policy-diagnostics/decoding-v4-20261204-panel/panel.json`. Compare the same representation tap and policy mode. [Probes](../../scripts/diagnose_ppo_representation.py) · [Decoder](../../scripts/diagnose_ppo_decoding.py)

**Revisions.** `b8e65e0`, `166042e`, `90955da`. [V4 input implementation](../observation/README.md)
