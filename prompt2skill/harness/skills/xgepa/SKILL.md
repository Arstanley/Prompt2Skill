---
name: xgepa
description: GEPA extended with shared experience, reliability-weighted Pareto selection, and localized edits. Usually the best choice.
---
# X-GEPA

GEPA re-derived for the skill regime, adding: (1) a shared experience pool +
branch lineage injected into every reflection (rollouts are scarce — evidence
is reused, mistakes not re-proposed); (2) paired evaluation on identical
(task, replicate) cells with reliability-weighted Pareto selection (noisy
self-built validation data — low-discrimination items carry low weight);
(3) localized section edits + evidence-guided merge of complementary branches
(long skills — full rewrites destroy unrelated sections).

When to use: default choice for optimization on self-built pools; measured
advantage over vanilla GEPA is largest when validation is noisy and skills
grow long. Trade-offs: more operator LLM calls per step than vanilla.
Budget guide: 200–400 rollouts typical.
Invoke: run_optimizer(optimizer="xgepa", ...).
