---
name: trace2skill
description: Consolidates successful rollout traces into a skill document (Trace2Skill).
---
# Trace2Skill

Collect rollout traces on training tasks, then consolidate what worked into
a skill document in a small number of distillation passes; repeat.

When to use: agentic multi-turn tasks where procedures are visible in traces
(e.g. tool-use workflows, spreadsheet editing); builds a skill from scratch
without needing a good seed. Trade-offs: needs training tasks the model can
sometimes solve (traces of pure failure teach little); consolidation passes
are coarse compared to per-failure reflection.
Budget guide: dominated by trace collection: 150–400 rollouts.
Invoke: run_optimizer(optimizer="trace2skill", ...).
