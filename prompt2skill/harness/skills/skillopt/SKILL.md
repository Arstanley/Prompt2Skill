---
name: skillopt
description: Greedy skill editing with analyst-proposed targeted edits (SkillOpt).
---
# SkillOpt

Greedy loop: roll out the current skill, an analyst model proposes targeted
edit operations (insert/replace/delete spans) from success/failure traces,
apply, keep if score improves. No population, no frontier.

When to use: cheap and direct when the task is narrow and the initial skill
is already close; good at polishing formatting/procedure details.
Trade-offs: greedy — gets stuck in local optima on hard/diverse pools; no
mechanism to recover from a bad early edit.
Budget guide: 100–300 rollouts.
Invoke: run_optimizer(optimizer="skillopt", ...).
