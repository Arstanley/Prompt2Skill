---
name: gepa
description: Reflective prompt evolution with an instance-level Pareto frontier (vanilla GEPA).
---
# GEPA (vanilla)

Evolve the skill by reflect-and-rewrite: sample a candidate from the Pareto
frontier over per-task outcomes, roll it out on a minibatch, reflect on the
failures, propose an edited skill, keep it if validation improves.

When to use: strong general-purpose default for text tasks; robust when the
pool has a healthy difficulty frontier (items the target model fails).
Trade-offs: no cross-branch information flow — parallel branches repeat each
other's mistakes; whole-document rewrites can destroy unrelated sections of
long skills. X-GEPA addresses both; prefer it when budget allows.
Budget guide: meaningful movement from ~100 rollouts; 300–600 typical.
Invoke: run_optimizer(optimizer="gepa", ...).
