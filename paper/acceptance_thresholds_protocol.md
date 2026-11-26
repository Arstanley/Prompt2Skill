# Stricter acceptance sensitivity

Authorized on 2026-11-10: Qwen3-32B on SQuAD and SearchQA, one optimization
seed per condition, using all eight available A100-80GB GPUs. GPT-5.5 remains
the reflector. The user authorized no incremental reflector spending cap;
the existing shared-account $1,450 ceiling and $10 headroom remain in force.

## Clarifying the paper's claim

The original positive-gain, continuity-corrected `z >= 1` acceptance rule is
a **heuristic paired screening rule**, not a conventional significance test.
Replace claims that individual accepted edits are "statistically significant"
with "pass a paired screening threshold." The original implementation has
no correction across candidates or rounds. Appendix D already makes this
qualification; sensitivity experiments do not retroactively change the
meaning of the original results.

## Frozen comparison

| Condition | Acceptance |
|---|---|
| `heuristic` | Positive paired gain and original `z >= 1` |
| `exact_005` | Positive paired gain and one-sided exact binomial `p <= 0.05` |
| `bonferroni` | Positive paired gain and exact `p <= 0.05/25 = 0.002` |

For wins `w`, losses `l`, and `n = w+l`, the exact p-value is
`sum(comb(n,k) for k in range(w,n+1)) / 2**n`. Tied items do not contribute;
zero discordances give p=1. The null is no paired directional improvement.
Bonferroni reserves 25 tests for the five candidates in each of five rounds,
including missing proposals. It corrects within an optimization trajectory,
not across the six study runs, datasets, or reported target comparisons.
The family-wise interpretation is conditional on valid paired-test null
assumptions on newly sampled batches; lexical disjointness does not prove
independence or exchangeability. The normal-approximation statistic is
retained for diagnostics but does not determine exact-test decisions.

All conditions reuse each task's frozen specification, initial skill, and
1,600-item full-data split from the earlier Qwen3-32B component campaign.
These are controlled optimization repeats, not independent acquisitions.
No previous candidate, prediction, score, or selected skill is reused.
Five rounds and five candidates are fixed; rejection never shortens a run.
Reflection prefixes contain 250/400/550/700/850 items, acceptance uses a
different reserved 120-item batch each round, and terminal selection uses
150 disjoint items. No unused acceptance items are redirected to reflection.

The seed, model revision, answer scoring, candidate ordering, proposal
sampling, output budgets, and terminal-selection rule are identical across
conditions. Proposal seeds are matched, although reflective trajectories
may diverge once gates make different decisions. Identical current skills,
reflection data, and feedback share freshly generated candidate sets within
this study, avoiding different remote-author draws before trajectories diverge.
SQuAD uses GPT-5.5 reflective
rewriting; SearchQA uses GPT-5.5 diagnosis followed by solver rephrasing,
as in the shared controlled runner. Final-selection ties favor Direct,
the seed, the last incumbent, then earlier accepted checkpoints.
Report missing proposals and actual token/solver usage instead of claiming
equal realized compute when proposals fail.

All six terminal selections and last-incumbent skills must freeze before
any target evaluation starts. SQuAD evaluates 1,000 items with EM; SearchQA
evaluates 1,400 items with containment EM. Report Direct, initial seed,
selected skill, and last incumbent, as well as accepted-edit counts.
Unchanged skill texts share predictions within a worker.
Paired item-bootstrap 95% intervals for differences from the heuristic
condition describe target-item uncertainty conditional on this one run.
They do not estimate run-to-run variability, prove equivalence, or carry
study-wide multiple-comparison correction.

Configuration: [acceptance_thresholds.json](../configs/acceptance_thresholds.json).
Driver: [acceptance_thresholds.py](../scripts/acceptance_thresholds.py).
Artifacts: `runs/acceptance-thresholds-20261110/`.
The driver checks the global allowed-campaign list and campaign `STOP` file
before every model call, preserves per-item predictions and requests, and
freezes code/config/data hashes for resumption. All reflector workers share
the existing file-locked proxy RPM limiter. No historical results are modified.

The `launch` command serves four tensor-parallel replicas (two GPUs each)
behind vLLM's native data-parallel load balancer, using all eight GPUs.
Serving is BF16 with thinking disabled, the pinned Qwen revision, explicit
vLLM rather than model-card generation defaults, and native sampling.
The supervisor verifies endpoint readiness, starts six concurrent optimizers,
and shuts down its server when the campaign completes, stops, or fails.
Existing GPU jobs cause launch to fail rather than being interrupted.

## Results (completed 2026-11-10)

Target test, one optimization seed. Accepted = rounds with an accepted edit.

| Task | Gate | Accepted / 5 | Selected (%) | Selected − seed (pp, 95% CI) |
|---|---|---:|---:|---|
| SQuAD | heuristic | 3 | 82.6 | +3.2 [+1.4, +5.1] |
| SQuAD | exact_005 | 1 | 81.6 | +2.4 [+0.5, +4.3] |
| SQuAD | bonferroni | 0 | 79.5 (seed) | 0 |
| SearchQA | heuristic | 0 | 64.9 (seed) | 0 |
| SearchQA | exact_005 | 0 | 68.1 (Direct) | +3.5 [+1.5, +5.6] |
| SearchQA | bonferroni | 0 | 67.9 (Direct) | +3.4 [+1.4, +5.4] |

Interpretation and qualifications:

- The heuristic SQuAD acceptances were individually weak (w/l = 3/0,
  5/0, 3/0; exact one-sided p = 0.125, 0.031, 0.125). Only the second
  would pass exact p <= 0.05 and none would pass Bonferroni.
- Exact p <= 0.05 accepted one edit (w/l = 12/1, p = 0.0017), which would
  also have passed Bonferroni. The Bonferroni run never drew a candidate that
  strong, so its shortfall reflects both the threshold and the proposal draw.
- SearchQA accepted no edit under any gate. Its test differences come only
  from terminal-selection ties between Direct and the seed on 150 items,
  decided by one or two items. They are not effects of the acceptance gate.
- Proposal sharing never triggered. Batched vLLM decoding is not bitwise
  deterministic at temperature 0, so incumbent feedback differed slightly
  and every arm received independent GPT-5.5 candidate draws. Identical
  skills scored up to 0.8 pp apart on the same test items across workers
  (SQuAD Direct 61.4–62.2%), which is a practical noise floor here.
- With 120-item batches and typical 3–15 discordant pairs, p <= 0.002 needs
  roughly 9/0, 10/1 or 12/2 splits, so Bonferroni rarely accepts modest edits.

Pre-run serving recovery: vLLM 0.25.1 removed the old request-logging flag;
the unsupported flag was removed. Its native DP coordinator then exceeded
a hard-coded 120-second startup timeout while importing packages from the
shared filesystem. The existing serving environment was copied unchanged
to local SSD to remove that I/O bottleneck. Both recoveries precede any
optimization/model calls; original contracts, error logs, and amendments
are retained. Neither changes the optimizer, thresholds, or data.
