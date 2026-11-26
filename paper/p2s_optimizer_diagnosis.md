# P2S optimizer diagnosis after the native-GEPA pilot

The completed matched pilot does not establish an optimization advantage for
P2S. Native GEPA scores 49.21% versus 48.71% SearchQA EM and 83.20% versus
81.00% SQuAD EM. These results remain reported. Improving P2S and testing the
improvement is a development task; superiority is not an assumption.

## What the archived optimization logs establish

| Observation | SearchQA | SQuAD |
|---|---:|---:|
| P2S proposals | 25 | 25 |
| Proposals with positive gain on their 120-item acceptance batch | 10 | 12 |
| Proposals passing the paired gate | 2 | 6 |
| Edits actually accepted (at most one per round) | 1 | 2 |
| Positive sample gains rejected by the gate | 8 | 6 |
| Optimization solver evaluations | 6,350 | 6,350 |
| Final-selection solver evaluations | 450 | 600 |

SearchQA final selection chooses Direct: 62/150 correct, versus 56/150 for both
the original seed and the one accepted edit. SQuAD final selection sees
125/150 for Direct, 0/150 for the seed, and 126/150 for each accepted checkpoint.
The implementation selects the earlier accepted checkpoint on the tie.

These observations identify possible bottlenecks but do not show that a
rejected proposal would generalize better. In particular, positive sample gain
is not true improvement, and a final-selection tie does not establish which
checkpoint should win. SQuAD's initial optimization is dominated by repairing
the seed's output format, making that initialization an inadequate clean test
of procedural improvement.

The proposal constraints also differ: P2S explicitly forbids specific entities
and domain rules and requests fewer than 40 lines; native GEPA uses its own
reflection prompt. This is a difference between the tested algorithms, not
proof that one caused the observed gap. Preserve native GEPA and disclose any
change to P2S's constraints as a new method configuration.

## Completed diagnostic

`runs/reviewer-candidate-audit/` freezes 36 distinct skills per task: all 25
P2S proposals, all returned GEPA candidates, Direct, the common seed, and a
separately labeled seed-with-literal-format probe, deduplicated by exact text.
All skills are evaluated on the same 200 proxy-source items per task, sampled
with fixed seed 92501 and screened against both existing training pools,
benchmark inputs, and each other. These examples are unused in this pilot;
there is no claim that their source or content was unseen in all historical
experiments or pretraining.

The audit is exploratory and was designed after viewing the test results. It
uses no new target-test evaluation and makes no paid editor calls. Its purpose
is to distinguish weak proposals from acceptance/selection failures. Audit
results must not be substituted into the existing target-test table, and the
best candidate among 36 will have selection bias on this audit sample.

All 72 evaluations completed, and the saved predictions, ordered item IDs,
per-item metrics, and aggregates were independently verified in
`runs/reviewer-candidate-audit/verified_summary.json`.

| Skill or candidate summary | SearchQA proxy EM (%) | SQuAD proxy EM (%) |
|---|---:|---:|
| P2S skill selected by the pilot | 44.0 | 85.5 |
| Native GEPA skill selected by the pilot | 49.5 | 86.5 |
| Highest observed EM among P2S proposals | 45.5 | 87.5 |
| Highest observed EM among returned GEPA candidates | 49.5 | 87.0 |
| One-shot seed | 35.0 | 0.5 |
| Same seed with explicit literal format contract | 47.0 | 80.5 |

These are results on the newly sampled Jeopardy/SciQ proxy items, not SearchQA
or SQuAD target-test scores. The candidate maxima are exploratory and are not
method-level performance estimates. On SearchQA's proxy sample, none of the
saved P2S proposals reaches the selected GEPA skill, so a different choice
among those proposals cannot close the observed gap. On SQuAD's proxy sample,
the later accepted checkpoint reaches 87.5% versus the selected checkpoint's
85.5%, making selection worth investigating. This is four items out of 200;
it does not establish that the later checkpoint is better on the target task.

The format probe substantially improves the seed without adding task-specific
reasoning instructions. This further supports freezing a literal output
contract for all arms in a clean follow-up.

## Standalone tie-order control

Inspection of the archived `scripts/closedloop_auto.py` finalizer found that
its order is Direct, seed, final incumbent, then accepted checkpoints in
chronological order. The reviewer pilot instead orders accepted checkpoints
chronologically immediately after the seed. The component-ablation harness
also uses that latter order; this is a discrepancy between drivers, not a
change to GEPA's native selection.

`runs/reviewer-tie-order-control/` freezes a separate control that applies the
standalone order to the already recorded validation scores, keeping all skill
texts and solver/data settings fixed. It checks all four P2S conditions, and
only SQuAD/proxy changes its selected skill. Preflight executes the archived
standalone finalizer on the same role scores and verifies all four choices.
The control adds no optimization or paid calls and reports the outcome
regardless of direction in `paper/reviewer_tie_order_control.md`. It was
designed after viewing the pilot and proxy audit and does not replace those
results or establish a new methodological contribution.

## Decisions the diagnostic should inform

- If useful proposals are missed, investigate allocating more of the fixed
  solver budget to fresh acceptance and final selection. Avoid changing a
  threshold merely because a particular test score improves.
- If proposals themselves are weak, investigate error coverage and proposal
  diversity. Keep changes task-general and develop them on proxy data.
- For a clean follow-up, freeze the same literal output contract outside the
  editable skill for every condition, so optimization is not rewarded mainly
  for repairing malformed tags. Validate the contract on proxy examples.
- Freeze the revised algorithm, baseline configuration, compute allowance,
  primary metrics, evaluation conditions, and reporting rule before the next
  target evaluation. Report all conditions, with multiple independent runs
  if claiming a repeatable optimization advantage. A repeat on an already
  inspected benchmark must be disclosed as follow-up evidence; use an
  untouched confirmation set for stronger claims.

The paper needs a demonstrated methodological benefit, which could concern
accuracy, evaluation cost, or independently validated update reliability.
The present pilot supports none of those superiority claims by itself. If
optimization superiority remains unsupported, the contribution must be
limited to what the end-to-end data-acquisition and skill-construction
experiments actually establish.
