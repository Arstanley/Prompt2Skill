# Optional input–output examples: focused ablation

Authorized scope: Qwen3-8B, SearchQA question-only and SQuAD, k in {0, 1, 4},
one run per condition. Each task has three independently constructed P2S skills
and three direct few-shot evaluations: six optimization runs and 12 target
evaluations in total. No spreadsheet, AIME, repeated-seed, data-agent removal,
acceptance-factorial, or paid quality-audit arms are scheduled by this batch.

This tests the effect of providing optional labeled examples. It does not
assume that examples improve performance or establish robustness from one run.
The zero-example condition demonstrates operation without user examples.

## Intervention and controls

For SearchQA a demonstration is a question and short answer; for SQuAD it is
the full passage and question with the reference answer span. The same frozen
nested prefixes are used in both methods. P2S receives all k complete pairs
when deriving the task specification and initial skill; that specification
guides subsequent source discovery and acquisition. Inputs and answers are not
truncated. The specification prompt requests that demonstration answers not be
copied into the skill. Target inference uses the selected skill and target
input, without a separate demonstration block.

Direct prompting receives the original task description, the same answer-tag
instruction across k, and k alternating user/assistant demonstration pairs.
It has the same target model, test inputs, score implementation, and output
token limit as P2S. The example-count intervention changes both labeled
information and input token count; it is not a token-matched format-only test.

Use the previously sampled repetition-0 training demonstrations from the failed
`runs/paper-ablations-r2/` attempt: its first four records for each task, chosen
before any target evaluations. Their complete source file hashes, training
partition provenance, and SQuAD source revision are frozen in
`configs/optional_examples.json`. Only these demonstration records are reused.
No old task specifications, selected sources, proxy splits, or optimized skills
are reused or counted as fresh independent runs. Existing no-example results
use different optimization settings, so this batch builds matched k=0 controls.

Check all test-input exclusions before running: normalized/near-duplicate
questions and shared passage spans, plus duplicate demonstrations. SQuAD
answers must occur in their full passages. All four demonstrations are excluded
from every proxy reflection, acceptance, and selection pool, including k=0.
Held-out labels are accessed only after every planned skill is frozen; they
never control example selection, acquisition, optimization, or final selection.

## Matched optimization budget

All six P2S conditions use five rounds and five proposals per round, starting
with 250 reflection items and adding 150 per round. Each round has a fresh
120-item acceptance batch; the final selection set has 150 separate items.
The gate requires positive paired gain and z >= 1. No score-based early stopping
is enabled. The target solver supplies rollouts and acceptance decisions;
GPT-5.5 supplies diagnoses for SearchQA or reflective rewrites for SQuAD.
Acquisition limits and all loop settings are identical across k. Sources and
proxy items may differ because changing the task specification is an intended
effect of the examples. Acquisition failures remain explicit; the runner does
not silently substitute another arm's data or reduce its loop budget.

Target evaluation uses 1,400 SearchQA questions (containment EM, 300 output
tokens) and 1,000 SQuAD items (EM, 600 output tokens). The local Qwen checkpoint
is pinned, uses BF16 and a 32,768-token context, and disables thinking. Requests
and responses are archived with token usage; resumptions reuse identical cached
calls. Per-stage costs include acquisition, optimization, and inference for P2S
and inference for direct prompting. The shared proxy's live spending total is
authoritative for the $1,500 budget; this batch stops new remote requests at
$1,440 ($1,450 shared ceiling less $10 headroom).

## Scheduling and outputs

`scripts/optional_examples_ablation.py --watch` waits for the Qwen3-8B
seed-initialization campaign to complete, then takes GPU0 on port 8004. It
starts its own server only after the recorded previous server releases GPU0.
The GPT-5.5 seed ablation and GPU1 model-extension campaign retain their scope.
The GPU work monitor watches the new queue and respects completed/budget-paused
states. Unknown live dependent processes prevent duplicate launches.

Results are written to `paper/optional_examples_table.md` and
`runs/optional-examples/results.json`, with raw predictions and token ledgers
under the run directory. The report emits an appendix-ready example-count plot
as `figures/optional_examples/example_count.pdf` and `.png` when results exist.
Each point is one run; no standard-deviation error bars or significance claims
are made. A missing point remains missing and is not treated as zero accuracy.

The older, broader plan remains documented in `paper/ablation_protocol.md`; its
failed runs are preserved. This focused batch does not restart that full plan.
