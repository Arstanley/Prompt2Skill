# Data Agent and acceptance ablations: reduced completion protocol

The user requested completion on 2026-09-23. The continuation is
`scripts/finish_paper_ablations.py`, using the existing frozen configuration and
artifacts in `runs/paper-ablations-r2/`. The user subsequently requested a
smaller scope on the same day and explicitly selected **SQuAD only**. The final
schedule is **six optimization runs**: Qwen3-8B on SQuAD, one run per condition.
SearchQA is canceled from this continuation; its partial artifacts are retained
but do not enter the component-ablation results. No other baseline matrix runs.
Only seed 0 is scheduled; seeds 1 and 2 are canceled before starting.
`component-schedule.json` records the override without changing the frozen
configuration hashes attached to existing runs or discarding their checkpoints.
The optional-example experiment is separate and is not rerun here.

| Experiment | Conditions |
|---|---|
| Data Agent | Full retrieval, retrieval without the task-conformance gate, synthesis from the description |
| Acceptance | Fresh/statistical, fresh/positive-gain, reused/statistical, reused/positive-gain |

Full retrieval with fresh/statistical acceptance is the shared control. All
conditions retain five rounds, five proposals per round, the same reflection
schedule, 120 acceptance items per round, 150 terminal-selection items, and a
300-item independent proxy audit. Reused acceptance never supplies its unused
batches to reflection. Target tests contain 1,400 SearchQA items and 1,000 SQuAD
items in the original plan; only the 1,000 SQuAD items are evaluated under the
reduced scope. Every optimizer terminates before target evaluation or diagnostic audit.
The statistical gate uses positive gain and z >= 1; no family-wise error-control
claim is made. Report single-run scores; do not report across-run standard
deviation, statistical significance, or repeatability from this reduced scope.
Acquisition uses benchmark inputs only in an overlap-exclusion index; test
labels and scores are unavailable to optimization. This decontamination access
should be distinguished from a system with no access to benchmark inputs at all.

## Recovery and provenance

SQuAD replicate 0 has a frozen acquisition and saved optimization rounds. Its
specification, source decisions (including rejections), pool, split, and cached
requests are retained exactly. New acquisition calibrations cannot alter it.

For acquisitions with no frozen pool, a GPT-5.5 calibration derives a coherent
task specification and seed from the user's description only. This repairs the
earlier SearchQA specification's input/output-direction and answer-format
conflicts. It does not receive target examples, labels, scores, or acquired
items. Old specifications and source decisions are archived; discovery then
runs under the new specification. Wrapped item judgments (`{"items": [...]}`)
are parsed, all returned judgments must conform, and malformed judgments are
retried once before rejection. Conformance decisions otherwise retain the
language, answer-style, task-type, and input-completeness criteria.

This recovery changes the acquisition implementation for previously unfrozen
replicates. SQuAD replicate 0 is a preserved legacy acquisition, not a new
independent run of the recovered acquisition code. Comparisons remain paired
within replicate. Report this provenance rather than treating all acquisitions
as identical implementations. With only seed 0 retained, the sensitivity
analysis excluding the legacy SQuAD acquisition cannot be performed; preserve
that provenance as a limitation instead.

The synthetic condition receives only the specification and an independent
batch identifier. It receives no retrieved corpus or demonstration records.
Each batch proposes 25 items. After structural checks and overlap exclusion,
the first six serve as an answerability screen, matching the retrieved-source
rule that at least one inspection item must be solvable by the seed. Inspection
items are excluded from the retained pool; all remaining items from an admitted
batch are eligible, regardless of whether the seed can solve them. This avoids
constructing a synthetic validation set that is perfect for the seed by design.
No claim of human-verified synthetic references is made. Reference correctness
and task fidelity are subsequently assessed in the planned blinded LLM audit.

The earlier per-item synthetic filter was corrected before any synthetic batch
was generated; its code and manifest remain in `continuation-revisions/`.
The continuation manifest freezes the corrected implementation. Cached calls
and the prior budget ledger remain included in accounting. Execution uses up
to 24 concurrent solver calls and four independent synthetic generation calls;
per-item prompts, seeds, token limits, and optimization budgets are unchanged.

During initial synthesis, eight raw batches exposed an output-format mismatch:
some generated references included `<answer>` wrappers, while prediction
scoring removes these wrappers. Before any synthetic optimizer input or target
evaluation was created, reference normalization was corrected to remove a
complete wrapper. Raw generations and model calls were retained; inspection
scores and admission decisions were rebuilt under the corrected normalization.
The previous code, manifests, and inspection decisions are archived under
`continuation-revisions/synthetic-answer-wrapper-recovery/`. The other five
conditions and their completed optimization records are unchanged.

Execution subsequently uses `scripts/run_component_ablations_parallel.py`:
one identical Qwen3-8B checkpoint per GPU, one task family per worker, up to
48 queued solver requests per worker, and independent candidate proposals in
parallel. Regression tests compare every proposal request and output ordering
against the serial implementation. The original configuration, optimizer,
splits, sampling parameters, and cached requests stay fixed. A global barrier
still prevents either task's target evaluation until both task families finish
optimization. The parallel scheduler has a separate immutable manifest.

## Resources and reporting

The existing shared $1,450 proxy ceiling and $10 headroom remain enforced.
Budget lookup failures stop new paid calls. GPU0 was temporarily reclaimed from
a confirmed paused Gemma experiment; its stopped client remains intact and its
server configuration is saved in `gpu0-handoff.json` for restoration afterward.
GPU1 is reclaimed under the same conditions, with `gpu1-handoff.json` recording
its independent paused client and previous serving configuration. Once the
user selected SQuAD only, the SearchQA solver on GPU1 was stopped and the
previous Gemma server restored, with its client still paused.

Save completed conditions and explicit acquisition failures, never replace a
failed condition with another arm's pool. Report exact replicate counts. The
planned tables show target score, gain over the common seed, and source quality;
acceptance diagnostics show accepted-edit counts and measured audit reversals.
Audit reversals are noisy empirical statistics, not known false-positive rates.

## Completion

All six selected conditions completed optimization, 1,000-item target
evaluation, and 25-proposal independent audits on 2026-09-23. All three
50-item data-quality audits also completed. `component-test-verification.json`
records checks of test IDs, denominators, scores, common-seed predictions,
skill artifacts, and quality-category counts. Results are in
`paper/component_ablations_table.md` and the accompanying LaTeX table, results
text, and figure snippets. These single-run results favor description-only
synthesis (75.7% EM) over the full retrieved-pool condition (71.1%); the
no-conformance condition scores 70.5%. All acceptance conditions select the
same seed and therefore tie at 71.1%.

The ablation serving processes have been stopped. Both previous GPU serving
configurations were restored, and both previous experiment clients remain
paused. GPU0 restoration was verified through its model endpoint; restoration
receipts are saved in the GPU handoff files.
