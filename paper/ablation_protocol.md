# Focused ablations: data quality, acceptance, and examples

Status: the initial 2026-09-18 attempt stopped during acquisition, with zero
optimization runs and zero target evaluations completed. Its artifacts remain
under `runs/paper-ablations/`. The repaired attempt uses
`runs/paper-ablations-r2/`; `recovery.json` records every reused artifact.
The repair qualifies Hugging Face task-category filters, requests repository
search keywords, and handles both aggregate and per-item conformance judgments.
Every judgment must pass when the solver returns per-item facts. A generic
specification check rejects incompatible metric/answer-style combinations;
two inconsistent specifications are regenerated. All six demonstration sets
and the other 22 specifications are retained. Discovery and source decisions
are regenerated, and the previous request ledger remains in cost accounting.
The shared proxy spending ceiling remains $1,450, with $10 reserved headroom.
Live status and the process receipt are under `runs/paper-ablations-r2/`.

2026-09-22 recovery: the repaired attempt saved three of five rounds for
SQuAD/rep0/full before its local solver endpoint became unavailable on
2026-09-19. No terminal selection or target evaluation had completed.
SearchQA/rep0 retained an acquisition failure (zero eligible items).
The Qwen3-8B service was restored on GPU0 from the existing pinned checkpoint;
the experiment code, configuration, data splits, and saved rounds are unchanged.
Restart provenance is in `runs/paper-ablations-r2/restarts/2026-09-22.json`.
The restored server passed its smoke check and the batch resumed round four,
but both local model services shut down at 16:26:35 UTC during a concurrent
experiment-stop action recorded in `runs/model-extension/status.json`.
This batch is paused again; its three completed rounds and additional cached
rollouts remain available. There are still zero complete optimization runs.
The separate `runs/optional-examples/` campaign has a smaller single-run scope;
its results must not be counted as completed runs of this 54-run protocol.

User-selected experiments: 2 (Data Agent), 3 (fresh/statistical acceptance),
and 5 (optional examples). These compare controlled variants of P2S, not the
full main-table method-by-model matrix.

## Shared scope

- Target solver: Qwen3-8B.
- Tasks: SearchQA question-only and SQuAD passage QA.
- Replicates: three independent experiment replicates, numbered 0, 1, 2.
- Reflector: GPT-5.5, confirmed by the user, matching the main runs. Keep it
  identical across all arms.
- Proposal mode: diagnosis/rephrasing for SearchQA and direct reflective
  rewriting for SQuAD, fixed across all arms within each task.
- Five rounds, five candidate proposals per round, no score-dependent early
  stopping. Match scheduled solver evaluations across arms; record missing
  proposals explicitly instead of silently giving one arm a smaller search.
- Reflection items: 250 initially, adding 150 per subsequent round.
- Acceptance batch: 120 items; statistical threshold kappa = 1 where enabled.
- Frozen final-selection set: 150 items, evaluated only after all proposals
  and intermediate decisions are complete.
- Additional diagnostic audit set: 300 items from the specification-matched
  proxy sources, withheld from discovery feedback, reflection, acceptance,
  stopping, and final selection. Audit saved candidate/incumbent pairs only
  after optimization is complete. This is a proxy audit, not the target test.
- Target evaluation: the established 1,400 SearchQA and 1,000 SQuAD items,
  metrics, and output budgets. Target-test results never control optimization.
- Preserve raw per-item predictions, model settings, prompts, source and item
  identities, sampled demonstrations, candidate skills, gate outcomes, final
  selection scores, and token ledgers. Record artifact hashes for reuse.

Use paired replicate identifiers across arms. Share nuisance randomness,
the initial specification/seed where held fixed, and available item orders.
Acquisition and proposal randomness must genuinely vary across replicates.
Do not label copied main-run specifications and data sources as independent
end-to-end acquisitions. Never choose seeds or task arms using their results.

## Experiment 2: Data Agent quality

Three arms:

1. `data_full`: retrieved/processed data with task-conformance admission.
2. `data_no_fit_gate`: the same candidate-source discovery process without
   the task-conformance admission gate. Keep structural validity, reference
   checks, deduplication, benchmark exclusions, and contamination filtering.
3. `data_synthetic`: synthesize from the task description/specification, with
   no retrieved content or source examples. Keep reference/answerability
   checks, deduplication, and benchmark exclusions. Label this as synthesis
   from the description, not grounded synthesis.

Hold the specification, initial skill, evaluator, proposal mode, retained
item count, and optimization budget fixed within each replicate. Freeze
candidate-source discovery before splitting the retrieved arms; save both
accepted and rejected source decisions. An archive of accepted sources alone
cannot support the no-gate ablation. If an arm cannot supply the prescribed
number of usable items under its acquisition cap, report acquisition failure;
do not silently borrow another arm's items or change the condition.

Each acquisition arm supplies its own disjoint reflection, acceptance, and
final-selection items. This measures the effect of the acquisition pipeline
including the quality of its selection data. The common diagnostic audit set
is external to these decisions and is never supplied to the synthetic arm.

Report final target score, gain over the common seed, acquisition yield and
cost, and a blinded quality audit of a predetermined sample (50 items/arm/run)
for reference correctness and input-format fidelity. Compare terminal proxy
gain against target-test gain. Do not interpret the selected validation score
as an unbiased estimate of transfer.

## Experiment 3: Fresh data and statistical acceptance

Factorial arms, sharing the full-data acquisition condition:

| Arm | Acceptance items | Gate |
| --- | --- | --- |
| `accept_fresh_stat` | New batch each round | Positive paired gain and z >= 1 |
| `accept_fresh_gain` | New batch each round | Positive paired gain |
| `accept_reused_stat` | Same batch every round | Positive paired gain and z >= 1 |
| `accept_reused_gain` | Same batch every round | Positive paired gain |

Freeze the reflection schedule and reserve all acceptance batches in advance.
Reused-batch arms reuse the first reserved batch; do not redirect their unused
batches into reflection. Re-score the incumbent and candidates in each round
under the same rollout policy, preserving the planned rollout budget. All
arms share the same initial seed, frozen selection set, diagnostic audit set,
candidate count, and final-selection rule. Proposal trajectories may diverge
after different acceptance decisions; this is part of the intervention.

Record w, l, gain, and z for every candidate. After a run is complete, audit
each distinct saved candidate and its paired incumbent on the independent
proxy audit set, caching identical skill/item evaluations consistently across
arms. These diagnostic calls are reported separately from optimization cost.

Report final target score, acceptance rate, acceptance-versus-audit gain, and
the fraction of accepted edits with negative measured audit gain. Describe the
last measure as an empirical audit statistic, not a known false-positive rate:
audit estimates have sampling noise and the gate has no family-wise error
guarantee. Keep the audit unavailable until all compared arms have finished.

## Experiment 5: Number of optional examples

Use k in {0, 1, 4, 16}. For each task and replicate, sample and freeze 16
demonstrations from an explicitly identified non-test partition, and use
nested prefixes for the smaller k conditions. Filter exact/near overlaps with
all target-test questions (and passage overlap for SQuAD where applicable).
No target-test record may serve as a demonstration. Keep demonstration records
out of proxy reflection, acceptance, selection, and audit sets.

- `examples_p2s_k`: give the k examples to task specification and acquisition.
  Derive the seed and sources anew; these are intended effects of the examples.
  The deployed model receives the resulting skill, without an added block of
  demonstration records. Keep loop settings and acquisition limits fixed.
- `examples_direct_k`: direct few-shot inference with the same exact examples,
  without skill optimization. Use the same target-test set, tool access, and
  output budget. Record the extra inference input tokens from demonstrations.

This is the only additional baseline family needed for the selected ablations.
Do not rerun the off-the-shelf or generic LLM-generated skill matrix. A one-shot
skill-generation control is an optional later extension, not part of this batch.

For each k report target score, proxy audit quality, selected sources, and
optimization/inference costs. Plot individual replicate values and mean/std
against k. Phrase the result as the value of optional labeled demonstrations;
do not attribute it entirely to format information without a separate control.

Prompt-paraphrase robustness is deferred from this first batch. It is a
separate intervention and should not be mixed into the example-count curve.

## Reuse and run count

Within a task and replicate, `data_full`, `accept_fresh_stat`, and
`examples_p2s_0` are one shared full-P2S control, provided their complete
configuration, source/item split, and artifact hashes are identical.

- Unique optimization conditions per task/replicate: 3 + 4 + 4 - 2 = 9.
- Optimization runs: 9 conditions x 2 tasks x 3 replicates = 54.
- Direct few-shot evaluation slots: 4 k values x 2 tasks x 3 replicates = 24.
- Direct k=0 predictions can reuse existing matching evaluation artifacts;
  record shared provenance and do not count reuse as new independent samples.

Run a small infrastructure smoke check before the batch. Do not use its
performance to select arms, examples, seeds, or thresholds. Keep the existing
main-table jobs and their shared proxy spending ceiling intact. A runner must
check that ceiling itself: the existing guard targets domain-baseline jobs
and does not automatically cover a newly launched ablation process.

## Planned outputs

1. Data-source ablation table and proxy-to-target gain scatter.
2. Acceptance factorial table and acceptance-to-audit gain scatter.
3. Example-count curves for P2S and direct few-shot inference.

The runner is `scripts/paper_ablations.py`, configured by
`configs/paper_ablations.json`. Its default output is `runs/paper-ablations-r2/`.
Local inference, parsing, split hygiene, acceptance, and terminal selection
have offline/smoke coverage in `tests/test_paper_ablations.py`. The saved source
samples used for dataset inspection are excluded from every experiment pool.
The quality audit is a blinded GPT-5.5 assessment, explicitly labeled as an
LLM audit rather than human-verified ground truth.

Execution, after updating the designated credential file if necessary:

```bash
source configs/frontier.env
/usr/bin/python scripts/paper_ablations.py preflight
/usr/bin/python scripts/paper_ablations.py launch
```

Read progress or regenerate reports without model calls:

```bash
/usr/bin/python scripts/paper_ablations.py status
/usr/bin/python scripts/paper_ablations.py report
```

`launch` creates a detached process, log, and process receipt after the budget
and model checks pass. `run` executes in the foreground and resumes requests
and completed rounds from saved artifacts. Changes to the configuration or
implementation require a new run directory after the manifest is frozen.
Paid calls fail closed when authentication or the live budget lookup fails;
the runner does not obtain credentials from other processes.
