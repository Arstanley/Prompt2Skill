# Appendix proposal: skills as an alternative to task-specific fine-tuning

Prepared September 22, 2026. Status: audit and experiment plan; no new GPU
campaign or paid requests have been launched for this proposal.

September 23 update: archived predictions have been rescored in
`automl_pilot_audit.md`, with source hashes and metric signatures under
`runs/automl-appendix-audit-20260923/results.json`. Every listed MCoNaLa
condition now has an audit score on the same 207 non-demonstration items.
This is an offline audit, not a new inference or fine-tuning run. The common
harness, LoRA runner, and proposed eight-evaluation campaign remain unstarted.

## Question and scope

Can Prompt2Skill specialize a frozen language model to achieve performance
comparable to task-specific fine-tuning? A skill replaces the task-specific
adaptation artifact; inference still requires the base model. Quality parity
does not imply equal inference cost or a standalone small model.

Use Temporal expression normalization and Japanese-to-Python MCoNaLa as the
two new appendix tasks. Reference the existing SQuAD experiments for context;
do not launch another SQuAD campaign. These are the downstream NLP tasks used
by Prompt2Model, not a study of agents constructing arbitrary ML pipelines.

Source: https://arxiv.org/html/2308.12261v1

## Existing pilot audit

The August comparison is recorded in REPORT-MAIN-RESULTS.md, starting at
"Prompt2Skill vs Prompt2Model". Preserve its artifacts as exploratory work.

- The existing Prompt2Model runner generates 1,000 examples and fine-tunes a
  fixed Flan-T5-base. It omits dataset and model retrieval. Label it a modified
  generation-only baseline, not a faithful full-system reproduction.
- MCoNaLa has 210 cached test records. Three demonstration IDs are listed in
  data/mconala-pe-exclude-ids.json, but saved example-conditioned summaries
  still report n=210. Verify those IDs and recompute every compared condition
  on the same remaining 207 items. Do not assume the reported 39.09 ChrF++
  already excludes demonstrations.
- Temporal has a cached 400-item evaluation subset of an 860-item source.
  Verify source membership, the sampling procedure, and demonstration overlap
  before freezing its evaluation manifest.
- Temporal's direct evaluator supplies an explicit output convention that
  the old prompt-only construction request does not. Those conditions do not
  establish a causal skill improvement.
- The earlier notes identify the best Temporal artifact as the original
  prompt with examples selected as a fallback. Record the selected artifact's
  identity in every new result, including when no optimized skill is selected.
- Saved example-conditioned runs vary substantially. Do not choose the best
  repetition or treat inference repeats as independent skill construction.
- Existing evaluators truncate saved predictions. Audit truncation before
  rescoring; new evaluations must retain complete raw and extracted outputs.

## Primary controlled experiment

Use Qwen3-8B as the initial backbone, with the exact checkpoint revision,
precision, chat template, inference settings, and output limits frozen before
evaluation. Reuse the main experiments' checkpoint if it is available. Verify
training support locally before committing the run configuration.

Compare four conditions on each task:

| Condition | Adaptation |
|---|---|
| Direct | Shared task specification and three demonstrations |
| Initial skill | A single skill generated from that specification and demonstrations, without adaptation data |
| Prompt2Skill | Optimize the initial skill using the shared adaptation pool; freeze model weights |
| LoRA fine-tuning | Adapt the same base checkpoint on the shared adaptation pool |

LoRA is a parameter-efficient fine-tuning baseline. State that explicitly;
this experiment does not establish equivalence to every full fine-tuning
configuration. Keep the original task specification and demonstrations
available to every inference condition through a common harness, adding the
skill in the relevant conditions. Document any repeated information and its
token cost. All conditions use the same tools, inputs, scorer, and limits.

Generate or retrieve the adaptation pool once per task and freeze it for
both optimization methods. Audit duplicates against demonstrations and test
inputs, with source-group exclusion where appropriate. Partition the pool
into training, iterative development, and terminal selection sets. Both
methods receive the same labeled information; no test labels enter generation,
reflection, hyperparameter choice, checkpoint selection, or skill selection.

Use the existing main-paper skill optimization settings where applicable.
Freeze pool sizes, proposal/round limits, fresh acceptance batches, the LoRA
configuration and small development-only tuning budget, and all random seeds
in a machine-readable manifest before official evaluation. Account for all
candidate and rejected-trial costs. Equal data access is the primary control;
record actual compute rather than claim equal optimization compute.

## Execution sequence

1. Complete the CPU audit, consistent rescoring where raw outputs permit it,
   and dataset/prompt/scorer manifests. Keep legacy results separate from new
   results and do not overwrite their prediction files.
2. Build the common evaluation harness and adaptation runner. Use disjoint
   development items for smoke checks, including demonstration exclusion,
   complete output retention, identical input rendering, and scoring.
3. Run a bounded first comparison: two tasks x four conditions x one run,
   for eight official evaluations. Freeze every selected artifact before
   examining the official test results. Report this as exploratory.
4. If replication is scheduled, retain the first run and repeat P2S and LoRA
   with two further seeds under the frozen configuration. Keep the same
   initial skill and shared data so this measures optimization variability;
   do not describe it as independent end-to-end discovery. This adds eight
   evaluations, for sixteen total. Do not expand only favorable task rows.
5. Produce an appendix table, cost comparison, and short interpretation with
   examples chosen using a declared error-analysis procedure.

Schedule GPU work after the currently authorized main-table jobs. Register
this as a separate campaign when implementing execution; do not restart old
queues or disable the global stop guard. Check live remaining shared budget
and costs before scheduling any paid construction calls; this plan does not
allocate a new API budget.

## Metrics and interpretation

- Report corpus ChrF++ on both tasks for connection to Prompt2Model, saving
  the metric version and signature. Add Temporal exact match and a validated
  expression/value metric if the annotation schema supports it. For code,
  avoid calling string overlap functional correctness; execution accuracy
  requires independently validated tests.
- Report paired confidence intervals for method differences. Resample source
  groups when observations share a source; report variability across optimizer
  seeds separately from test-sample uncertainty.
- Use "comparable on these tasks" only with a declared practical margin and
  appropriate uncertainty. Do not infer equality from a nonsignificant test.
  Choose and justify any non-inferiority margin before the new official scores;
  otherwise report estimates and intervals without an equivalence claim.
- Report construction tokens, GPU time, API spend, inference tokens/latency,
  and incremental artifact size. Count the base model when describing total
  deployment requirements. Treat historical paper numbers as context because
  models, prompts, splits, and budgets differ.
- The primary comparison is P2S versus LoRA on the same backbone. Direct and
  initial-skill controls establish whether construction adds value. Report
  null results and fallback selections explicitly.

## Deliverables

A frozen protocol/configuration and split manifests; consistent legacy pilot
audit; reproducible evaluation and adaptation commands; complete predictions
and cost receipts; and an appendix-ready table with cautious claims. A full
Prompt2Model reproduction and a second backbone are extensions, not part of
the initial eight-evaluation scope.
