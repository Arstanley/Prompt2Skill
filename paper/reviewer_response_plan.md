# Evidence and proposed revisions

Prepared from saved artifacts on September 25, 2026. The user subsequently
authorized the controlled reviewer pilot to continue overnight. Historical
results are unchanged; new results are written separately as they complete.

## 1. Data access, retrieved sources, and contamination

Generated artifacts:

- `paper/retrieval_overlap_audit.md` / `.tex`: source banks and lexical overlap
  screening for every completed main-table P2S evaluation, including extensions.
- `runs/paper-evidence-audit/retrieval_overlap.json`: checkpoint hashes, source
  descriptions, cursor offsets, pool counts, test-set hashes, thresholds, and
  any flagged input/target pairs.
- `scripts/audit_proxy_sources.py`: offline reproducer, with no dataset downloads
  or model calls.
- `paper/spreadsheet_overlap_audit.md` and
  `runs/paper-evidence-audit/spreadsheet_overlap.json`: a separate screen of
  945 archived generated instructions and 1,884 declared proxy workbooks,
  including initial-draft construction, against 280 target instructions and
  all 560 target workbooks. No text or workbook-digest matches were found.
  Three pool items declare no .xlsx files and receive only text checks; the
  shared item ID is absent from all three corresponding saved train/selection
  pools. Whole-file and workbook-XML hashes do not detect arbitrary edited copies.

The archived banks are:

| Task | Recorded sources | Interpretation |
|---|---|---|
| SearchQA | `openaccess-ai-collective/jeopardy` | Fixed historical bank, sharing the Jeopardy source domain. It was not newly discovered independently in each run. |
| SQuAD | `allenai/sciq`; `hotpotqa/hotpot_qa` (`distractor`) | Related labeled QA datasets. The saved banks do not include SQuAD; listing a bank does not mean its items were retained. |
| AIME | `nvidia/OpenMathInstruct-2`; `SuperSecureHuman/competition_math_hf_dataset` | Math collections; source-name exclusions do not by themselves exclude shared contest problems or derivatives. |
| SpreadsheetBench | Data-agent-generated workbook tasks | Saved instructions and declared workbook files are screened, including the initial draft pool; missing historical model-exposure records remain a limitation. |

The screen covers 57 checkpoint/task pairs associated with 66 completed target
evaluations. It found no lexical flags in their saved training, final-selection,
and replay inputs. This is **partial retrospective evidence**, not a claim of no
contamination. The script describes its exact normalization and thresholds.
Historical acceptance batches and discovery previews are not all retained in
these checkpoints. Revisions were not pinned in the legacy records; mapped
items also lost their source IDs. Do not infer per-source admitted counts from
the cursor offsets. Do not substitute a fresh download for missing historical
data and describe that as an audit of the old run.

Distinguish three issues in the paper:

1. Held-out test-item/answer access is contamination.
2. Automatically retrieving benchmark training data is benchmark-specific
   supervision, even if the user supplied no labels; report it explicitly.
3. Related-domain labeled datasets are part of the intended automatic data
   acquisition setting. Their use is not a data-free or supervision-free claim.

Replace unqualified claims that test/proxy sets are "separated" or that the
method uses "no training data." State that no training set is supplied by the
user, that automatically acquired labels are used, and that test inputs are
inspected for exclusion. No claim about the base models' pretraining exposure
is supported by this audit.

For new runs, freeze dataset IDs, configs, revisions, splits, upstream family,
row IDs/hashes, and acquisition queries. Record every item exposed to any model,
including previews, fit checks, reflection, acceptance, and terminal selection.
Check normalized questions, near duplicates, passages/documents, task IDs, and
workbook hashes as applicable before use. Keep suspicious pairs and adjudication
logs; do not use test labels to choose a better skill. A strict source-family
exclusion rerun (or synthesis-only run with overlap screening) is needed to
support claims that go beyond related labeled-data acquisition. Synthesis alone
does not rule out memorization.

## 2. Exact match and format sensitivity

`paper/squad_em_f1.{md,tex,json}` reports both metrics for all 77 saved,
completed SQuAD evaluations (34 model/condition rows). Regenerate with
`python3 scripts/report_squad_f1.py`. It reads F1 recorded before prediction
strings were truncated; recomputing from truncated saved strings would be wrong.

| Original solver | Direct EM / F1 (%) | P2S EM / F1 (%) |
|---|---:|---:|
| Qwen3-8B | 73.77 / 86.54 | 76.80 / 87.92 |
| Qwen3-32B | 69.37 / 83.80 | 82.47 / 92.70 |
| Claude Haiku 4.5 | 41.60 / 63.62 | 79.30 / 90.72 |
| GPT-5.5 | 65.07 / 84.60 | 85.20 / 94.60 |

F1 gains show that improvement is not confined to exact string equality. They
do **not** isolate reasoning: F1 also improves when excess words are removed.
SearchQA's headline metric is containment EM, not strict normalized equality.
Report both facts, avoid calling every gain procedural learning, and add a
format-only baseline defined from the task contract before any test inspection.
Use the same extraction code, output tags, token cap, and task description for
all arms. For SQuAD, prescribe a supported answer span and no explanation; for
SearchQA, prescribe a concise answer satisfying the question and no explanation.
These are task-interface requirements, not rules copied from an optimized skill.
Report EM and token F1 together, plus output-length/format compliance only when
full predictions are available. Human/semantic correctness checks require a
separate, blinded fixed sampling protocol; do not infer them from truncated text.

Restrict headline claims to the tasks and solvers actually supported. Mixed AIME
and spreadsheet results are an important limitation; QA formatting improvements
do not establish broad procedural competence.

## 3. Controlled reviewer comparison

An existing component ablation already provides limited evidence about data
acquisition: on Qwen3-8B/SQuAD, full retrieval scores 71.1%, retrieval without
the conformance gate 70.5%, and description-only synthesis 75.7%. Each is one
run under its own shared component-ablation protocol. All four acceptance
variants score 71.1% because terminal selection returns the same seed. These
results (`paper/component_ablations_table.md`) do not establish a general
retrieval advantage or a final-accuracy advantage for the statistical gate.
They also do not replace an optimizer comparison on fixed proxy data. Do not
mix these controls with the different historical main-table recipe.

Start with Qwen3-8B on SearchQA and SQuAD, one construction/evaluation run per
condition, using a frozen shared framework recipe. This pilot has six arms per
task (12 final evaluations; six optimization runs), not a new all-model sweep.
All text inference uses the same task input, format contract, scorer, decoding,
and output cap. Do not assume old results are matched controls merely because
their benchmark/model names match.

| Arm | Author/data | Question answered |
|---|---|---|
| Format-only Direct | Fixed task description and explicit output contract; no examples | How much does interface/answer-span guidance explain? |
| One-shot GPT-5.5 skill | Same task description, tool/format information and length cap as P2S's initialization; no execution feedback | Does P2S beat equally strong one-shot authorship? |
| Four retrieved examples | Fixed nested examples sampled from the same filtered proxy reflection pool; no editing loop | Is ordinary in-context use of acquired data sufficient? |
| P2S on proxy data | Audited, frozen proxy train/acceptance/selection partitions | Matched system control |
| GEPA on the same proxy data | Pinned official implementation, same solver/editor and data partitions, matched rollout cap | Does the optimizer add value when acquired data is fixed? |
| P2S on benchmark training data | Same loop, seed, solver/editor, sizes and budgets; only data source changes | What is the proxy-versus-benchmark-training gap? |

Use a common precomputed data schedule and identical held-out proxy validation
partitions; report differing validation-query exposure rather than assuming
adaptive algorithms are identical. Match solver rollout counts and report editor
calls/tokens and realized spend as well. Fix final-selection rules before test
evaluation. The benchmark-training arm is a reference, **not a guaranteed upper
bound**. Use SQuAD train and the full SearchQA source training partition; exclude
test questions and shared passages/near duplicates. Do not repurpose the 120
AIME test questions as oracle training data.

The old optional-demonstrations ablation used benchmark-training examples, not
retrieved proxy examples, so it does not already answer the retrieved-few-shot
request. The old one-shot baseline's external inference wrapper supplies answer
tags, but its author was denied task-format information and used a weaker model;
that wrapper alone does not make the authorship comparison matched.

For a stronger follow-up, cross proxy/benchmark-training data with P2S/GEPA in
a 2-by-2 design. This separates the data effect, optimizer effect, and their
interaction more directly than one extra baseline. Extend the format-only and
one-shot controls to Haiku SQuAD next because its historical baseline gap is
especially large. Leave SpreadsheetBench outside this cost-conscious pilot.

Launch status: running under `reviewer-comparisons-v1`, authorized by the user's
instruction to continue any needed experiments until their next check-in.
`configs/reviewer_pilot.json` and the immutable source/data manifests in
`runs/reviewer-comparisons/` define the executable protocol. The earlier draft
is retained as an explicitly superseded proposal.

The starting account spend was $1,011.84. The pilot stops new paid calls five
dollars before $1,111.84: a conservative $100 account-delta allowance that also
counts concurrent campaigns' spending. This is a spending ceiling, not a cost
forecast. The preexisting campaign retains its own allowance, and the global
$1,500 budget / $1,450 new-call stop remain in force. The queue has a 12-hour
wall-time limit, cached requests, checkpointed rounds, three bounded supervisor
attempts, and a separate morning report. No spreadsheet runs or repetitions
were added.

Each proxy and benchmark-training pool contains 1,600 unique screened items
(850 reflection, 600 acceptance/development, 150 terminal selection). The
SearchQA proxy screen rejected 11 overlapping candidates before any model
exposure. This new screen does not establish that those candidates appeared in
any historical run. The local SearchQA training subset contains only 400 items;
the reference therefore uses `lucadiliello/searchqa` train, the source named in
the original split manifest, with the project's held-out inputs excluded.
SQuAD uses SciQ as proxy data and SQuAD train as the reference. Pinned source
revisions and exclusion counts are in `paper/reviewer_sources.md`.

For this component comparison, source identities are reused from prior
acquisition logs; retrieval is not rerun independently in each arm. Both
optimizers start from the identical GPT-5.5 one-shot skill. P2S receives five
rounds and five proposals per round. Official GEPA 0.1.4 uses Pareto selection,
eight-item reflection minibatches, and its default disabled merge. Each gets
at most 6,350 optimization evaluations and 1,050 external terminal-selection
evaluations; GEPA also stops after 25 iterations and can use fewer evaluations.
Its 600-item development set is the union of P2S's five acceptance batches.
Realized counts are retained; allocation matching is not equality of actual
compute or editor tokens. This isolates components under a shared follow-up
recipe and must not be substituted for the historical end-to-end main rows.

Results populate `paper/reviewer_comparisons.md` and `.tex`; unresolved cells
remain explicitly pending. `runs/reviewer-comparisons/MORNING_REPORT.md` records
the results and final status. All adaptation across both tasks must finish
before the worker opens target labels for terminal evaluation.

Recovery on September 25: the first overnight attempt exhausted its retry
budget after repeated proxy HTTP 429 errors. SearchQA's three optimizations
finished; SQuAD P2S/proxy had completed two of five rounds. No target evaluation
had begun. A recorded transport-only repair honors Retry-After and allows
bounded minute-scale backoff, checking the original deadline and budget
between attempts. All prompts, source pools, scores, selection rules, and
cached successful responses are unchanged. The original implementation and
its manifest are archived in `runs/reviewer-comparisons/recovery/rate-limit-backoff/`.
The recovery budget check was $1,082.52 total ($70.68 shared-account increase
since launch), leaving $24.32 before the pilot's new-call stop. This account
increase includes other campaigns and is not an attribution of pilot cost.

The initial pilot subsequently completed all 12 evaluations. Its GEPA scores
are 48.07% SearchQA containment EM and 83.40% SQuAD EM / 91.86% F1, versus
48.71% and 82.10% / 91.58% for P2S on the same proxy data. These are provisional:
both GPT-5.5 initial skills contain a single outer `<answer>` envelope around
the entire skill. That author-response envelope was passed into the solver's
system message; SQuAD one-shot predictions often copied answer/tag fragments.
Both optimizers shared the same artifact, but this is an inadequate baseline
initialization for a paper claim about optimization gains.

A documented correction is running under `runs/reviewer-seed-envelope-repair/`.
It removes exactly the outer pair of author-response tags from each archived
seed, preserving every body character, and uses that identical corrected seed
for one-shot inference, P2S, and GEPA. No new seed-author call is made. All data,
optimizer settings, answer scoring, and the original spending ceiling/deadline
are retained. Identical completed requests can be reused from the shared cache;
these are corrected conditions, not standard-deviation repetitions. The initial
results remain archived and marked provisional, and the corrected results have
a separate table at `paper/reviewer_seed_envelope_repair.md`. The correction is
explicitly designed after inspecting the first pilot and is not represented as
a pre-registered experiment.

User-requested GEPA correction: the initial pilot added an independent terminal
selector after the official GEPA optimizer. Its row is now labeled **GEPA +
terminal selection**. The extra selector retained GEPA's native best candidate
on SearchQA but changed the candidate on SQuAD; the initial 83.40% SQuAD score
therefore must not be reported as native GEPA.

Before GEPA optimization began in the seed-corrected campaign, its protocol
was amended to return `GEPAResult.best_candidate` directly. GEPA uses 850
reflection and all 750 remaining proxy items as its native development set;
P2S uses the identical 1,600-item pool as 850 reflection, 600 acceptance, and
150 terminal-selection items. No independent terminal stage, Direct fallback,
or terminal reranking is added to GEPA. Both methods have the same maximum
7,400 solver-evaluation allocation and at most 25 author proposals/iterations;
GEPA can use that allocation entirely within its own optimizer. Realized
counts can differ. P2S's ongoing checkpoints are preserved. The user amendment,
superseded driver, configuration, and manifests are archived under
`runs/reviewer-seed-envelope-repair/amendments/native-gepa-selection/`.
The effective configuration is `configs/reviewer_pilot_native_gepa.json`.
The account cap and original deadline are unchanged.

The corrected native-GEPA campaign completed all 12 evaluations on September
25. Its complete results are in `paper/reviewer_seed_envelope_repair.md`;
`paper/reviewer_native_gepa_verification.md` records the offline metric/ID/hash
verification and interpretation. Native GEPA obtains 49.21% SearchQA EM and
83.20% SQuAD EM / 91.25% F1, versus P2S/proxy's 48.71% and 81.00% / 90.23%.
These single-run results do not support optimizer superiority for P2S. Four
retrieved examples perform best on SearchQA EM and SQuAD F1. The one-shot
baseline still has severe output-format failures after envelope removal
(only 1/1,000 SQuAD responses has a complete answer-tag pair), so its very low
EM must not be used to claim a general optimization benefit. A fair one-shot
comparison with a shared literal format contract remains unresolved.

Follow-up diagnosis is documented in `paper/p2s_optimizer_diagnosis.md`.
The GPU-only campaign `runs/reviewer-candidate-audit/` evaluates all frozen
proposals from both optimizers on unused proxy-source examples, with no new
target evaluation or paid editor calls. This is an exploratory development
audit; it neither replaces unfavorable pilot results nor establishes a new
method's superiority.

The candidate audit completed all 72 evaluations. No saved P2S proposal
matches the selected GEPA skill on the fresh SearchQA proxy sample (highest
P2S 45.5%, GEPA 49.5%). On the SQuAD proxy sample, the later accepted P2S
checkpoint scores 87.5% versus 85.5% for the selected checkpoint and 86.5%
for selected GEPA. These are exploratory 200-item proxy measurements, not new
target-test wins. The separately documented standalone tie-order control
checks a preexisting finalizer-order discrepancy using frozen validation
scores; only SQuAD/proxy changes, and its outcome will be reported regardless
of direction. See `paper/reviewer_tie_order_control.md`.

The standalone tie-order control completed: SQuAD P2S/proxy scores 82.50% EM
and 91.11% F1, versus the original pilot's 81.00% / 90.23%. Native GEPA remains
83.20% / 91.25%. SearchQA and both benchmark-training selections are unchanged.
The control narrows the SQuAD gap but does not establish a P2S win.

The user subsequently requested SkillOpt and explicitly chose to match the
7,400 solver-evaluation cap while reporting editor tokens and cost separately.
`runs/reviewer-skillopt/` runs the official SkillOpt v0.2.0 `ReflACTTrainer`,
pinned to commit `e4ea6a6771e797ef820cdd8bfea64c57e0481065`; 149 source/config
files were verified against the upstream Git blobs. The custom QA adapter
preserves the pilot solver inputs, extraction, metrics, and decoding; native
reflection, aggregation, edit ranking, patch application, validation gate, and
`best_skill.md` selection remain unchanged. It uses the same initial skills,
850 training items, and all 750 remaining proxy items as native validation.
No external terminal selector or Direct fallback is added.

The cap covers all adaptation solver rollouts, including validation and any
slow/meta rollouts. Before a new training step, the adapter reserves enough
budget for its batch and full validation; actual use may finish below 7,400.
Native SearchQA defaults are retained for the optimizer (batch 40, minibatch 8,
patch mode, cosine edit budget 4 to 2, strict hard-score gate). Native slow/meta
features remain enabled but may not be reached within the cap. The two target
tests run after both skills are frozen, with test inference counted separately
for all methods. Editor calls retain native per-stage completion limits;
reasoning-effort overrides are omitted as in the existing pilot. Editor input
and output tokens and proxy response-cost headers are retained separately.
The native-loop smoke test and the test-label barrier check passed.

This newly authorized addition has a three-hour limit and a conservative $50
shared-account increase ceiling, with $5 in-flight headroom and the existing
$1,500 total budget preserved. This is an operational ceiling, not an editor
cost match or forecast. Results populate `paper/reviewer_skillopt.md` and the
new row remains pending until full target evaluation completes.

## 4. Position novelty around the supported contribution

Prompt2Model already combines task-description-driven dataset retrieval,
generation, and model adaptation; its output is a fine-tuned deployable model
([paper](https://arxiv.org/abs/2308.12261)). GEPA already uses trajectory-informed
reflection and evolutionary prompt optimization
([paper](https://arxiv.org/abs/2507.19457)). SkillOpt already treats skill text as
the trainable state with execution feedback and held-out validation gates
([official repository](https://github.com/microsoft/SkillOpt)); Trace2Skill
already distills trajectory-local lessons into transferable skills
([official repository](https://github.com/Qwen-Applications/Trace2Skill)).

The defensible contribution is the **task-description-to-deployable-skill
setting with automatic acquisition of optimization supervision for a frozen
solver**, and empirical study of how that acquisition works with skill
optimization. State the inherited components directly. Fresh paired acceptance,
task-conformance filtering, and data acquisition are design choices to evaluate,
not automatically novel primitives. Do not claim a new optimizer, independence
guarantees for all historical runs, or superior data efficiency until the
matched comparisons substantiate them. The historical task-specific handwritten
templates also limit a fully task-agnostic framework claim; the separate shared
prompt correction remains relevant.
