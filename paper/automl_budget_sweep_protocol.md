# Fixed NLP AutoML training-data-budget sweep

Authorized September 24, 2026: the user requested new experiments to obtain
the two method curves. Campaign scope: `automl-data-budget-v1`.

**Completed September 24:** all sixteen checkpoints and test evaluations are
finished. All 4,856 saved predictions were checked and every corpus score was
reproduced. The validation receipt verifies that all artifacts were frozen
before the first test evaluation. See `automl_budget_results.md` and
`../figures/automl_budget/training_data_sweep.pdf`. A Python-version conflict
affected PDF rendering only; it was corrected without changing any experiment
settings or predictions. The original execution source remains archived under
`runs/automl-budget-sweep/source/`, and `validation.json` records the recovery.

The x-axis is **unique labeled adaptation examples**, including development
and terminal-selection examples, at 100, 250, 500, and 1,000. The y-axis is
held-out corpus ChrF++. This measures data efficiency, not total compute or
an equal rollout budget. P2S solver calls, generator calls/tokens, and baseline
training GPU time are recorded separately. The baseline does not have a
solver-rollout budget comparable to P2S because it also updates model weights.

## Scope and controls

Two tasks (MCoNaLa-ja and Temporal), two methods, four budgets, seed 0: sixteen
new evaluations. These curves use the previously proposed Qwen3-8B backbone;
they are separate from the historical Qwen3-32B table. There are no seed error
bars in this initial sweep. All LLM calls are local; no new paid API allowance
is needed. Qwen3-8B uses GPU0 and Flan-T5-base training/evaluation uses GPU1.
Existing experiment workers were absent and both GPUs were idle at launch.

Both methods receive exactly the same task description and three existing
demonstrations. A shared synthetic pool of 1,100 examples per task is generated
once by the frozen Qwen3-8B checkpoint. Only the first 1,000 after the fixed
shuffle can enter the experiment. Inputs matching or closely overlapping
evaluation inputs or demonstrations are excluded; exact duplicate synthetic
inputs are removed. The guard preserves Japanese characters and uses exact,
long-substring, and character-trigram matching. It is not a guarantee against
semantic contamination. Generation and all filtering receipts are retained.

Synthetic labels are model-generated, not independently verified ground truth.
The generator is instructed to verify its answers. Both methods receive the
same resulting label noise. Retrieval and adaptive data synthesis are disabled
in this controlled adaptation-stage experiment; results must not be described
as a complete independent end-to-end discovery comparison.

Data are shuffled with seed 0 and assigned persistent roles by index modulo
10: five reflection examples, three acceptance examples, and two terminal
selection examples. Increasing the budget preserves both subset membership
and roles. The selection data are disjoint from adaptation data.

## Methods

P2S starts from a single prompt-derived skill shared across all budgets.
It uses five rounds and three self-reflection proposals per round. Each round
evaluates the incumbent on the reflection partition, then compares candidates
against the incumbent on a fresh, disjoint fifth of the acceptance partition.
Per-item ChrF++ determines paired wins/losses. Acceptance requires positive
corpus ChrF++ gain, more wins than losses, and the existing continuity-corrected
paired statistic `(abs(w-l)-1)/sqrt(w+l) >= 1`. This is a search threshold,
not a claim of statistical significance. Unlike historical QA matching,
scoring retains code case and punctuation. Candidate prompts reuse the
existing process-only reflection instructions, with synthetic data identified
as such. Reflection inputs and answers are not truncated.

At each budget, the original task prompt, initial skill, and accepted skills
are compared once on the terminal-selection partition. Ties favor the prompt,
then the seed. The selected artifact and its identity are saved even when
optimization produces no improvement.

The modified Prompt2Model baseline resets the pinned Flan-T5-base checkpoint
at every budget. It trains on the reflection and acceptance partitions
(80% of the budget) for three epochs with AdamW, learning rate 1e-4, linear
decay, weight decay 0.01, gradient clipping at 1, and batch size 16. Training
uses float32, input length limit 1,024, and target length limit 256. The epoch
with highest terminal-selection ChrF++ is retained. Retrieval/model search
are omitted. This explicitly modified runner uses direct Transformers/PyTorch
training to avoid changing the serving environment to the older package's
dependency versions. It is not a full Prompt2Model reproduction.

Qwen3-8B revision: `b968826d9c46dd6066d109eabc6255188de91218`.
Flan-T5-base revision: `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`.
Qwen uses BF16 with thinking disabled. Both methods receive the same examples
and task information through their native input interfaces. Both have a
512-token generation limit and greedy decoding. Backbones and input context
capacities differ, so this does not isolate the effect of skill versus weight
adaptation on the same model.

## Evaluation and artifacts

Every skill and model checkpoint at every budget is frozen before either
worker can perform target evaluation. MCoNaLa evaluates the same 207
non-demonstration items used in the corrected table; Temporal uses the same
400-item subset. Predictions are saved in full. Corpus ChrF++ uses SacreBLEU
2.6.0, with word order 2 and default other settings. No target scores are used
for pool construction, selection, early stopping, or configuration changes.

`configs/automl_budget_sweep.json` is frozen into the campaign directory.
`scripts/automl_budget_sweep.py run` supervises preparation, two training
workers, two evaluation workers, and final reporting. Calls, token usage,
split manifests, intermediate candidates, selected checkpoints, predictions,
and completion receipts are under `runs/automl-budget-sweep/`. Failures remain
explicit. The campaign honors the shared stop file through its new authorized
scope; older stopped campaigns remain stopped.

The final report is `paper/automl_budget_results.md`, with source results in
`runs/automl-budget-sweep/results.json`. Plotting requires all sixteen results;
it writes `figures/automl_budget/training_data_sweep.{pdf,png,svg}`. The earlier
endpoint diagnostic is preserved separately and supplies no new curve points.
