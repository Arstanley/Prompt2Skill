# Revised AutoML comparison: Qwen3-32B and retrieval

Prepared September 24, 2026 following the user's request to use Qwen3-32B
for Prompt2Model and restore retrieval. The user subsequently said "go" to
the recommended full-pipeline option. The original twelve evaluations are
complete. The post-run Temporal minimum-length correction is also complete.
All twelve final scores have been recomputed from saved predictions;
`runs/automl-full-prompt2model-minlength-correction/validation.json` reports
passed. The final results and figure use that directory's combined record.

| Method | MCoNaLa-ja | Temporal |
| --- | ---: | ---: |
| Prompt2Model | 5.06 | 36.26 |
| P2S | 38.74 | 75.79 |

Values are mean corpus ChrF++ over three adaptation seeds. Sample standard
deviations are 0.57/2.16 for Prompt2Model and 0.04/1.66 for P2S, respectively.
The requested figure displays means without error bars. Original Temporal
Prompt2Model mean 28.03 is superseded by the documented correction below.

## Executed configuration

The frozen plan is `configs/automl_full_prompt2model.json`. Qwen3-32B is the
teacher for Prompt2Model's generative components and the frozen construction
and inference model for P2S. Dataset retrieval and student-model retrieval
are enabled. Student model size therefore differs from P2S at inference.

- Qwen3-32B revision: `9216db5781bf21249d130ec9da846c4624c16137`, BF16,
  thinking disabled, local inference only.
- DataFinder revision: `93f0929f3af863652a0e2820ef139d757e5a024b`, CLS
  representations and inner-product ranking, 400-token descriptions and
  parsed instruction queries, top 25 candidates. The temporary preflight
  ranking that included demonstrations was superseded before data selection.
- Refreshed catalogs: 4,847 public datasets from the top 5,000 by download
  count; 344 eligible encoder-decoder models from a 1,000-model query, after
  filtering unavailable metadata, incompatible models, and weights over
  3 GB. Benchmark-related dataset and model sources are excluded again
  before retrieval. Every catalog row records its Hub revision.
- Model retrieval: Qwen-generated hypothetical model description, BM25
  over model cards, multiplied by `log10(downloads + 2)`, as in the upstream
  repository's popularity weighting. The execution adapter uses rank-bm25
  0.2.2 with lowercase word tokens; this differs from the original retriv
  text preprocessing. The retrieved top model is fixed before training.
- Data retrieval: five LLM votes over candidate descriptions; select
  configuration and columns, then apply the repository's plan-based data
  transformation prompts. This transformation component is a post-paper
  repository extension. Preserve source rows, plans, outputs and failures.
  An actual no-relevant-dataset result is allowed; data loading failures
  cannot silently become a generation-only baseline.
- One discovery run per task: 1,000 generated pairs plus at most 3,000
  retrieved/transformed pairs, deduplicated and screened against target
  inputs and demonstrations. Both methods receive this same frozen pool.
- Three adaptation seeds (0, 1, 2), conditional on the shared discovery
  run. Per seed: 50% reflection, 30% acceptance, 20% final selection; the
  student trains on the first 80%. P2S uses five rounds and three proposals
  per round. The student's best development checkpoint is selected across
  three epochs of AdamW training at learning rate 5e-5.
- All twelve adapted artifacts must be frozen before any of the twelve
  benchmark evaluations. Save complete predictions and independently
  recompute each reported corpus ChrF++ score before drawing the bars.
- The main optimizer/trainer/scorer are reused from the audited budget
  runner in a separate output directory and authorization scope. Upstream
  prompt templates are reused through a modern execution adapter. This is
  a full-stage implementation with documented differences, not an exact
  reproduction of the 2023 paper's software or historical retrieval corpus.

Commands are implemented in `scripts/automl_full_catalog.py` and
`scripts/automl_full_prompt2model.py`; validated plots are produced by
`scripts/plot_automl_full_prompt2model.py`. Construction tokens, dataset
selection records, training time, sources, and configuration hashes are
stored under `runs/automl-full-prompt2model/`.

### Recovery from legacy dataset loading

The first preparation attempt stopped before training: selected dataset
`BAAI/TACO` used a legacy Python loader unsupported by datasets 5. Its
pinned dataset card also declares Parquet files for the `ALL` configuration.
The compatibility adapter now loads only the declared training shards at
that same revision. Local caching avoids a PyArrow/FSSpec interpreter-exit
failure encountered during the first remote-streaming smoke check. The
local-file smoke check exited successfully, and eight integrity/compatibility
tests passed before resuming. The prior source, status and retrieval records
are preserved in `runs/automl-full-prompt2model/recovery/legacy-loader/`.
Model choices, dataset choices, data budgets and test sets did not change.
Completed transformation rejections are retained on resume; unsupported
loading remains an execution error, while a successfully loaded dataset
whose rows fail the declared content filters is recorded as a rejection.

### Recovery from a transient control-file read

Eleven adaptation artifacts completed before the final P2S run encountered
`FileNotFoundError` between checking and reading the shared experiment-control
file. The current control file continued to authorize this scope. The runner
now retries transient read/JSON errors for at most 7.75 seconds, honors an
explicit stop immediately, and fails closed if the file remains unreadable.
Eleven targeted tests passed. The completed artifacts, configuration and
cached model calls were retained; the previous implementation and artifact
hashes are archived under `recovery/control-file-read/`. No test evaluation
had begun when the interruption occurred.

### Post-run correction of inherited summarization decoding

The retrieved Temporal student, BART-large-CNN, carries summarization
defaults in its generation configuration: a 56-token minimum, four beams,
length penalty 2, and a three-token repetition constraint. The original
adapter set the output cap and disabled sampling but inherited these other
settings during both development selection and target evaluation. A real
BART smoke check confirmed that the inherited minimum prevents immediate
end-of-sequence output. These settings are inappropriate defaults for a
normalization task whose answers can be short, including `N/A`.

This defect was identified after viewing the original test results. The
correction is therefore a disclosed post-run implementation change, not a
predeclared part of the original experiment. A development-only trial also
removed beam search and repetition controls, but its first two development
scores fell to 20.95 and 12.60. That trial was stopped before any corrected
test evaluation; its artifacts and development diagnostics are retained in
`runs/automl-full-prompt2model-decoding-correction/`. Based on that development
feedback, the final fix removes only the forced minimum length, preserving
the retrieved student's beam search, length penalty, repetition controls,
architectural beginning/end tokens, and the original 512-token output cap.
Thus the decoder choice used development feedback after the original test
results had been seen; it was not predeclared. All three Temporal students
are retrained from the same
retrieved checkpoint on their original splits, and development selection
uses the corrected decoder. All three corrected checkpoints must be frozen
before any corrected test evaluation. The nine other comparator artifacts
and predictions are reused unchanged; T5-small has none of the affected
summarization defaults.

`scripts/automl_minlength_correction.py` records the old settings, the new
settings, code hashes, the fact that original test results were seen, and
separate corrected artifacts. Original results remain available under
`runs/automl-full-prompt2model/`. The final figure must use the separately
validated combined results in the correction directory and is written to
`figures/automl_full_prompt2model_minlength_corrected/`.

## Model-role decision

Prompt2Model distinguishes the teacher LLM, which parses prompts and
generates data, from the retrieved student model, which is fine-tuned and
used for downstream inference. The user has been asked which role they
intend for Qwen3-32B. The user approved option 1 below.

1. Full pipeline (recommended for a Prompt2Model comparison): use
   Qwen/Qwen3-32B for every generative LLM component, retain dataset and
   model retrieval, then fine-tune the retrieved model. P2S uses the same
   Qwen3-32B checkpoint for construction and inference. This matches the
   teacher and prompt information, but does not match inference model size.
2. Same inference backbone: fine-tune Qwen3-32B on retrieved and generated
   data and compare with P2S using frozen Qwen3-32B. Dataset retrieval
   remains enabled, but model retrieval no longer chooses the backbone.
   This must be described as a fixed-backbone Prompt2Model variant.
   Full-weight versus parameter-efficient fine-tuning must be specified
   before executing this option.

These options answer different questions; neither warrants claiming all
resources are controlled merely because Qwen3-32B appears in both methods.

## Shared experimental controls

- Supply identical task descriptions, output conventions, and three
  demonstrations to both methods. Reuse `data/mconala-pe-prompt.txt` and
  `data/temporal-pe-prompt.txt` as the starting specifications.
- Use 207 MCoNaLa-ja evaluation items after excluding the three IDs in
  `data/mconala-pe-exclude-ids.json`, and the same cached 400 Temporal items.
- Exclude target benchmark sources from retrieval candidates before
  selection and inspect retrieved/generated rows for demonstration and
  test overlap. Do not expose test labels to parsing, generation,
  transformation, optimization, or model selection.
- Freeze the exact Qwen checkpoint, prompts, retrieval catalog revisions,
  row provenance, development partitions, budgets, inference settings,
  and implementation before scoring on held-out test examples.
- Use three predeclared seeds with a single configuration per method and
  task if reporting across-run means. Historical P2S runs used different
  configurations and cannot serve as those repetitions. Save all outcomes,
  including prompt fallbacks and unsuccessful retrievals.
- Record generation/optimization tokens, retrieved and synthetic data
  counts, training GPU time, and downstream model size. Do not describe
  equal teacher access as equal compute or deployment cost.
- Report corpus ChrF++ with complete predictions. A direct Qwen3-32B
  prompt-and-demonstrations control can establish whether either method
  improves on the starting model; it need not add a bar to the final figure.

## Full Prompt2Model stages to restore

Use the upstream pipeline rather than the legacy generation-only wrapper:

1. Parse the task description and demonstrations with Qwen3-32B.
2. Retrieve dataset descriptions with DataFinder; rank candidates, select
   datasets and columns, and preserve the full selection record. Allow an
   explicit no-relevant-dataset outcome. The original paper reports no
   relevant retrieved dataset for Temporal; successful retrieval is not
   guaranteed by enabling the stage.
3. Generate synthetic examples using the upstream diversity conditioning,
   temperature annealing, and label aggregation. Preserve the demonstration
   information. If using the later repository's data transformation module,
   identify it as a repository extension and retain transformation records.
4. Use Qwen3-32B to generate the hypothetical model description, then
   retrieve models using BM25 and the upstream popularity/size rules.
   Explicitly enable HyDE: the checked-out code defaults to disabling it.
5. Combine permitted retrieved and generated training data, fine-tune the
   selected student, and use only development data for checkpoint selection.
6. Freeze all selected artifacts, then evaluate on the shared test sets.

Data quotas, training settings and seed count are now frozen in the
executable manifest above. Do not
silently substitute a handpicked model or dataset when retrieval fails.

## Earlier preflight findings and resolutions

- Upstream checkout: `third_party/baselines/prompt2model`, commit
  `d4cd23d50c8f5edc5755ab487bcee18121d42a4f` (April 23, 2024), a shallow
  clone. This is later than the 2023 paper; document implementation
  differences rather than call it an exact paper reproduction.
- `scripts/baselines/run_p2m.py` omits both retrievers, hardcodes
  Flan-T5-base, and supplies task descriptions without demonstrations.
  Its docstring describes retrieval, but its executed code does not.
  Its configurable teacher name does not establish which teacher produced
  every archived run; inspect execution provenance before making that claim.
- The existing baseline environment contains Transformers 4.44.2,
  datasets 2.21.0, and LiteLLM 1.98.0. Package metadata checks found no
  installed distributions for tevatron, retriv, faiss-cpu, or peft.
  Retrieval compatibility has not yet been smoke-tested.
- September 24 network checks found that the HTTPS upstream URLs for
  `dataset_index.json`, `reranking_dataset_index.json`, and `model_info.tgz`
  return a 705-byte HTML page, not the required indexes. The current GitHub
  main-branch dataset-index path returns 404. Recover versioned upstream
  catalogs or rebuild and freeze catalogs while disclosing the change;
  retrieval is not yet operational.
- Both A100 80GB GPUs were occupied by other Gemma experiment servers at
  inspection. Do not stop those jobs to launch this campaign. A local
  Qwen3-32B checkpoint was not found in the specific caches inspected;
  that is not an exhaustive statement about all workspace storage.
- No new GPU job or paid API request was launched during the initial
  preflight. Following authorization, the new scope was registered while
  retaining the stop guard for unrelated work. The occupied GPU jobs were
  verified to be temporary synthetic throughput diagnostics, scheduled
  only while awaiting a new research scope. They yielded to this campaign;
  the action and process-identity checks are recorded in
  `runs/local-throughput-profile/yielded-to-automl.json`.

## Existing figure

`figures/automl_pilot/automl_comparison.pdf` remains a historical pilot
figure. Its 11.39/15.06 baseline scores are not measurements of the full
retrieval pipeline. Keep those underlying data intact and replace the
comparison figure only after the revised experiment has actual results.
The completed replacement is
`figures/automl_full_prompt2model_minlength_corrected/comparison.pdf`.

## Retrieved student's Japanese tokenizer limitation

A post-run audit on the shared MCoNaLa adaptation pool, without using test
examples, found that every one of its 1,000 Japanese instructions produces
unknown tokens under the retrieved T5-small tokenizer. For example,
`文字列\`s\`から先頭の3文字を抽出する` reconstructs as
`<unk>s<unk>3<unk>`. The audit is saved in
`runs/automl-full-prompt2model/tokenizer-audit.json`. This information loss
limits the retrieved student and helps interpret its poor score. Its model
choice is preserved as the actual retrieval outcome, not replaced after
viewing results. The comparison consequently measures this pipeline
instantiation, not the superiority of skill adaptation over a suitably
matched multilingual fine-tuning backbone.

Sources:

- https://arxiv.org/html/2308.12261v1
- https://github.com/neulab/prompt2model/tree/d4cd23d50c8f5edc5755ab487bcee18121d42a4f
