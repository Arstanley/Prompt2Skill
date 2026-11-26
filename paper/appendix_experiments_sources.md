# Experimental appendix source audit

Prepared for the attached `prompt2skill-3.pdf` on 2026-09-24. This audit
documents the NEW `appendix_experimental_details.tex`; it does not change
experiment outcomes or launch any model calls.

## Manuscript authority and labels

- Current manuscript text: `/tmp/p2s-paper-3-clean.txt` extracted by the parent.
- Completed main table supplied by the user:
  `/home/colligo/.codex/attachments/c5b259c1-0f51-4f08-863e-34fb84306fa6/Pasted text.txt`.
  This attachment, not the evolving `paper/main_table.*`, controls reported
  scores and the 19-pair aggregate in this appendix.
- Labels: `app:datasets` (entire experimental section),
  `app:benchmark_metrics`, `app:implementation`, `app:baselines`,
  `app:ablations`, `app:aggregation`, `app:automl_scoring`.
- New equation labels: `eq:appendix_model_relative_gain`,
  `eq:appendix_overall_relative_gain`.
- The source uses literal Figure 3(a)/(b) to match the supplied PDF because
  its original figure labels are unavailable. Replace with the manuscript's
  existing figure label at integration if desired.

## Benchmark evidence

- SearchQA: `scripts/test_eval_qa_qonly.py`, especially `main`, `_norm`, and
  the answer-containment check. `prompt2skill/bench/skillopt_envs.py` defines
  the materialized SkillOpt 400/200/1400 split. Only its 1400 test items
  enter this evaluation. The original retrieval snippets are not passed.
- SQuAD: `scripts/test_eval_squad.py:32-85,127-145`: fixed seed-0 shuffled
  validation subset, passage+question input, custom normalization, all
  reference strings. Do not call this byte-identical to the official scorer:
  nonalphanumeric characters are replaced by spaces in this implementation.
- AIME: `scripts/test_eval_math.py:32-87,124-143`: the two named collections,
  answer extraction, numeric tolerance. AIMO's upstream `train` name does
  not make those 90 items optimization examples in this experiment.
- Spreadsheet: `runs/sb-test-evals/split.json` was read: train80/val40/test280,
  source `skillopt_id_split`. `scripts/test_eval_skill.py` sets40 turns;
  `prompt2skill/rollout/t2s_local.py` scores output workbook answer positions.
  `paper/domain_baseline_protocol.md` documents the279-task exclusion,
  legacy280 summaries, and trace-verified context-capacity rejection policy.
  Do not assert identical denominators for every historical spreadsheet row.

## Test exposure and proxy handling

- `scripts/closedloop_qa_v2.py:214-245` loads target question text and uses
  normalized suffix checks against it; `clean_fetch` deduplicates against
  training+frozen-selection prefixes. The source is the pinned
  `openaccess-ai-collective/jeopardy` bank (line47), not newly discovered
  from every main-run request.
- `scripts/closedloop_auto.py:484-534,975-983` loads target input text from
  exclusion JSON, removes inputs containing normalized questions, and
  deduplicates using120-character normalized prefixes.
- `scripts/launch_matrix_rgpt.sh`, `launch_3seed_matrix.sh`, and
  `configs/model_extension.json` give the source denylist identifiers.
- These mechanisms do NOT prove zero contamination or prohibit all target
  input exposure. Target references are not used for candidate optimization.
- `closedloop_auto.py:743` has the known synthesis fallback from empty train
  to frozen validation examples. The proof appendix must remain conditional
  on true independence; the experimental appendix only claims terminal
  score use, not content isolation for every fallback path.
- Generic source-discovery gates can inspect records before later pool
  fetching; do not say every proxy item is an untouched iid sample.

## Inference and budgets

- `scripts/test_eval_qa_qonly.py`, `test_eval_squad.py`, `test_eval_math.py`:
  target-test output limits300/600/7000, requested temperature0 and seed0.
- `prompt2skill/llm_bridge.py`: default8192-token limit, local no-thinking
  extras, local-only seed argument, remote retries can drop unsupported
  temperature parameters. Never assert uniform deterministic decoding.
- `prompt2skill/rollout/t2s_local.py:67-81,132-143`:
  spreadsheet temperature0.7 and40-turn evaluation setup. Its passed
  `ModelSettings.max_tokens` is unset, so bridge8192 default applies.
- `scripts/closedloop_qa_v2.py:250-259`: proxy max600.
- `scripts/closedloop_auto.py:677-689`: proxy default1200 nonnumeric and7000
  numeric, with an environment override. The manuscript says 'by default'
  rather than assigning this value to every historical API call.
- `closedloop_qa_v2.py:276-351`, `closedloop_auto.py:698-735`, and
  `closedloop_sb.py:343-356`: requested reflective temperature0.9/max6000;
  diagnosis-mode target rephrasing max1500.
- Text batch defaults: `closedloop_qa_v2.py:354-378` and
  `closedloop_auto.py:872-888`:400bootstrap,150selection,250reflection,
  +150reflection/round,120acceptance. Requests may underfill.
- Stopping: `closedloop_qa_v2.py:477-482` and
  `closedloop_auto.py:997-1011`:3 no-accept rounds, or maxrounds.
- Spreadsheet: `closedloop_sb.py:318-384`:22bootstrap requested,
  12selection,8reflection/round,10acceptance/round. `gen_items` returns
  full session yield, potentially overshooting. Saved `loop-sb0` has202
  training items after3 rounds despite the much smaller nominal targets.
- Standard launches: `scripts/launch_matrix_rgpt.sh`,
  `scripts/launch_3seed_matrix.sh`, `scripts/launch_gpt55_leg.sh`,
  `scripts/launch_solver_sweep.sh`, `scripts/launch_sb_loop.sh`, and
  `configs/model_extension.json`.
- Main Qwen diagnostic SearchQA launch flags were not fully recoverable
  from those scripts. Avoid inventing exact requested candidate-call count.
  Read states directly:
  - `work/loop-qa-32b-diag{,-rep2,-rep3}/state.json`: completed6,5,6 rounds,
    five usable candidates every round.
  - `work/loop-qa-8b-diag{,-rep2,-rep3}/state.json`: completed4,4,4 rounds,
    five usable candidates every round.
  - Haiku main paths completed3,3,3; GPT main paths6,5,5, with variable
    usable candidate counts in its first run. The appendix distinguishes
    saved recipe limits from observed counts rather than claiming one
    uniform main-table setting.
- Model extension config provides Llama SearchQA6rounds/6proposals,
  SQuAD5/5,AIME4/5. This config contains other models outside the supplied
  manuscript; no additional result rows were imported.

## Replication and baseline evidence

- `scripts/launch_3seed_matrix.sh:21-35` copies spec+banks+seed into fresh
  SQuAD/AIME workspaces. This invalidates unqualified 'independent
  end-to-end data-acquisition runs'.
- `scripts/make_main_table.py:39-80` supplies historical artifact mappings,
  not numerical authority. `statistics.stdev` is used for sample SD.
- `paper/qwen32b_skills_sources.json` verifies Qwen32 final skill mapping.
  Spreadsheet uses one effective draft body with repeated evaluations.
- `work/loop-sb-haiku/state.json` has3rounds,0accepted;
  `work/loop-sb-gpt55/state.json` has3rounds,2accepted.
  Existing selected-artifact provenance gives Haiku seed and GPT refined
  skill, as established in the parent task's prior code audit.
- `configs/domain_baselines/manifest.json`: exact external source revisions,
  reference-file inclusion and SHA256 values, human authorship UNVERIFIED.
  The appendix includes pinned repository links and abbreviated revisions;
  full hashes remain in the manifest.
- `configs/domain_baselines/generated/{qa,math,spreadsheet}/request.json`,
  `generation.json`, and `response.json`: one Qwen32 author request/domain,
  temperature0,seed0,max6000. QA request directly inspected here.
  `paper/domain_baseline_protocol.md` documents reuse across all solvers.
- `configs/domain_baselines/text_adapter.txt` and baseline runner implement
  identical answer-format wrappers for Off-the-shelf and LLM-generated.
- Direct AIME uses `runs/math-evals/direct-skill/SKILL.md` in the launch
  scripts, not the evaluator's step-by-step default skill. Its exact body
  is also archived by the existing all-skills appendix.
- Tool/output budgets match; instruction lengths, construction compute,
  author model and text prompt bodies do not. Do not interpret main-system
  comparison as component-level causality.

## Figure3 ablations

- Seed protocols/configs:
  `paper/seed_initialization_protocol.md`,
  `configs/seed_initialization{,_qwen8b,_gpt55}.json`,
  `configs/seed_initialization_schedule.json`,
  `paper/seed_initialization_table.md`.
  The original Qwen32 config still says3 repeats but scheduling was reduced
  to1. Figure3 has one run/condition, no run-variance estimate.
  Scope in the experimental appendix is just SearchQA/SQuAD in the PDF;
  other historical ablation cells are not silently added.
- Optional examples:
  `paper/optional_examples_protocol.md`, `configs/optional_examples.json`,
  `scripts/optional_examples_ablation.py`,
  `runs/optional-examples/{status,results}.json`, and
  `paper/optional_examples_table.md`.
- Config:5rounds,5proposals,250initial,150growth,120acceptance,150selection,
  no score stopping, sourcecap24,rowcap4000,synthcallcap200.
- Full four-example sets are frozen in config with hashes; SearchQA
  demonstrations come from `skillopt_data/searchqa_split/train/items.json`;
  SQuAD from training revision7b6d24c440a36b6815f21b70d25016731768db1f.
- Focused results: k1/k4 SearchQA P2S61.142857/60.928571%, Direct50.642857/
  52.071429%; SQuAD P2S80.0/70.3%, Direct74.6/79.0%. Directk0:
  SearchQA60.857143%,SQuAD70.5%.
- Both matched P2Sk0 scores are null. Figure3 substitutes historical
  main-table means64.0/76.8 and its caption discloses this. The appendix
  repeats the qualification rather than presenting those as matched results.
- Broader component-ablation work has changed after the attached PDF and
  is deliberately out of scope here. No unfinished campaign is described
  as a completed result.

## Aggregation and AutoML

- Parent verified19-pair gains from attached roundedmeans:
  Direct36.113245%;Off-the-shelf82.986709%.
  The appendix defines arithmetic means of pairwise relative gains;
  Llama's missing spreadsheet pair is excluded. Per-model AvgDelta differs
  from an equal-weighted mean across the five model-level aggregates.
- AutoML archive `runs/automl-appendix-audit-20260923/results.json` directly
  inspected: SacreBLEU2.6.0, metric signature
  `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`.
- MCoNaLa excludes three listed demonstrationIDs,207items; Temporal400.
  All six example-conditioned reported P2S artifact sets have0 outputs at
  the legacy500/400character storage limits. Some OTHER archived conditions
  reach these limits. No missing outputs were fabricated or regenerated.
- Existing `paper/automl_appendix.tex` and `paper/automl_pilot_audit.md`
  distinguish modifiedPrompt2Model from originalsystem and explain backbone,
  demoaccess and historicalconfiguration differences. No proposed LoRA or
  newQwen8 result is described as completed.

## Integration checks

- Correct the main setup's 'four baselines' to 'three baselines'.
- Replace missing experimental cross-references with labels above.
- Do not restore 'human-authored' for external skills.
- Do not restore 'three independent end-to-end runs' for every condition.
- Preserve spreadsheet denominator and Figure3k0 caveats in the final PDF.
