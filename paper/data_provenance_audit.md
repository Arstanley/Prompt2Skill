# Optimization-data provenance (E1)

Saved proxy items in the checkpoints of completed main-table P2S evaluations. *Retrieved* items are Hugging Face rows projected onto the task's input/answer columns by a fixed column map (no LLM rewriting). *Generated* items were written by an LLM or data agent. Source attribution re-streams each recorded bank up to its recorded cursor at the current hub revision and exact-matches the mapped input; legacy revisions were not pinned, so unmatched items are left unattributed.

## Per task (unique checkpoints)

| Task | Checkpoints | Saved items | Retrieved | Generated | Unattributed retrieved | Requested acceptance items | Acceptance provenance |
|---|---:|---:|---:|---:|---:|---:|---|
| searchqa | 18 | 17250 | 17250 (100.0%) | 0 (0.0%) | 0 | 10200 | retrieved (clean_fetch; items not saved) |
| squad | 18 | 16050 | 16050 (100.0%) | 0 (0.0%) | 0 | 9360 | retrieved (clean_fetch; items not saved) |
| aime | 18 | 14250 | 14250 (100.0%) | 0 (0.0%) | 0 | 7680 | retrieved (clean_fetch; items not saved) |
| spreadsheet | 3 | 812 | 0 (0.0%) | 812 (100.0%) | 0 | — | generated |

**Overall saved items:** 48362; retrieved 47550 (98.3%), generated 812 (1.7%). Counts are per unique checkpoint; evaluation replicates that reuse a checkpoint are not double-counted.

## Retrieved items by source bank

| Task | Source | Items | Share of task's retrieved items |
|---|---|---:|---:|
| searchqa | `openaccess-ai-collective/jeopardy` | 17250 | 100.0% |
| squad | `allenai/sciq` | 16050 | 100.0% |
| aime | `nvidia/OpenMathInstruct-2` | 14232 | 99.9% |
| aime | `SuperSecureHuman/competition_math_hf_dataset` | 18 | 0.1% |

## Upstream origin of retrieved rows

Some retrieved corpora are themselves LLM-generated. `nvidia/OpenMathInstruct-2` labels each row's `problem_source`; `augmented_*` problems were written by Llama-3.1-405B-Instruct, the others are original MATH/GSM8K problems.

| Task | Source:origin | Items | Share of task's retrieved items |
|---|---|---:|---:|
| aime | `nvidia/OpenMathInstruct-2:augmented_math` | 9339 | 65.5% |
| aime | `nvidia/OpenMathInstruct-2:math` | 2452 | 17.2% |
| aime | `nvidia/OpenMathInstruct-2:augmented_gsm8k` | 1975 | 13.9% |
| aime | `nvidia/OpenMathInstruct-2:gsm8k` | 466 | 3.3% |

## Experiments with no retrieved data

| Experiment | Retrieved | Generated | Note |
|---|---:|---:|---|
| NLP AutoML (MCoNaLa-ja, Temporal) | 0 | 1,000 per task | DataFinder retained no rows; shared Qwen3-32B generated pool (benchmark-family datasets blocked) |
| Component ablation: synthesis from description | 0 | all | Qwen3-8B / SQuAD, 75.7% EM vs 71.1% retrieved |

## Limitations

- Acceptance batches (requested 120 items per round) were drawn and discarded without saving; their provenance follows from the code path (retrieval-only `clean_fetch` in every main-table text run) but their realized counts are unknown.
- Attribution uses current hub revisions; an unattributed item is not evidence of generation.
- Rows of third-party synthetic corpora count as retrieved because P2S did not generate them; see the upstream-origin table.
- Spreadsheet data-agent sessions had retrieval tools; no session's DATASET_NOTES.md cites an external source (keyword screen; listed in the JSON if any do).

Regenerate with `/usr/bin/python scripts/audit_data_provenance.py`.
