# Retrieved sources and retrospective test-overlap screen

Completed main-table P2S evaluations, including model extension; not canceled runs or separate ablations.

HTML-unescaped Unicode NFKC/casefold alphanumeric tokens. Exact question match; full normalized question containment (>=20 chars, >=4 tokens); near-question five-token-shingle Jaccard >=0.8 OR SequenceMatcher character ratio >=0.9 (>=8 tokens, candidate retrieval shares a three-token shingle); full passage containment or >=0.8 target-passage five-shingle coverage (>=20 tokens). No answer-only matching. Lexical flags require review; these checks do not detect arbitrary paraphrases or pretraining exposure.

**Coverage limits:** No pinned historical dataset revisions or item-level source IDs in legacy pools. Train split inferred from loader default. No comprehensive acceptance/discovery-preview audit. Spreadsheet workbook and initial-draft provenance not certified. Zero flags are not a contamination-free guarantee.

Banks listed below were recorded as discovered; a positive cursor indicates attempted bulk fetching, not a known number of retained items. Exact item-to-bank attribution was discarded by legacy mapping. The named train split is inferred, and historical revisions are unavailable.

| Model | Test | Run | Recorded banks / generation | Saved unique inputs | Flagged inputs | Checkpoint |
|---|---|---:|---|---:|---:|---|
| Qwen3-8B | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 5320] | 850 | 0 | `work/loop-qa-8b-diag` |
| Qwen3-8B | searchqa | 2 | openaccess-ai-collective/jeopardy [cursor 5320] | 850 | 0 | `work/loop-qa-8b-diag-rep2` |
| Qwen3-8B | searchqa | 3 | openaccess-ai-collective/jeopardy [cursor 5320] | 850 | 0 | `work/loop-qa-8b-diag-rep3` |
| Qwen3-8B | squad | 1 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-auto-8b-rgpt` |
| Qwen3-8B | squad | 2 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `work/loop-squad-8b-rgpt-rep2` |
| Qwen3-8B | squad | 3 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `work/loop-squad-8b-rgpt-rep3` |
| Qwen3-8B | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `work/loop-math-8b-rgpt` |
| Qwen3-8B | aime | 2 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `work/loop-math-8b-rgpt-rep2` |
| Qwen3-8B | aime | 3 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `work/loop-math-8b-rgpt-rep3` |
| Qwen3-8B | spreadsheet | 1 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Qwen3-8B | spreadsheet | 2 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Qwen3-8B | spreadsheet | 3 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Qwen3-32B | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `work/loop-qa-32b-diag` |
| Qwen3-32B | searchqa | 2 | openaccess-ai-collective/jeopardy [cursor 6400] | 1000 | 0 | `work/loop-qa-32b-diag-rep2` |
| Qwen3-32B | searchqa | 3 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `work/loop-qa-32b-diag-rep3` |
| Qwen3-32B | squad | 1 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-32b-rgpt` |
| Qwen3-32B | squad | 2 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `work/loop-squad-32b-rgpt-rep2` |
| Qwen3-32B | squad | 3 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `work/loop-squad-32b-rgpt-rep3` |
| Qwen3-32B | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1600]; SuperSecureHuman/competition_math_hf_dataset [cursor 760] | 1000 | 0 | `work/loop-math-rgpt` |
| Qwen3-32B | aime | 2 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `work/loop-math-rgpt-rep2` |
| Qwen3-32B | aime | 3 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `work/loop-math-rgpt-rep3` |
| Qwen3-32B | spreadsheet | 1 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Qwen3-32B | spreadsheet | 2 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Qwen3-32B | spreadsheet | 3 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Claude Haiku 4.5 | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 4240] | 700 | 0 | `work/loop-qa-haiku-rgpt` |
| Claude Haiku 4.5 | searchqa | 2 | openaccess-ai-collective/jeopardy [cursor 4240] | 700 | 0 | `work/loop-qa-haiku-rep2` |
| Claude Haiku 4.5 | searchqa | 3 | openaccess-ai-collective/jeopardy [cursor 4240] | 700 | 0 | `work/loop-qa-haiku-rep3` |
| Claude Haiku 4.5 | squad | 1 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-haiku-rgpt` |
| Claude Haiku 4.5 | squad | 2 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-haiku-rgpt-rep2` |
| Claude Haiku 4.5 | squad | 3 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-haiku-rgpt-rep3` |
| Claude Haiku 4.5 | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-haiku-rgpt` |
| Claude Haiku 4.5 | aime | 2 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-haiku-rgpt-rep2` |
| Claude Haiku 4.5 | aime | 3 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-haiku-rgpt-rep3` |
| Claude Haiku 4.5 | spreadsheet | 1 | synthetic workbook tasks | 304 | 0 | `work/loop-sb-haiku` |
| GPT-5.5 | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `work/loop-qa-gpt55` |
| GPT-5.5 | searchqa | 2 | openaccess-ai-collective/jeopardy [cursor 6400] | 1000 | 0 | `work/loop-qa-gpt55-rep2` |
| GPT-5.5 | searchqa | 3 | openaccess-ai-collective/jeopardy [cursor 6400] | 1000 | 0 | `work/loop-qa-gpt55-rep3` |
| GPT-5.5 | squad | 1 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-gpt55-rgpt` |
| GPT-5.5 | squad | 2 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-gpt55-rgpt-rep2` |
| GPT-5.5 | squad | 3 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `work/loop-squad-gpt55-rgpt-rep3` |
| GPT-5.5 | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-gpt55-rgpt` |
| GPT-5.5 | aime | 2 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-gpt55-rgpt-rep2` |
| GPT-5.5 | aime | 3 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `work/loop-math-gpt55-rgpt-rep3` |
| GPT-5.5 | spreadsheet | 1 | synthetic workbook tasks | 292 | 0 | `work/loop-sb-gpt55` |
| GPT-5.5 | spreadsheet | 2 | synthetic workbook tasks | 292 | 0 | `work/loop-sb-gpt55` |
| Gemma-4-12B-it | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma412b/searchqa/r1` |
| Gemma-4-31B-it | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `runs/model-extension-single-text/gpu1/loops/gemma431b/searchqa/r1` |
| Gemma-4-E4B-it | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 5320] | 850 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma4e4b/searchqa/r1` |
| Llama-3.2-1B-Instruct | searchqa | 1 | openaccess-ai-collective/jeopardy [cursor 5320] | 850 | 0 | `runs/model-extension/loops/llama1b/searchqa/r1` |
| Llama-3.2-1B-Instruct | searchqa | 2 | openaccess-ai-collective/jeopardy [cursor 7480] | 1150 | 0 | `runs/model-extension/loops/llama1b/searchqa/r2` |
| Llama-3.2-1B-Instruct | searchqa | 3 | openaccess-ai-collective/jeopardy [cursor 6400] | 1000 | 0 | `runs/model-extension/loops/llama1b/searchqa/r3` |
| Gemma-4-12B-it | squad | 1 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma412b/squad/r1` |
| Gemma-4-31B-it | squad | 1 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 540] | 550 | 0 | `runs/model-extension-single-text/gpu1/loops/gemma431b/squad/r1` |
| Gemma-4-E4B-it | squad | 1 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma4e4b/squad/r1` |
| Llama-3.2-1B-Instruct | squad | 1 | allenai/sciq [cursor 1600]; hotpotqa/hotpot_qa [cursor 0] | 1000 | 0 | `runs/model-extension/loops/llama1b/squad/r1` |
| Llama-3.2-1B-Instruct | squad | 2 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `runs/model-extension/loops/llama1b/squad/r2` |
| Llama-3.2-1B-Instruct | squad | 3 | allenai/sciq [cursor 1330]; hotpotqa/hotpot_qa [cursor 0] | 850 | 0 | `runs/model-extension/loops/llama1b/squad/r3` |
| Gemma-4-12B-it | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma412b/aime/r1` |
| Gemma-4-31B-it | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `runs/model-extension-single-text/gpu1/loops/gemma431b/aime/r1` |
| Gemma-4-E4B-it | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1060]; SuperSecureHuman/competition_math_hf_dataset [cursor 520] | 700 | 0 | `runs/model-extension-single-text/gpu0/loops/gemma4e4b/aime/r1` |
| Llama-3.2-1B-Instruct | aime | 1 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `runs/model-extension/loops/llama1b/aime/r1` |
| Llama-3.2-1B-Instruct | aime | 2 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `runs/model-extension/loops/llama1b/aime/r2` |
| Llama-3.2-1B-Instruct | aime | 3 | nvidia/OpenMathInstruct-2 [cursor 1330]; SuperSecureHuman/competition_math_hf_dataset [cursor 640] | 850 | 0 | `runs/model-extension/loops/llama1b/aime/r3` |
| Llama-3.2-1B-Instruct | spreadsheet | 1 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Llama-3.2-1B-Instruct | spreadsheet | 2 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |
| Llama-3.2-1B-Instruct | spreadsheet | 3 | synthetic workbook tasks | 213 | 0 | `work/loop-sb0` |

Flagged pairs and target IDs are in `runs/paper-evidence-audit/retrieval_overlap.json`. Flags are screening findings, not automatically confirmed semantic duplicates. Counts repeat for evaluation replicates that reuse one optimized skill/checkpoint; they must not be summed as independent construction runs.
