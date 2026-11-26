# Data-acquisition study: what P2S retrieves, and how data choices change the final skill

Prepared 2026-11-12 for reviewer concerns W1/W2 and questions Q1/Q2. Campaign
`data-study-20261112-v1`; artifacts in `runs/data-study-20261112/`; code in
`scripts/data_study.py`, `scripts/data_study_gatecheck.py`,
`scripts/data_study_metrics.py`; configuration in `configs/data_study.json`.

Setup. Qwen3-32B solver (BF16, temperature 0, thinking off), GPT-5.5 reflector.
Within each target, the P2S optimizer, schedule (5 rounds x 5 proposals; 1,000
items per pool = 500 reflection / 350 acceptance / 150 selection), GPT-5.5
one-shot seed skill, scorer and decoding are fixed; **only the acquired data
changes**. Every pool is screened against target test inputs (questions and
25-token passage spans); test labels were opened only after all 34
optimizations were frozen. `selected` = final skill chosen on the pool's own
selection split among {format-only contract, seed, accepted checkpoints};
`last` = last accepted checkpoint (no terminal selection), which isolates what
optimizing on that data did to the skill. One test evaluation per skill; AIME
has 120 items (one item = 0.83 pp), DROP and SQuAD 1,000 each.

Implementation notes. The first GPT-5.5 seeds wrapped the whole skill in
`<answer>` tags with HTML-escaped inner tags; runs started from them were
discarded before any test evaluation (`runs/data-study-20261112/superseded-broken-seed/`)
and the authoring prompt was corrected. The final AIME seed instructs
answer-only output (no written reasoning), so the seed itself scores 1.7% on
AIME versus 15.8% for the format-only contract; every AIME arm starts from it.

## D1. Difficulty mismatch (W2)

### Would the gates accept easier data? (unchanged pipeline)

Request: "I want a model that answers math olympiad questions." Dataset-level
check runs the unchanged `closedloop_auto` acquisition on one named HF dataset
at a time. Item-level check applies the unchanged fit gate and answerability
screen to five random draws of cleaned items from each source.

Dataset level (unchanged pipeline):

| HF dataset | Math-olympiad request | Reason |
|---|---|---|
| openai/gsm8k | rejected | answer column is a worked solution (style = long text), not difficulty |
| EleutherAI/hendrycks_math (MATH, levels 1-5) | **accepted** | |
| nvidia/OpenMathInstruct-2 | **accepted** | |
| SuperSecureHuman/competition_math_hf_dataset (MATH) | **accepted** | |
| AI-MO/NuminaMath-1.5 (olympiad-level) | rejected | sample validation (raw answer/solution columns) |

Item level (cleaned integer-answer items; acceptance over 5 draws; pass rate of the pipeline's own spec seed on 40 items):

| Pool source | Accepted draws | Seed pass rate |
|---|---:|---:|
| GSM8K | 5/5 | 100% |
| MATH levels 1-2 | 5/5 | 90% |
| OpenMathInstruct-2 | 5/5 | 72% |
| MATH (all levels) | 5/5 | 85% |
| MATH level 5 | 5/5 | 70% |
| Olympiad | 4/5 | 48% |

For the DROP-style request worded here ("... counting, arithmetic, sorting, or
comparing dates and numbers"), the GPT-5.5 schema verdict rejected
`rajpurkar/squad` and `allenai/sciq` as extractive QA, so the existing
relevance check does catch a mismatch when the request names the reasoning
type. The historical DROP run, whose request did not, accepted both. (The
DROP item-level numbers are not reported: the fit gate shows only the first
500 characters of an input, which hides the question after long passages.)

Answer to the reviewer's GSM8K question: **yes**. Raw `openai/gsm8k` was
rejected only because its answer column contains worked solutions (format),
not because of difficulty; cleaned GSM8K items pass every existing gate in all
draws. The gates also accept MATH (all levels) and OpenMathInstruct-2
(largely augmented GSM8K/MATH). Our own historical DROP run accepted SQuAD and
SciQ, i.e. easy extractive QA, for a discrete-reasoning request.

### Does optimizing on easier data hurt the target?

AIME (test accuracy %, Direct = format-only contract 15.8):

| Pool (difficulty) | Runs | Selected | Last checkpoint | Last, per run |
|---|---:|---:|---:|---|
| GSM8K | 3 | 18.9 ± 2.9 | 17.2 ± 5.7 | 19.2, 21.7, 10.8 |
| GSM8K, seed-failed items only | 1 | 15.8 | 0.0 | 0.0 |
| MATH levels 1-2 | 1 | 15.8 | 5.8 | 5.8 |
| Original P2S banks (OpenMathInstruct-2 + MATH) | 1 | 15.8 | 19.2 | 19.2 |
| MATH level 5 | 3 | 19.4 ± 3.2 | 21.1 ± 0.5 | 20.8, 21.7, 20.8 |
| Olympiad (NuminaMath-1.5 olympiads/cn_contest) | 3 | 18.6 ± 4.1 | 21.1 ± 3.8 | 16.7, 23.3, 23.3 |

DROP (EM %, Direct 63.1, seed 66.2):

| Pool | Selected | Last checkpoint |
|---|---:|---:|
| SQuAD train (what P2S historically retrieved) | 63.3 | 63.3 |
| SQuAD + SciQ (exact historical banks) | 64.4 | 64.4 |
| SQuAD, seed-failed items only | 55.8 | 55.8 |
| DROP train (matched reference; benchmark training data) | 66.2 | 68.0 |

Findings.
- Optimizing on easier data is **risky, not uniformly harmful**. On AIME, 3/5
  easy-data last checkpoints fell below Direct (10.8, 0.0, 5.8), while all 6
  difficulty-matched runs (MATH L5, olympiad) stayed at or above it
  (16.7–23.3; one-sided Mann-Whitney on last-checkpoint gains, p = 0.033).
  Two GSM8K runs did improve AIME (19.2, 21.7), largely by restoring
  step-by-step reasoning that the answer-only seed had removed.
- The harmful skills specialize to the easy distribution: e.g. GSM8K-derived
  rules for parsing "each/per/remaining" word problems while keeping
  answer-only output. They improve the pool's own selection split, which
  therefore cannot reveal the mismatch.
- Terminal selection (which keeps the user prompt as a candidate) prevented
  the catastrophic cases from shipping: every harmful AIME last checkpoint was
  replaced by the contract. It did not help on DROP, where the SQuAD-hard skill
  shipped at -7.3 pp versus Direct, and it sometimes discarded real gains on
  matched data (MATH L5 s0, olympiad s2).
- Filtering easy data to "items the current skill fails" (the existing
  difficulty filter) made things worse on both targets (AIME last 0.0; DROP
  55.8): the residual failures of an easy source are dominated by label noise,
  formatting quirks and distribution-specific items, not by target-like
  difficulty.

### D1(c). Difficulty-alignment gate

Opt-in gate added to `closedloop_auto.py` (`--difficulty-gate`, default off):
after the existing checks, GPT-5.5 sees the request and 8 candidate items
(no source name) and rates difficulty relative to what the request implies
(1 = far easier ... 3 = matched ... 5 = far harder); banks rated below 3 are
rejected. It uses no target data.

DDataset level (unchanged pipeline):

| HF dataset | Math-olympiad request | Reason |
|---|---|---|
| openai/gsm8k | rejected | answer column is a worked solution (style = long text), not difficulty |
| EleutherAI/hendrycks_math (MATH, levels 1-5) | **accepted** | |
| nvidia/OpenMathInstruct-2 | **accepted** | |
| SuperSecureHuman/competition_math_hf_dataset (MATH) | **accepted** | |
| AI-MO/NuminaMath-1.5 (olympiad-level) | rejected | sample validation (raw answer/solution columns) |

Item level (cleaned integer-answer items; acceptance over 5 draws; pass rate of the pipeline's own spec seed on 40 items):

| Pool source | Accepted draws | Seed pass rate |
|---|---:|---:|
| GSM8K | 5/5 | 100% |
| MATH levels 1-2 | 5/5 | 90% |
| OpenMathInstruct-2 | 5/5 | 72% |
| MATH (all levels) | 5/5 | 85% |
| MATH level 5 | 5/5 | 70% |
| Olympiad | 4/5 | 48% |

For the DROP-style request worded here ("... counting, arithmetic, sorting, or
comparing dates and numbers"), the GPT-5.5 schema verdict rejected
`rajpurkar/squad` and `allenai/sciq` as extractive QA, so the existing
relevance check does catch a mismatch when the request names the reasoning
type. The historical DROP run, whose request did not, accepted both. (The
DROP item-level numbers are not reported: the fit gate shows only the first
500 characters of an input, which hides the question after long passages.)

## D2. Number of datasets versus examples per dataset (Q1)

SQuAD target (EM %, Direct 76.9, seed 75.5). Ten MRQA non-SQuAD sources at a
fixed 1,000 items: each source alone (1x1000), five random pairs (2x500), and
all ten (10x100, three sampling seeds).

| Mixture | Runs | Selected | Last checkpoint | Range (last) |
|---|---:|---:|---:|---|
| 1 source x 1,000 | 10 | 81.4 ± 2.9 | 81.9 ± 2.4 | 77.7–85.7 |
| 2 sources x 500 | 5 | 81.9 ± 1.7 | 82.3 ± 1.4 | 80.4–84.4 |
| 10 sources x 100 | 3 | 82.4 ± 2.6 | 82.4 ± 2.6 | 79.7–84.9 |

Every one of the 18 pools improved over Direct (+0.8 to +8.8 pp). Mixing
sources did not raise the mean, but narrowed the spread of outcomes: the
worst single source (HotpotQA, 77.7) is worse than every pair and every
10-source mixture. Which source is chosen matters more (8.0 pp range across
single sources) than how many are mixed. For comparison, on fixed SQuAD proxy
data the optimizer choice spans 81.0–83.2 (P2S, GEPA, SkillOpt; Qwen3-8B,
`paper/reviewer_skillopt.md`) — a different solver scale, so indicative only.
Practical answer to Q1: when the right source is unknown, spreading the budget
over several validated sources is the safer default; it buys robustness, not a
higher mean.

## D3. Intermediate data-quality metrics (Q2)

Per pool, before any optimization: blinded GPT-5.5 ratings of task relevance
and difficulty alignment (3 calls x 10 items), a blinded reference-answer
audit (30 items), seed-skill pass rate on the pool (headroom), embedding
diversity and number of sources. Analysis-only oracle metrics use target test
**inputs** (never labels): embedding centroid similarity and coverage, and
the seed's pass-rate gap between pool and target. Full table:
`paper/data_study_metrics.md`.

Spearman correlation with the last-checkpoint test gain over Direct:

| Metric (available at acquisition time unless marked) | D1 pooled, AIME + DROP (n=16) | D2 SQuAD (n=18) |
|---|---:|---:|
| LLM difficulty alignment | **+0.65 (p = 0.007)** | -0.29 |
| LLM task relevance | +0.51 (p = 0.044) | n/a (all 5/5) |
| Seed pass rate headroom | +0.14 | -0.01 |
| Reference-answer error rate | +0.06 | -0.15 |
| Embedding centroid similarity (oracle) | +0.58 (p = 0.018) | +0.03 |
| Embedding coverage of target (oracle) | +0.49 (p = 0.056) | -0.02 |

Across the mismatch studies, the blinded difficulty rating predicts the final
gain at least as well as the oracle embedding metrics that need target inputs.
Pools rated "far easier" (< 2) averaged -1.9 pp with 4/10 below Direct; pools
rated >= 2 averaged +5.3 pp with 0/6 below Direct. Once relevance and
difficulty are matched (D2: all rated 5/5 relevant, ~3 difficulty), none of
the metrics distinguishes good from mediocre sources; residual differences
are not explained by these intermediate metrics or by label-noise rates up to
27%.

Caveats. Runs sharing a source are not independent (seeds reuse the same
candidate list), so p-values are descriptive. Most arms have one optimization
run; AIME has 120 test items. Ratings come from a single LLM judge, not
humans. The olympiad and MATH-L5 pools are themselves rated "easier" than an
olympiad request (about 2/5), so no pool here truly matches AIME difficulty.

## Implications for the paper (W1)

- The data step changes outcomes more than the optimizer does: across data
  choices for one target, final scores span 8 pp (SQuAD) to 23 pp (AIME last
  checkpoints), versus about 2 pp across optimizers on fixed data.
- The existing gates check task type, answer format, language, input
  completeness and answerability, but not difficulty; easier data passes them.
  A request-conditioned difficulty rating is a cheap, label-free check that
  tracks downstream gains here and could be reported as part of acquisition.
- Terminal selection that keeps the user prompt as a candidate is an
  important safeguard against mismatched data, but it is evaluated on the
  same mismatched distribution and is therefore not sufficient.
