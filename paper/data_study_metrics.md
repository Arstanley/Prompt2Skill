# D3: intermediate data-quality metrics

One row per optimization run (pool). Gains are test percentage points over the format-only Direct prompt. `*_oracle` metrics use target test inputs (never labels) and are analysis-only.

| Pool | gain sel | gain last | headroom | llm_relevance | llm_difficulty | llm_difficulty_misalign | label_incorrect_rate | emb_diversity | n_sources | emb_centroid_cos_oracle | emb_target_coverage_oracle | difficulty_gap_oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aime/gsm8k/s0 | 3.3 | 3.3 | 0.53 | 1.67 | 1.00 | 2.00 | 0.00 | 0.64 | 1 | 0.60 | 0.35 | 0.45 |
| aime/gsm8k/s1 | 5.8 | 5.8 | 0.44 | 2.00 | 1.00 | 2.00 | 0.00 | 0.64 | 1 | 0.60 | 0.34 | 0.54 |
| aime/gsm8k/s2 | 0.0 | -5.0 | 0.53 | 2.00 | 1.00 | 2.00 | 0.03 | 0.65 | 1 | 0.59 | 0.34 | 0.45 |
| aime/gsm8k_hard/s0 | 0.0 | -15.8 | 1.00 | 2.00 | 1.00 | 2.00 | 0.03 | 0.64 | 1 | 0.60 | 0.34 | 0.02 |
| aime/math_l12/s0 | 0.0 | -10.0 | 0.31 | 3.33 | 1.00 | 2.00 | 0.03 | 0.83 | 1 | 0.78 | 0.47 | 0.68 |
| aime/math_l5/s0 | 0.0 | 5.0 | 0.68 | 5.00 | 2.33 | 0.67 | 0.00 | 0.85 | 1 | 0.91 | 0.54 | 0.30 |
| aime/math_l5/s1 | 5.8 | 5.8 | 0.76 | 4.33 | 2.00 | 1.00 | 0.00 | 0.85 | 1 | 0.91 | 0.53 | 0.22 |
| aime/math_l5/s2 | 5.0 | 5.0 | 0.76 | 5.00 | 1.67 | 1.33 | 0.07 | 0.86 | 1 | 0.92 | 0.53 | 0.22 |
| aime/olympiad/s0 | 0.8 | 0.8 | 0.75 | 4.33 | 2.00 | 1.00 | 0.03 | 0.81 | 1 | 0.85 | 0.50 | 0.24 |
| aime/olympiad/s1 | 7.5 | 7.5 | 0.71 | 4.33 | 2.00 | 1.00 | 0.27 | 0.82 | 1 | 0.84 | 0.49 | 0.28 |
| aime/olympiad/s2 | 0.0 | 7.5 | 0.82 | 4.33 | 2.33 | 0.67 | 0.10 | 0.81 | 1 | 0.83 | 0.50 | 0.16 |
| aime/original_banks/s0 | 0.0 | 3.3 | 0.59 | 3.00 | 1.33 | 1.67 | 0.23 | 0.84 | 2 | 0.84 | 0.49 | 0.40 |
| drop/drop_train/s0 | 3.1 | 4.9 | 0.35 | 4.67 | 2.67 | 0.33 | 0.10 | 0.79 | 1 | 0.83 | 0.67 | 0.01 |
| drop/squad/s0 | 0.2 | 0.2 | 0.31 | 2.00 | 1.00 | 2.00 | 0.07 | 0.96 | 1 | 0.42 | 0.36 | 0.02 |
| drop/squad_hard/s0 | -7.3 | -7.3 | 1.00 | 2.00 | 1.00 | 2.00 | 0.10 | 0.96 | 1 | 0.38 | 0.38 | 0.66 |
| drop/squad_sciq/s0 | 1.3 | 1.3 | 0.35 | 2.00 | 1.00 | 2.00 | 0.03 | 0.96 | 2 | 0.22 | 0.37 | 0.02 |
| squad/all10/s0 | 2.8 | 2.8 | 0.46 | 5.00 | 3.00 | 0.00 | 0.13 | 0.97 | 10 | 0.47 | 0.33 | 0.21 |
| squad/all10/s1 | 5.6 | 5.6 | 0.38 | 5.00 | 3.00 | 0.00 | 0.00 | 0.97 | 10 | 0.47 | 0.34 | 0.14 |
| squad/all10/s2 | 8.0 | 8.0 | 0.44 | 5.00 | 3.00 | 0.00 | 0.10 | 0.97 | 10 | 0.43 | 0.33 | 0.19 |
| squad/pair_DROP+RelationExtraction/s0 | 7.5 | 7.5 | 0.41 | 5.00 | 3.00 | 0.00 | 0.03 | 0.92 | 2 | 0.66 | 0.34 | 0.17 |
| squad/pair_DROP+TextbookQA/s0 | 5.6 | 5.5 | 0.43 | 5.00 | 3.00 | 0.00 | 0.03 | 0.91 | 2 | 0.44 | 0.33 | 0.18 |
| squad/pair_HotpotQA+NaturalQuestionsShort/s0 | 3.5 | 3.5 | 0.41 | 5.00 | 3.00 | 0.00 | 0.07 | 0.97 | 2 | 0.47 | 0.33 | 0.16 |
| squad/pair_NaturalQuestionsShort+SearchQA/s0 | 3.4 | 5.6 | 0.44 | 5.00 | 3.00 | 0.00 | 0.10 | 0.98 | 2 | 0.34 | 0.33 | 0.19 |
| squad/pair_NewsQA+TriviaQA-web/s0 | 5.1 | 5.1 | 0.47 | 5.00 | 3.00 | 0.00 | 0.27 | 0.95 | 2 | 0.27 | 0.32 | 0.22 |
| squad/single_BioASQ/s0 | 5.2 | 5.2 | 0.41 | 5.00 | 3.33 | 0.33 | 0.03 | 0.84 | 1 | 0.09 | 0.18 | 0.16 |
| squad/single_DROP/s0 | 0.0 | 3.6 | 0.41 | 5.00 | 3.00 | 0.00 | 0.00 | 0.81 | 1 | 0.41 | 0.30 | 0.17 |
| squad/single_DuoRC.ParaphraseRC/s0 | 3.4 | 4.7 | 0.57 | 5.00 | 3.00 | 0.00 | 0.17 | 0.73 | 1 | 0.17 | 0.21 | 0.32 |
| squad/single_HotpotQA/s0 | 0.8 | 0.8 | 0.34 | 5.00 | 3.00 | 0.00 | 0.07 | 0.96 | 1 | 0.32 | 0.30 | 0.09 |
| squad/single_NaturalQuestionsShort/s0 | 2.9 | 2.9 | 0.43 | 5.00 | 3.00 | 0.00 | 0.07 | 0.97 | 1 | 0.51 | 0.33 | 0.19 |
| squad/single_NewsQA/s0 | 4.4 | 4.4 | 0.63 | 5.00 | 3.00 | 0.00 | 0.00 | 0.89 | 1 | 0.18 | 0.27 | 0.38 |
| squad/single_RelationExtraction/s0 | 8.6 | 8.8 | 0.33 | 5.00 | 2.33 | 0.67 | 0.07 | 0.89 | 1 | 0.53 | 0.30 | 0.09 |
| squad/single_SearchQA/s0 | 8.5 | 8.5 | 0.53 | 5.00 | 3.00 | 0.00 | 0.03 | 0.93 | 1 | 0.04 | 0.29 | 0.29 |
| squad/single_TextbookQA/s0 | 5.8 | 5.8 | 0.49 | 5.00 | 3.00 | 0.00 | 0.00 | 0.86 | 1 | 0.19 | 0.24 | 0.25 |
| squad/single_TriviaQA-web/s0 | 5.5 | 5.5 | 0.27 | 5.00 | 3.00 | 0.00 | 0.20 | 0.97 | 1 | 0.33 | 0.31 | 0.03 |

Spearman rank correlation with test gain of the last accepted checkpoint (rho, n). Within-target groups.

| Metric | aime | drop | squad |
|---|---|---|---|
| headroom | +0.20 (n=12) | -0.40 (n=4) | -0.01 (n=18) |
| llm_relevance | +0.44 (n=12) | +0.77 (n=4) | — |
| llm_difficulty | +0.63 (n=12) | +0.77 (n=4) | -0.29 (n=18) |
| llm_difficulty_misalign | -0.63 (n=12) | -0.77 (n=4) | +0.29 (n=18) |
| label_incorrect_rate | +0.14 (n=12) | -0.11 (n=4) | -0.15 (n=18) |
| emb_diversity | +0.26 (n=12) | -0.80 (n=4) | -0.08 (n=18) |
| n_sources | -0.09 (n=12) | +0.26 (n=4) | +0.10 (n=18) |
| emb_centroid_cos_oracle | +0.43 (n=12) | +0.40 (n=4) | +0.03 (n=18) |
| emb_target_coverage_oracle | +0.44 (n=12) | +0.40 (n=4) | -0.02 (n=18) |
| difficulty_gap_oracle | -0.20 (n=12) | -1.00 (n=4) | -0.01 (n=18) |
