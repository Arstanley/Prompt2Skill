# SQuAD EM and token F1 from saved main-table evaluations

Scores are percentages on the same 1,000 target examples. ± is sample standard deviation across runs, not a confidence interval.

| Solver | Method | Runs | EM (%) | Token F1 (%) |
|---|---|---:|---:|---:|
| Qwen3-8B | Direct | 3 | 73.77 ± 0.12 | 86.54 ± 0.04 |
| Qwen3-8B | Off-the-shelf | 3 | 65.73 ± 0.42 | 78.97 ± 0.23 |
| Qwen3-8B | LLM-generated | 3 | 61.13 ± 0.12 | 77.78 ± 0.20 |
| Qwen3-8B | P2S | 3 | 76.80 ± 9.70 | 87.92 ± 5.90 |
| Qwen3-32B | Direct | 3 | 69.37 ± 0.23 | 83.80 ± 0.11 |
| Qwen3-32B | Off-the-shelf | 3 | 62.97 ± 0.25 | 78.12 ± 0.25 |
| Qwen3-32B | LLM-generated | 3 | 63.17 ± 0.21 | 79.84 ± 0.09 |
| Qwen3-32B | P2S | 3 | 82.47 ± 0.90 | 92.70 ± 0.49 |
| Claude Haiku 4.5 | Direct | 3 | 41.60 ± 0.00 | 63.62 ± 0.00 |
| Claude Haiku 4.5 | Off-the-shelf | 3 | 29.37 ± 0.12 | 49.60 ± 0.08 |
| Claude Haiku 4.5 | LLM-generated | 3 | 49.90 ± 0.00 | 69.96 ± 0.01 |
| Claude Haiku 4.5 | P2S | 3 | 79.30 ± 0.36 | 90.72 ± 0.17 |
| GPT-5.5 | Direct | 3 | 65.07 ± 0.15 | 84.60 ± 0.27 |
| GPT-5.5 | Off-the-shelf | 3 | 51.20 ± 0.44 | 75.78 ± 0.44 |
| GPT-5.5 | LLM-generated | 3 | 42.50 ± 1.55 | 70.11 ± 0.71 |
| GPT-5.5 | P2S | 3 | 85.20 ± 1.97 | 94.60 ± 0.67 |
| Llama-3.2-1B-Instruct | Direct | 3 | 20.67 ± 0.15 | 46.56 ± 0.10 |
| Llama-3.2-1B-Instruct | Off-the-shelf | 3 | 4.83 ± 0.06 | 29.00 ± 0.22 |
| Llama-3.2-1B-Instruct | LLM-generated | 3 | 9.03 ± 0.06 | 30.27 ± 0.17 |
| Llama-3.2-1B-Instruct | P2S | 3 | 49.20 ± 4.78 | 63.56 ± 2.51 |
| Llama-3.2-3B-Instruct | Direct | 3 | 37.83 ± 0.67 | 71.51 ± 0.24 |
| Llama-3.2-3B-Instruct | Off-the-shelf | 1 | 60.30 | 76.19 |
| Gemma-4-E4B-it | Direct | 1 | 72.20 | 86.49 |
| Gemma-4-E4B-it | Off-the-shelf | 1 | 64.40 | 77.17 |
| Gemma-4-E4B-it | LLM-generated | 1 | 56.10 | 76.63 |
| Gemma-4-E4B-it | P2S | 1 | 83.10 | 92.93 |
| Gemma-4-12B-it | Direct | 1 | 80.20 | 91.13 |
| Gemma-4-12B-it | Off-the-shelf | 1 | 73.70 | 85.83 |
| Gemma-4-12B-it | LLM-generated | 1 | 75.10 | 88.17 |
| Gemma-4-12B-it | P2S | 1 | 86.20 | 94.46 |
| Gemma-4-31B-it | Direct | 2 | 80.20 ± 0.14 | 91.50 ± 0.09 |
| Gemma-4-31B-it | Off-the-shelf | 1 | 74.30 | 87.03 |
| Gemma-4-31B-it | LLM-generated | 1 | 76.70 | 89.31 |
| Gemma-4-31B-it | P2S | 1 | 77.90 | 89.77 |

F1 is computed before prediction text is truncated in the saved per-item records. We use the stored F1, never recompute it from truncated strings. Normalization is the repository's documented SQuAD scorer; F1 remains sensitive to answer verbosity and does not isolate reasoning from format compliance.
