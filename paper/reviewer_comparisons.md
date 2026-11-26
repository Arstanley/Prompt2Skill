# Reviewer comparison pilot

**Provisional initial pilot:** the shared generated seed included an outer author-response answer-tag wrapper. These measured scores are preserved, but the one-shot baseline and optimizer initialization require a documented correction. The corrected comparison is tracked separately in `paper/reviewer_seed_envelope_repair.md`.

Qwen3-8B, one seed, frozen BF16 backbone, thinking disabled. Percentages; no standard deviation is inferred.

| Condition | SearchQA EM | SQuAD EM | SQuAD token F1 |
|---|---:|---:|---:|
| Format-only Direct | 48.71 | 80.90 | 90.54 |
| GPT-5.5 one-shot skill | 44.71 | 3.90 | 44.58 |
| Four retrieved examples | 50.50 | 82.80 | 92.35 |
| P2S / proxy data | 48.71 | 82.10 | 91.58 |
| GEPA + terminal selection / proxy data | 48.07 | 83.40 | 91.86 |
| P2S / benchmark training data | 47.43 | 79.10 | 89.99 |

Both optimizers use the same 850 reflection, 600 acceptance/development, and 150 terminal-selection proxy items. GEPA reuses its development set; P2S uses five fresh acceptance batches. Both start from the same GPT-5.5 one-shot skill. The oracle arm changes only the source to benchmark training data.

Each P2S arm uses 6,350 optimization rollouts and at most 1,050 final-selection rollouts; GEPA is capped at the same allocation and at 25 iterations. Actual counts may be lower and are archived. GEPA is the pinned official full optimizer (Pareto selection, reflection, default merge disabled), with shared external terminal selection.

The proxy sources were identified in prior automatic retrieval runs and are reused for this controlled comparison. This is conditional on those sources, not a fresh end-to-end retrieval replicate. SearchQA proxy and target share the Jeopardy source family. Lexical exclusion does not establish universal semantic independence. The benchmark-training arm is a reference, not a guaranteed upper bound.

All variants and data partitions were fixed before these test results. Historical results informed the choice of this follow-up. The format-only and one-shot baselines receive the same explicit answer contract as the optimizers. All full predictions and requests are retained.
