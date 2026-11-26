# AutoML appendix: archived pilot audit

No new Qwen3-8B or LoRA runs have been launched. This audit rescored existing Qwen3-32B and modified Prompt2Model predictions; it did not perform inference.

MCoNaLa excludes the three demonstration IDs from all conditions (n=207). Temporal retains its cached 400-item subset. All archived full-set ChrF++ scores reproduced to their saved rounding.

| Task | Archived condition | n | ChrF++ | Outputs at legacy character cap |
|---|---|---:|---:|---:|
| mconala | mconala-direct-32b | 207 | 33.39 | 1 |
| mconala | mconala-loop-32b | 207 | 30.77 | 3 |
| mconala | mconala-pe-32b | 207 | 38.78 | 0 |
| mconala | mconala-pe-loop-32b-rep2 | 207 | 33.31 | 0 |
| mconala | mconala-pe-loop-32b-rep3 | 207 | 38.93 | 0 |
| mconala | mconala-seed-32b | 207 | 25.58 | 2 |
| mconala | p2m-mconala | 207 | 11.39 | n/a |
| temporal | temporal-direct-32b | 400 | 69.84 | 0 |
| temporal | temporal-loop-32b | 400 | 25.65 | 1 |
| temporal | temporal-pe-32b | 400 | 68.75 | 0 |
| temporal | temporal-pe-loop-32b-rep2 | 400 | 25.42 | 0 |
| temporal | temporal-pe-loop-32b-rep3 | 400 | 68.93 | 0 |
| temporal | temporal-seed-32b | 400 | 24.67 | 0 |
| temporal | p2m-temporal | 400 | 15.06 | n/a |

## Interpretation

These are exploratory historical measurements, not the controlled skill-versus-fine-tuning experiment. The direct and skill conditions use different instructions, and the modified Prompt2Model baseline uses a different backbone. Existing Temporal notes attribute the high example-conditioned result to selecting the original prompt with examples; it does not establish an optimization gain.

## Limitations

- Historical conditions differ in instructions, demonstration access, construction settings, and model size.
- MCoNaLa scores exclude the three demonstration IDs across every listed condition; this is not a full contamination audit.
- Some legacy predictions were truncated at 500 characters for MCoNaLa or 400 for Temporal; complete outputs were not recovered.
- Prompt2Model baseline is generation-only, capped at 1000 generated examples, with fixed Flan-T5-base; it is not the proposed same-backbone LoRA baseline.
- Legacy exact match lowercases and collapses whitespace; for Python this is not a correctness metric.
- Example-conditioned run configurations differ; do not pool as matched-seed repetitions or select only the best.

Machine-readable scores, source hashes, timestamps, and metric signatures are in `../runs/automl-appendix-audit-20260923/results.json`.
