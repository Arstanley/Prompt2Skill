# AutoML training-data-budget sweep

Completed evaluations: 16/16.

One seed per point. Shared synthetic data and demonstrations; Qwen3-8B skills versus modified Flan-T5-base fine-tuning.

| Task | Labeled examples | P2S ChrF++ | Modified Prompt2Model ChrF++ |
|---|---:|---:|---:|
| MCoNaLa-ja | 100 | 36.23 | 9.33 |
| MCoNaLa-ja | 250 | 36.17 | 8.61 |
| MCoNaLa-ja | 500 | 36.09 | 8.75 |
| MCoNaLa-ja | 1000 | 35.12 | 9.81 |
| Temporal | 100 | 61.20 | 49.70 |
| Temporal | 250 | 61.12 | 54.69 |
| Temporal | 500 | 60.70 | 52.71 |
| Temporal | 1000 | 58.40 | 56.16 |
