| Benchmark | Examples | Direct | P2S |
|---|---:|---:|---:|
| searchqa | 0 | 60.9% | — |
| searchqa | 1 | 50.6% | 61.1% |
| searchqa | 4 | 52.1% | 60.9% |
| squad | 0 | 70.5% | — |
| squad | 1 | 74.6% | 80.0% |
| squad | 4 | 79.0% | 70.3% |

Qwen3-8B; one run per condition. No across-run standard deviation.
P2S receives examples during specification and skill construction; its target evaluation adds no demonstration block.
Direct prompting receives the same nested training examples at inference. Missing cells are pending or failed; see run status.

| Benchmark | Examples | Method | Input tokens¹ | Output tokens¹ |
|---|---:|---|---:|---:|
| searchqa | 0 | P2S | 0 | 0 |
| searchqa | 0 | Direct | 87,014 | 95,744 |
| searchqa | 1 | P2S | 856,279 | 350,871 |
| searchqa | 1 | Direct | 130,414 | 13,956 |
| searchqa | 4 | P2S | 1,076,429 | 775,930 |
| searchqa | 4 | Direct | 252,214 | 13,466 |
| squad | 0 | P2S | 0 | 0 |
| squad | 0 | Direct | 228,456 | 29,365 |
| squad | 1 | P2S | 9,695,833 | 198,286 |
| squad | 1 | Direct | 498,456 | 12,899 |
| squad | 4 | P2S | 12,590,142 | 173,581 |
| squad | 4 | Direct | 1,123,456 | 12,344 |

¹ Completed stages only. P2S totals include acquisition, optimization, and inference; direct totals are inference only.
Stage-specific costs and raw model calls are archived under runs/optional-examples/.
