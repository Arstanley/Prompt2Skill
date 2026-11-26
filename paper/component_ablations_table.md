Data Agent ablation

| Condition | SQuAD (%) |
|---|---:|
| Full P2S / fresh + statistical | 71.1 (n=1) |
| Without conformance gate | 70.5 (n=1) |
| Synthesis from description | 75.7 (n=1) |

Acceptance ablation

| Condition | SQuAD (%) |
|---|---:|
| Full P2S / fresh + statistical | 71.1 (n=1) |
| Fresh + gain only | 71.1 (n=1) |
| Reused + statistical | 71.1 (n=1) |
| Reused + gain only | 71.1 (n=1) |

The reduced schedule has one optimization-and-test run per condition. No across-run standard deviation or repeatability claim is supported. The exact n is shown in every cell. Missing cells are not zero scores. Full P2S is shared between the tables.

| Task | Acceptance condition | Accepted edits | Negative measured audit gain | Selected seed / runs |
|---|---|---:|---:|---:|
| SQuAD | Full P2S / fresh + statistical | 1 | 0/1 | 1/1 |
| SQuAD | Fresh + gain only | 4 | 2/4 | 1/1 |
| SQuAD | Reused + statistical | 1 | 1/1 | 1/1 |
| SQuAD | Reused + gain only | 3 | 1/3 | 1/1 |

Audit gains use an independent 300-item proxy set consulted after optimization. Negative audit gains are noisy empirical reversals, not known false-positive rates.

SQuAD reuses its previously frozen acquisition. All six conditions share its task specification and initial skill. SearchQA is outside the reduced scope.

See component_ablations_protocol.md for acquisition repairs, frozen-run provenance, synthetic inspection exclusions, and resource accounting.

Blinded GPT-5.5 item-quality audit (not human-verified ground truth).

| Task | Data condition | Input fits / judged | Supported | Incorrect | Uncertain | Unparsed |
|---|---|---:|---:|---:|---:|---:|
| SQuAD | Full P2S / fresh + statistical | 45/45 | 34 | 7 | 4 | 5 |
| SQuAD | Without conformance gate | 46/50 | 35 | 12 | 3 | 0 |
| SQuAD | Synthesis from description | 50/50 | 50 | 0 | 0 | 0 |
