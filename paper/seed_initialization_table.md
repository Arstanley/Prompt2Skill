| Solver | Initialization | SearchQA | SQuAD | AIME | Spreadsheet |
|---|---|---:|---:|---:|---:|
| Qwen3-32B | usual-seed | 0.746 (r=1) | 0.836 (r=1) | 0.225 (r=1) | 0.219 (r=1) |
| Qwen3-32B | off-the-shelf-seed | 0.782 (r=1) | 0.815 (r=1) | 0.200 (r=1) | 0.183 (r=1) |
| Qwen3-8B | usual-seed | 0.664 (r=1) | 0.779 (r=1) | 0.225 (r=1) | Not scheduled |
| Qwen3-8B | off-the-shelf-seed | 0.651 (r=1) | 0.821 (r=1) | 0.192 (r=1) | Not scheduled |
| GPT-5.5 | usual-seed | 0.849 (r=1) | 0.853 (r=1) | — | Not scheduled |
| GPT-5.5 | off-the-shelf-seed | 0.847 (r=1) | 0.802 (r=1) | — | Not scheduled |

Single optimization-and-test runs (r=1); no across-run standard deviation is estimated.
Missing cells were stopped at the user's request; Qwen3-8B and GPT-5.5 omit SpreadsheetBench to save cost.
Both Qwen3-32B spreadsheet arms run the optimization loop; compare their frozen-skill baseline separately.
