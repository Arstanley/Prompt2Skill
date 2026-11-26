# SkillOpt with matched solver-evaluation budget

Qwen3-8B, GPT-5.5 editor, one run per task. All methods have a maximum 7,400 adaptation solver evaluations per task; editor tokens and dollars are reported separately. Test inference is outside the adaptation allowance for every method.

Official SkillOpt v0.2.0 is pinned to e4ea6a6771e797ef820cdd8bfea64c57e0481065. It uses the same normalized initial skill and the same 1,600 proxy items, split into 850 train and 750 native validation items. Its native trainer exports best_skill.md, with no additional selector. The known one-shot seed-format weakness remains shared with the existing pilot.

| Method | SearchQA EM (%) | SQuAD EM (%) | SQuAD F1 (%) |
|---|---:|---:|---:|
| P2S/proxy, original pilot | 48.71 | 81.00 | 90.23 |
| P2S/proxy, standalone tie order | 48.71 | 82.50 | 91.11 |
| Native GEPA/proxy | 49.21 | 83.20 | 91.25 |
| Native SkillOpt/proxy | 45.79 | 81.30 | 90.50 |

| SkillOpt task | Adaptation solver evaluations | Editor input tokens | Editor output tokens | Reported editor cost ($) |
|---|---:|---:|---:|---:|
| searchqa | 7070 | 323879 | 125886 | 5.0446 |
| squad | 7070 | 242110 | 44890 | 2.4109 |

Equal maximum allocation does not imply equal actual use. The guard reserves a complete training batch and validation call before starting a step. Native cache hits and unchanged edits can reduce validation usage. Native epoch-level slow/meta features remain enabled, but may not be reached before the budget ends. Cost is taken from the proxy's response-cost header when available; missing headers are not replaced by invented prices.
