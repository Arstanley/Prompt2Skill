# Independent Qwen3-32B optimization replications

Three independent optimization seeds per task, not repeated tests of one selected skill. All SkillOpt runs use the official v0.2.0 trainer, GPT-5.5 editor, paired retained P2S pools and initial skill, and a solver-call cap equal to the paired P2S archive. Held-out evaluators are unchanged; incomplete cells are not presented as three-run estimates.

| Task | P2S test score (%) | SkillOpt test score (%) |
|---|---:|---:|
| aime | 22.22 +/- 1.74 (n=3 optimizations) | 20.56 +/- 4.19 (n=3 optimizations) |
| sb | 20.91 +/- 4.48 (n=3 optimizations) | 22.94 +/- 1.43 (n=3 optimizations) |
| squad | 82.47 +/- 0.90 (n=3 optimizations) | 84.87 +/- 0.67 (n=3 optimizations) |
| searchqa | 77.76 +/- 1.88 (n=3 optimizations) | 66.71 +/- 3.08 (n=3 optimizations) |

SpreadsheetBench includes the original optimization and two fresh P2S optimizations. Repeated archived evaluations are not additional optimization seeds. Proxy pool sizes and caps differ between paired source runs and are recorded per run. Every SB score uses exactly the same 279 scorable task IDs, excluding known unscorable task 130-9; raw test artifacts, including the one 280-item raw denominator, are preserved.

## SkillOpt Accounting

| Run | Solver evaluations/cap | Stop reason | Editor input tokens | Editor output tokens | Reported editor cost ($) |
|---|---:|---|---:|---:|---:|
| aime-r1 | 4300/4368 | solver_budget | 1992762 | 281001 | 16.4274 |
| aime-r2 | 5070/5230 | solver_budget | 2353036 | 364207 | 20.5233 |
| aime-r3 | 5070/5230 | solver_budget | 2603546 | 410331 | 22.8151 |
| sb-r1 | 338/339 | solver_budget | 743151 | 128179 | 7.5611 |
| sb-r2 | 252/252 | solver_budget | 696773 | 103133 | 6.5087 |
| sb-r3 | 163/208 | solver_budget | 659283 | 50822 | 4.8211 |
| squad-r1 | 4500/4510 | solver_budget | 1151962 | 280908 | 12.5247 |
| squad-r2 | 6960/7100 | solver_budget | 2035391 | 359892 | 16.9567 |
| squad-r3 | 6960/7100 | solver_budget | 2314905 | 419518 | 19.5279 |
| searchqa-r1 | 8700/8820 | solver_budget | 3556649 | 715381 | 30.6980 |
| searchqa-r2 | 6770/6950 | solver_budget | 1838758 | 437568 | 18.4824 |
| searchqa-r3 | 8700/8820 | solver_budget | 3043171 | 578227 | 24.4537 |

Text evaluation counts correspond to solver requests; SpreadsheetBench counts complete agent rollouts, with multi-turn token usage logged separately. Each cap is paired within the same task and source run. Equal maximum allocation need not imply equal actual use. Editor cost is the reported response-header cost; missing prices are not inferred.

## Interpretation and Recovery

These results are mixed: SkillOpt can outperform P2S on SQuAD; the results do not justify a universal P2S-superiority claim. Means and sample standard deviations describe three optimization seeds, not a significance test.

Early QA/SB wrapper imports collided with an installed scripts package and were repaired in the new wrapper/snapshot before successful runs. A missing copied SB test split was later restored from the exact archived split. Completed SB optimization receipts and skills were reused for test-only recovery; retries are not additional independent seeds. The r3 source had genuine all-zero proxy outcomes and selected its seed; those outcomes were retained rather than rerunning optimization to obtain better results. Completion cleanup and the explicitly requested post-run GPU keep-alive are nonexperimental operations, isolated from the scientific artifacts.
