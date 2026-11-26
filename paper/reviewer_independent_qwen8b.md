# Independent Qwen3-8B optimization replications

Three independent optimization seeds per task, not repeated tests of one selected skill. All SkillOpt runs use the official v0.2.0 trainer, GPT-5.5 editor, paired retained P2S pools and initial skill, and a solver-call cap equal to the paired P2S archive. Held-out evaluators are unchanged; incomplete cells are not presented as three-run estimates.

| Task | P2S test score (%) | SkillOpt test score (%) |
|---|---:|---:|
| aime | 17.50 +/- 0.00 (n=3 optimizations) | 16.67 +/- 0.84 (n=3 optimizations) |
| sb | 6.69 +/- 0.41 (n=3 optimizations) | 5.38 (n=2; incomplete) |
| squad | 76.80 +/- 9.70 (n=3 optimizations) | 80.93 +/- 1.07 (n=3 optimizations) |
| searchqa | 63.95 +/- 1.93 (n=3 optimizations) | 48.93 +/- 1.26 (n=3 optimizations) |

SpreadsheetBench uses three fresh target-model P2S optimizations. 
Repeated archived evaluations are not additional optimization seeds. Proxy pool sizes and caps differ between paired source runs and are recorded per run. Every SB score uses exactly the same 279 scorable task IDs, excluding known unscorable task 130-9; raw test artifacts, including the one 280-item raw denominator, are preserved.

## SkillOpt Accounting

| Run | Solver evaluations/cap | Stop reason | Editor input tokens | Editor output tokens | Reported editor cost ($) |
|---|---:|---|---:|---:|---:|
| aime-r1 | 5070/5230 | solver_budget | 2131683 | 354358 | 19.8146 |
| aime-r2 | 5260/5380 | solver_budget | 2383066 | 389646 | 21.8283 |
| aime-r3 | 5260/5380 | solver_budget | 2237767 | 380317 | 20.7217 |
| sb-r2 | 242/252 | solver_budget | 856508 | 58003 | 6.0226 |
| sb-r3 | 212/220 | solver_budget | 730487 | 53698 | 5.2634 |
| squad-r1 | 4120/4150 | solver_budget | 939951 | 219004 | 10.0315 |
| squad-r2 | 6770/6950 | solver_budget | 1875279 | 377222 | 17.7693 |
| squad-r3 | 6770/6950 | solver_budget | 2047236 | 383804 | 18.2540 |
| searchqa-r1 | 5070/5230 | solver_budget | 1274754 | 350771 | 14.7599 |
| searchqa-r2 | 5070/5230 | solver_budget | 889999 | 195393 | 8.4029 |
| searchqa-r3 | 5070/5230 | solver_budget | 1390261 | 331630 | 14.1181 |

Text evaluation counts correspond to solver requests; SpreadsheetBench counts complete agent rollouts, with multi-turn token usage logged separately. Each cap is paired within the same task and source run. Equal maximum allocation need not imply equal actual use. Editor cost is the reported response-header cost; missing prices are not inferred.

## Interpretation and Recovery

Results are not assumed to favor either optimizer uniformly; inspect each completed task rather than claiming universal superiority. Means and sample standard deviations describe three optimization seeds, not a significance test.

Early QA/SB wrapper imports collided with an installed scripts package and were repaired in the new wrapper/snapshot before successful runs. A missing copied SB test split was later restored from the exact archived split. Completed SB optimization receipts and skills were reused for test-only recovery; retries are not additional independent seeds. The r3 source had genuine all-zero proxy outcomes and selected its seed; those outcomes were retained rather than rerunning optimization to obtain better results. Completion cleanup and the explicitly requested post-run GPU keep-alive are nonexperimental operations, isolated from the scientific artifacts.
