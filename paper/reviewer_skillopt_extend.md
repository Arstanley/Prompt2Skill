# SkillOpt matched-budget extension: AIME and SpreadsheetBench

Official SkillOpt v0.2.0 (pinned commit e4ea6a6) with the GPT-5.5 editor. Each SkillOpt run reuses an archived P2S run's retained proxy pools and initial skill, and is capped at the solver rollouts that P2S run recorded. Test evaluation uses the evaluators behind the main-table P2S rows. P2S numbers are the archived main-table evaluations; no P2S run was repeated.

| Method | AIME (Qwen3-8B, %) | SpreadsheetBench (Qwen3-32B, %) |
|---|---:|---:|
| P2S | 17.5 ± 0.0 (r=3) | 23.3 ± 1.9 (r=3) |
| SkillOpt | 17.5 (r=1) | 23.3 ± 0.5 (r=2) |

AIME: the archived P2S row reports mean ± sample standard deviation over three independent optimization runs. SkillOpt reports only aime-r1 (one test evaluation); the user withdrew aime-r2 and aime-r3, so no SkillOpt sample standard deviation is available. The paired P2S run also scores 17.5%. SpreadsheetBench: one optimization run per method; ± is over repeated test evaluations of the same skill (stochastic agent rollouts), not over optimization runs.

| Run | Solver | P2S solver rollouts (cap) | SkillOpt solver evaluations | Stop reason | Editor input tokens | Editor output tokens | Reported editor cost ($) |
|---|---|---:|---:|---|---:|---:|---:|
| aime-r1 | Qwen3-8B | 5230 | 5070 | solver_budget | 2131683 | 354358 | 19.81 |
| aime-r2 | Qwen3-8B | 5380 | not finalized | user_stopped | 49692 | 9848 | 0.54 |
| aime-r3 | Qwen3-8B | 5380 | not finalized | user_stopped | 45600 | 7428 | 0.45 |
| sb | Qwen3-32B | 339 | 338 | solver_budget | 743151 | 128179 | 7.56 |

Equal caps do not imply equal use: the guard reserves a full training batch plus native validation before a step. P2S counts include all solver calls recorded by its loop, including data-gating calls. AIME P2S additionally drew fresh acceptance batches from the same sources that were not archived; SkillOpt receives the retained 700 reflection and 150 frozen-validation items. SpreadsheetBench: SkillOpt starts from the draft that the P2S loop started from and shipped, with the 339 rollouts used by that loop.

## AIME Completion Notes

- aime-r1 completed on 2026-11-09: held-out test pass rate 17.5% (21/120), equal to its paired archived P2S evaluation (21/120). This is a single SkillOpt optimization run, not a three-run mean or an estimate of optimization variance.
- The official trainer's selected skill differs from the initial skill (`unchanged_from_initial=false`). It used 5,070 of 5,230 optimization solver calls and stopped with `solver_budget`; the next full 40-item training batch plus 150-item validation would exceed the remaining 160 calls. Final test evaluation is separate from this optimization cap.
- GPT-5.5 editor usage for aime-r1 was 2,131,683 input tokens and 354,358 output tokens; reported cost was $19.814595 ($19.81 rounded). The withdrawn runs' partial editor usage is retained separately in the budget table; neither has a final optimization or test result.
- At the user's request, solver concurrency increased from 48 to 144 and test concurrency from 32 to 128. After the completed step-19 validation batch, the same run resumed on a four-GPU tensor-parallel vLLM solver instead of one GPU. Checkpoints and editor caches were reused; no additional optimizer was launched.
- The exact Qwen3-8B revision, BF16 weights, solver temperature/seed/token limit, thinking setting, frozen data/configuration/initial skill, official SkillOpt trainer, and solver cap were retained. All frozen input fingerprints were verified after completion. The serving topology changed during this run and should be disclosed when interpreting reproducibility.
- A shared driver update from the other machine had removed AIME evaluator-error rejection. The user authorized a narrow repair restoring that guard while preserving SpreadsheetBench handling. Eight focused synthetic validity checks passed. The original launch fingerprint and a separate authorized-revision fingerprint record were retained.
- Two fixed-length, 256-token synthetic infrastructure probes compared one-GPU and four-GPU decoding before migration. They used no training or test items and were excluded from optimization evaluation counts. They measured 12.99 seconds versus 1.29 seconds, respectively; this probe result is not an end-to-end optimization speedup estimate.
