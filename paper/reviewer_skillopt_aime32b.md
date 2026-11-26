# SkillOpt AIME: Qwen3-32B

One official SkillOpt v0.2.0 optimization run, GPT-5.5 editor, paired with the archived Qwen3-32B P2S run. The reflection/validation pools, initial skill, and solver-call cap come from that paired run. Completed Qwen3-8B and SpreadsheetBench artifacts were not modified.

| Method | AIME test pass rate | Optimization runs |
|---|---:|---:|
| P2S (paired archived run) | 24.17% | 1 |
| SkillOpt | 20.00% | 1 |

- Solver evaluations: 4300/4368; stop reason: `solver_budget`.
- `unchanged_from_initial`: `false`.
- Editor tokens: 1,992,762 input; 281,001 output.
- Reported editor cost: $16.427376.
- Test items: 120. No optimization-run sample standard deviation is available.
- Model revision: `9216db5781bf21249d130ec9da846c4624c16137`; BF16, temperature 0, solver seed 0, 7,000-token cap, thinking off.
- Serving: tensor parallelism over idle local GPUs; solver concurrency 144, test concurrency 128; native editor workers unchanged.
- The matched archive retained 850 reflection items and 150 frozen validation items. Both methods used the same initial skill; the official trainer selected the final SkillOpt skill without consulting held-out test results.
- Final held-out counts: SkillOpt 24/120, paired P2S 29/120. The observed difference is -4.17 percentage points in this single paired run; no optimization-run variance or statistical significance is claimed.
- Native proxy validation improved from 72.0% (108/150) for the initial skill to 76.67% (115/150) for the selected skill. These are selection scores, not held-out AIME test scores.

## Test Recovery

Optimization completed with 4,300 of 4,368 solver calls and did not restart. Before the first test made any inference calls, the wrapper rejected an externally changed shared driver because its hash differed from the pinned launch version. The shared driver and frozen wrapper/protocol were not modified to bypass this check.

The test was recovered by invoking the unchanged, fingerprint-verified AIME evaluator directly on the already frozen official best skill. Its original 32B model revision, temperature, seed, token limit, thinking setting, concurrency and eight-GPU serving topology were retained. No additional optimization or paid editor calls were made. The recovery checked model-server reachability and rejected infrastructure failures before accepting the result.

All 120 unique held-out item IDs, final selected-skill and input hashes, evaluator fingerprint, and independently summed editor tokens/cost were verified after completion. The generated recovery-provenance record retains the observed shared-driver drift and confirms that the updated shared driver was not loaded. All owned compute processes were shut down after the successful test and report.
