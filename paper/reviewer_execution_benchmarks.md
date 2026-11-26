# Executed SQL and CSV reviewer experiments

Qwen3-32B target model, GPT-5.5 P2S editor. Direct and optimized skills use the same tool-call harness and held-out items. These are database/CSV-file-disjoint development adaptation experiments, not untouched official full-development leaderboard results. Three independent P2S optimization seeds are requested per dataset; incomplete results are labeled and are not presented as a three-seed estimate.

| Dataset | Held-out items | Direct (%) | P2S (%) |
|---|---:|---:|---:|
| bird | 92 | 11.96 | 13.04 +/- 1.09 (3 optimizations) |
| dabench | 40 | 22.50 | 85.83 +/- 3.82 (3 optimizations) |

BIRD scoring uses the official execution-result set comparator and read-only SQLite. CSV analysis runs real Python under Landlock/seccomp isolation with resource limits. DABench uses its official named-answer exact/numeric comparator, all held-out questions in the denominator, and no LLM reformatter. Tool-call failures and missing answers are failures.

P2S retrieves the official public source files, uses disjoint training data for execution feedback, evaluates each edit on a fresh acceptance batch, and chooses its final skill once from retained skills using 12 frozen validation items. The paired screening threshold is the existing continuity-corrected z >= 1 heuristic, without multiple-comparison correction.

Each episode has a 4,000-model-call ceiling including its final test; requests and completed trajectories are cached. Up to 8 tool-agent steps and 2,000 output tokens per model call are allowed, equally for Direct and P2S test inference. Per-seed call/token/cost accounting and split/source fingerprints are retained in the result and manifest artifacts. Public benchmark pretraining contamination cannot be excluded.

## Inspection Of Selected Skills

Upon inspecting the improved skills and their execution traces, the P2S improvement on DABench appears to arise mainly from making computed Python results observable to the model, rather than from more sophisticated statistical methods or answer formatting alone. The Python tool executes scripts, so a bare expression does not echo its value: 26 of the 31 Direct failures ended with successful Python execution but empty stdout. All three improved skills explicitly require printing intermediate and final results and grounding the final answer in that output; each seed repaired 22-23 items from this failure group. Additional instructions improve column matching, numeric/date parsing, missing-value handling, recovery from Python errors, and exact answer-field formatting. This execution-to-answer reliability accompanies an increase from 9/40 correct answers to 33/40, 36/40, and 34/40, with 68, 57, and 58 test-time tool calls versus Direct's 69. In contrast, all three BIRD runs selected the unchanged initial skill, so its small score increase should not be attributed to learned skill refinement.

Evidence from the frozen held-out records:

| Direct failure's last Python call | Failed Direct items | Repaired by P2S r1 / r2 / r3 |
|---|---:|---:|
| Successful, but no stdout | 26 | 22 / 22 / 23 |
| Failed execution | 4 | 1 / 4 / 2 |
| Successful, with stdout | 1 | 1 / 1 / 1 |

For example, on `da-18` Direct computes an outlier-filtered mean and standard deviation but ends its script with a bare tuple, yielding no stdout and an incorrect final answer. P2S prints the computed values and returns the correct 171.44 and 188.25. On `da-34`, Direct similarly computes correlation statistics without printing them and returns variable-name placeholders; all P2S seeds return the correct numeric values. On `da-575`, column inspection resolves a Direct `KeyError` and the optimized runs complete the calculation. Removing outer quotes and whitespace from Direct answers alone repairs only one failure; this narrow diagnostic is not an exhaustive formatting ablation.

These are post-hoc observations, not a causal rule-level ablation. The official DABench comparator checks the supplied `common_answers`, which can cover only a subset of requested fields; a passing score does not certify every reported auxiliary value. For BIRD, Direct and all three exported P2S skills are byte-identical, with selection index 0 in every P2S run. Their scores (11/92 versus 13/92, 11/92, and 12/92) therefore do not demonstrate improvement from a changed selected skill.
