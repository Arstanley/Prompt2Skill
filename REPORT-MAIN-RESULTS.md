# Prompt2Skill — Main Results (final organization, 2026-08-11)

System: one NL prompt in → task spec, seed skill, data discovery (gated),
closed-loop refinement (frozen val used once; fresh-batch paired
acceptance; process-only reflection) → deployable skill. Main table uses a
UNIFORM GPT-5.5 reflector (reflector = hyperparameter, SkillOpt-style);
rollouts + all acceptance statistics on the target solver.

## Main table: 3 datasets × 4 solvers (direct / seed / **system**)

Seeds are prompt-only (data-blind); benchmark-specific code exists only in
eval adapters; leakage guards exclude eval datasets + test questions.

**SearchQA question-only, containment EM (n=1400):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.433 | 0.499 | 0.486 |
| Qwen3-32B | 0.613 | 0.664 | 0.663 |
| Claude Haiku 4.5 | 0.857 | 0.838 | 0.839 |
| GPT-5.5 | 0.843 | 0.869 | **0.874** |

**SQuAD v1.1 EM (n=1000):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.737 | 0.693 | **0.825** (z=7.5 vs direct) |
| Qwen3-32B | 0.695 | 0.678 | **0.820** (z≈7) |
| Claude Haiku 4.5 | 0.416 | 0.720 | **0.794** |
| GPT-5.5 | 0.649 | 0.756 | **0.846** |

**AIME, integer EM (n=120):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.200 | 0.167 | 0.175 |
| Qwen3-32B | 0.217 | 0.225 | 0.242 (n.s.) |
| Claude Haiku 4.5 | 0.458 | 0.492 | 0.517 (n.s.) |
| GPT-5.5 | 0.525 | 0.892 | 0.867 (ships ≈seed — honest) |

**SpreadsheetBench (n≈280; specialized agentic harness; system = data-informed
draft, loop candidates all honestly rejected at 32B):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.043 | 0.061 | **0.090** |
| Qwen3-32B | 0.125 | 0.233 | **0.255** (z=4.4 vs direct) |
| Claude Haiku 4.5 / GPT-5.5 | — | — | pending (cost gate: each proxy
loop ≈ SkillOpt's entire SB training budget) |

Column readings: SQuAD = loop wins at EVERY scale (benchmark-specific
conventions, learnable, nobody has them natively — even GPT-5.5 gains
+9pp). AIME = solver capability dominates; loops add n.s. amounts or ship
seed. SearchQA = flat under the uniform foreign reflector — see Ablation A.
SB = draft-dominated; convention scaffolding scales with capability.

## Ablation A — reflector choice (the dialect effect; REPLICATED)

SearchQA-8B, matched budgets, all arms identical except reflection:
| arm | test |
|---|---|
| seed | 0.499 |
| self-reflection, run 1 | **0.605** |
| self-reflection, run 2 (independent replication) | **0.582** |
| GPT-5.5 reflector, blind rewrites | 0.486 |
| GPT-5.5 reflector, patch-mode + rejected-edit feedback | 0.482 |

Head-to-head on 150 identical fresh items (8B solver): self-written skill
0.320 vs GPT-5.5-written 0.220 vs seed 0.207 (self vs gpt +20/−5, z=2.80)
— near-identical CONTENT, wildly different effect. A skill is a control
signal; effectiveness depends on phrasing match with the target's own
distribution. 32B corroboration: self-reflection SQuAD 0.852 > GPT-refl
0.820 (z=3.47); self SearchQA 0.701 > GPT-refl 0.663.

But the direction FLIPS when the failure pattern is beyond self-diagnosis
(Ablation B). Reflector value = diagnosis ability × phrasing match.
Recommended default: MIXED AUTHORSHIP (pool self + strong candidates; the
fresh-batch gate already knows how to choose).

## Ablation B — the reflector ladder (SQuAD-8B: diagnosis-hard regime)
| reflector for 8B solver | EM |
|---|---|
| self (8B) | ships seed (~0.68) — cannot diagnose span-boundary pattern |
| borrowed 32B-evolved skill | 0.781 |
| Qwen3-32B reflector | 0.818 |
| GPT-5.5 reflector | 0.825 (ties 32B, z=0.79 — saturation past the bar) |
| (32B solver + self, reference) | 0.852 |

## Ablation C — prompt-only frontier drafts (data-blind, gpt-5.5-written)
SearchQA 0.705 (ties loop — Jeopardy conventions are world knowledge);
SB 0.194; AIME 0.208; SQuAD 0.514 and NQ-open 0.015 — both BELOW no-skill.
Bimodal: catastrophic wherever conventions are benchmark-specific. The
system's claim is robustness via data contact.

## Ablation D — transfer law (channel match)
Same recipe, same day: SQuAD +15.7pp (pool = RC banks, channel-matched) vs
NQ-open 0.0 (pool = quiz questions vs Google queries). Loop gains are real
on-pool in both (frozen +12.0 / +9.3) — transfer is decided entirely by
pool↔benchmark channel match. (AIME & DocVQA are the capability/channel
null corners; AIME wall survives 16k-token budgets, frontier reflectors,
and frontier-vetted banks.)

## Cost (vs SkillOpt Table 6)
SkillOpt (GPT-5.5 student/teacher) trains on 213.8M tokens for SearchQA
(37.9M/point), 188.2M DocVQA, 21.4M SB — ~527M tokens for one model row.
Our loops: ~1–3M tokens each (local solvers ≈ zero API cost); SQuAD-32B
+15.7pp cost ≈ 0.13M tokens/point — two orders of magnitude cheaper per
point. Their foreign-teacher SearchQA gains vs our null = budget story:
at 100× tokens, brute-force teacher search closes the dialect gap; at our
budgets, self-reflection is the efficient frontier on convention-easy
tasks.

## Superseded/legacy rows (appendix)
Sonnet SearchQA (self-reflection era): direct 0.894 / seed 0.905 / loop
0.905. NQ-open row (32B): 0.167/0.170/0.169. DocVQA-2026: VL-32B 0.130,
VL-7B 0.133 (seed=loop both scales). All AIME noise-floor work (±5 flips
on n=120 below temp-0 serving reproducibility; 8/18 reruns flip).
