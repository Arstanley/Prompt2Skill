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
| Qwen3-8B | 0.433 | 0.499 | **0.640 ± 0.020** (diagnose-mode, 3 seeds: 0.659/0.620/0.640) |
| Qwen3-32B | 0.613 | 0.664 | **0.777 ± 0.019** (diagnose-mode, 3 seeds: 0.792/0.756/0.784) |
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

**DROP EM (n=1000; added 08-13 — new benchmark, diagnose-mode loops):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.538 | 0.616 | **0.693** (spec-derived seed wins; loop adds 0 — honest) |
| Qwen3-32B | 0.600 | 0.610 | 0.585 (evolved skill; pool-channel gap) |

DROP notes: the mixed span+number task initially mis-derived as pure-math
(numeric mode) — spec guidance fixed generically (numeric = only-ever-
numbers). Discovery surfaced RC banks (SQuAD legitimately admitted as a
training bank — it is not the eval here — plus sciq); no numeric-RC bank
(TAT-QA class) surfaced, so the pool lacked DROP's arithmetic question
channel: the 32B's on-pool win (+4.7 frozen) transferred negatively, while
the 8B's value came entirely from stage-0 seed derivation (+7.7pp over the
prompt-only baseline). Discovery-recall for niche channels is the open
framework TODO; also observed: borderline bank-gate calls flip between
runs (SQuAD accepted by the 8B arm, rejected by the 32B arm) — majority-
vote gating queued. Name-exclusion caught two DROP re-uploads.

Column readings: SQuAD = loop wins at EVERY scale (benchmark-specific
conventions, learnable, nobody has them natively — even GPT-5.5 gains
+9pp). AIME = solver capability dominates; loops add n.s. amounts or ship
seed. SearchQA = solved by DIAGNOSE-mode (strong reflector diagnoses, solver self-phrases) — see Ablation A.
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
| GPT-5.5 strong/strong FULL SkillOpt replica (patch + reject buffer + meta notes + teacher self-refinement; budget-matched) | 0.486 (0 accepts, ships seed) |
| **GPT-5.5 DIAGNOSE-mode (diagnosis only; solver self-phrases)** | **0.659** (beats self-best z=6.1) |

**32B fair fight (same arms, budget-matched):** seed 0.664 / blind
0.663 / **full SkillOpt replica 0.696** (+3.2 vs seed z=3.0; ties self
0.701 z=0.44) / self 0.701 / **diagnose-mode 0.792** (beats replica
+193/−59, z=8.4). The full SkillOpt machinery DOES work at 32B — it
recovers self-reflection-level gains where blind rewrites got zero — but
diagnose-mode beats it by ~10pp at the same budget, and at 8B the replica
gets nothing while diagnose-mode gets +16pp. Role decomposition >
machinery around the wrong role assignment.

32B diagnose-mode: **0.792** (vs seed z=10.4, vs self-best 0.701 z=8.2).
DIAGNOSE-MODE = the two-factor law made causal: strong diagnosis ×
self phrasing beats both pure configurations at both scales. It is now the
framework's default reflection architecture (supersedes mixed-authorship
recommendation).

Head-to-head on 150 identical fresh items (8B solver): self-written skill
0.320 vs GPT-5.5-written 0.220 vs seed 0.207 (self vs gpt +20/−5, z=2.80)
— near-identical CONTENT, wildly different effect. A skill is a control
signal; effectiveness depends on phrasing match with the target's own
distribution. 32B corroboration: self-reflection SQuAD 0.852 > GPT-refl
0.820 (z=3.47); self SearchQA 0.701 > GPT-refl 0.663.

But the direction FLIPS when the failure pattern is beyond self-diagnosis
(Ablation B). Reflector value = diagnosis ability × phrasing match.

**Diagnose-mode generalization (complete, all four regimes):**
| dataset × solver | self | strong-authored | diagnose-mode | winner |
|---|---|---|---|---|
| SearchQA-8B | 0.605/0.582 | 0.486 | **0.659** | diagnose (z=6.1) |
| SearchQA-32B | 0.701 | 0.663–0.696 | **0.792** | diagnose (z=8.2) |
| SQuAD-8B | null | **0.825** | 0.778 | strong-authored (z=3.9) |
| SQuAD-32B | 0.852 | 0.820 | 0.845 | diag ties self (z=0.8), beats strong (z=3.0) |
| AIME-32B | 0.242 n.s. | 0.242 n.s. | 0.183 (+3/−8 vs seed, n.s.) | nobody — capability wall (falsification corner holds; frozen-val +5.3pp did not transfer, as predicted) |

Final law: self-phrasing is optimal iff the target can faithfully RENDER
the needed rules (coarse conventions: always; precise conventions: only
above ~32B paraphrase fidelity — SQuAD-8B is strong-authoring's one true
win). No static configuration dominates all cells ⇒ recommended default:
MIXED AUTHORSHIP — offer diagnose-rephrase AND strong-authored candidates
every round; the fresh-batch gate (the reliable component throughout)
chooses per task.

**Multi-seed replication of the diagnose-mode headline rows (3 independent
end-to-end runs each, 2026-08-13/14):** 8B = 0.659 / 0.620 / 0.640 (mean
0.640 ± 0.020; seed 0.499 → +14.1pp mean, every run z ≥ 5.6). 32B = 0.792 /
0.756 / 0.784 (mean 0.777 ± 0.019; seed 0.664 → +11.3pp mean). Round-0
acceptance signature reproduced in all six diag runs (margins +9 to +24,
z 1.9–3.7). Run-to-run spread ~2pp = accept-lottery variance; the effect
is an order of magnitude larger than the spread.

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

## Ablation E — budget scaling at the frontier (SearchQA × GPT-5.5)

SkillOpt-direction scaling: rounds 8 × cands 8, acceptance batch 400 (gate
resolves ~3pp vs 120-item gate's ~8pp), reflection token fix (reasoning
models starve visible text at max_tokens 1500 — observed 1-2 usable of 8
candidates; 6000 fixes it). Result: r0 accepted +24/z=3.73 on fresh bank
items, train 0.72→0.82, frozen val +4pp — and test 0.860: tie with seed
0.869 (z=1.25), marginally below the unscaled loop 0.874 (z=2.17). Cost
9.5M tokens (~$40).

Reading: pool-verified gains at the frontier hit the transfer law — the
benchmark seed is already convention-saturated. Endpoint framing vs
SkillOpt: their SearchQA is 77.7 (no skill) → 87.3 at 213.8M tokens; ours
is 0.869 with a one-line seed → 0.874 endpoint at ~2% of their budget. The
+9.6 headline is mostly baseline choice; scaled search confirms there is
nothing above the seed ceiling to buy on this benchmark.

## Superseded/legacy rows (appendix)
Sonnet SearchQA (self-reflection era): direct 0.894 / seed 0.905 / loop
0.905. NQ-open row (32B): 0.167/0.170/0.169. DocVQA-2026: VL-32B 0.130,
VL-7B 0.133 (seed=loop both scales). All AIME noise-floor work (±5 flips
on n=120 below temp-0 serving reproducibility; 8/18 reruns flip).
