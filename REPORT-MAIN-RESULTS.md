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
| Claude Haiku 4.5 | 0.290 | 0.315 | 0.269 (loop honestly rejects all;
ships seed — the 0.315 vs 0.269 pair is an identical-skill eval replicate
bounding SB harness noise at ±4–5pp) |
| GPT-5.5 | 0.258 | 0.315 | 0.261 (loop accepted r0/r1 on fresh batches,
but the 12-item frozen val picked r0 on a one-item margin — below seed on
test; SB's rollout cost pushed val size under the reliable-selection
threshold) |

**DROP EM (n=1000; added 08-13 — new benchmark, diagnose-mode loops):**
| solver | direct | seed | system |
|---|---|---|---|
| Qwen3-8B | 0.540 ± 0.003 (3) | 0.616 | **0.692 ± 0.003 (3)** (spec-derived seed wins; loop adds 0 — honest) |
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

## Ablation F — difficulty-targeted training (hard-only filter vs
## SIPDO-style curriculum; math, 2026-08-19/20)

Question (user): does making the training pool progressively harder make
the skill progressively better without regressing? Three arms share spec,
banks, diagnose-mode, and budget; only pool policy differs. Unfiltered =
the plain fresh-batch loop. Hard-only = pool keeps only current-skill
failures. Curriculum = probe-based tiering (mastered / frontier = current
fails but seed-or-direct solves / deep = all fail), frontier-band stages
with performance-triggered promotion, replay-mixed acceptance (~70% fresh
frontier + 30% mastered) with a no-worse-on-replay guard, champion
regression gate at stage boundaries, tier-stratified frozen val.
(Curriculum arms ran local reflectors — 32B self, 8B←32B — during the
proxy-budget outage; defensible per the Ablation B saturation result but
not reflector-matched to the other arms.)

Test results (AIME n=120 / LiveBench-Math n=250), 7k-token rollouts:
| arm | 32B AIME | 32B LiveBench | 8B AIME | 8B LiveBench |
|---|---|---|---|---|
| direct | 0.217 | 0.112 | 0.200 | 0.116 |
| seed | 0.225 | 0.096 | 0.167 | 0.104 |
| unfiltered loop | **0.242** | **0.188** (z≈3 vs seed) | 0.175 | 0.124 |
| hard-only | 0.192 | 0.132 | 0.175 | **0.076** (regression) |
| curriculum | 0.192 | 0.124 | 0.158 | 0.096 |

Internal vs external: the curriculum looked excellent inside — 32B frozen
val seed 0.407 → shipped checkpoint 0.593 (+18.6pp), 8B 0.414 → 0.536,
monotone checkpoint ladders, 5/9 and 4/7 round accepts, stage promotions
unlocking fresh accepts exactly as designed. None of it transferred:
ordering at both scales is unfiltered ≥ curriculum > hard-only. The
guards DID hold — curriculum never regresses below seed (hard-only-8B's
0.076 crater is the counterfactual) — but a gate can only refuse damage,
not make band-specific lessons general.

Mechanism (the skill texts say it all): the unfiltered loop wrote a
12-step process checklist (constraint extraction, exact arithmetic, case
enumeration, substitute-back verification). The curriculum's winning
checkpoint is four sentences of token-budget management ("engage the core
immediately, drive to completion, don't restate"). Training concentrated
on the hard band, where the dominant failure is running out of the
7k-token budget (9.9% of curriculum rollouts truncated vs 5.7%
unfiltered; 28% of AIME test calls truncate) — so self-diagnosis
correctly learned budget coping, which the tier-stratified frozen val
(overweighting long hard items) rewarded, and the benchmark's natural mix
did not. What a skill learns is set by the failure distribution it trains
on; concentrating on the hard tail teaches tail-coping, not math.

Tiering census (replicated across 7 independent 450-item fetches, both
solvers): discovered math banks are ~73% mastered, ~20% deep (seed and
direct also fail), and only ~7% frontier — the learnable band is thin,
and part of "deep" is token starvation, not capability (see below).

Confound + follow-up: the 7k cap conflates difficulty with truncation —
in the loop (tiering counted starved items as deep; diagnosis saw
truncation failures) and in the tests (28% AIME truncation
under-measures every arm). 16k-budget re-tests of all five skills ×
both solvers × both benchmarks are running (labels *-16k). Expected:
verbose skills (unfiltered, seed) rise; the curriculum skill is flat by
construction (its lesson is thrift). A clean curriculum rerun would need
16k rollouts inside the loop so the hard band shows genuine reasoning
failures to the reflector.

3-eval stds for the 8B 16k re-tests (2026-08-29): AIME direct
0.214±0.017 / seed 0.194±0.010 / loop 0.189±0.032 / hard-only
0.186±0.005 / curriculum 0.172±0.017; LiveBench 0.112±0.008 /
0.099±0.013 / 0.112±0.004 / 0.079±0.015 / 0.084±0.011. With error bars:
direct ≥ every trained condition at 8B on math (both benchmarks), and
hard-only's LiveBench damage (0.079) is >2 std below direct — the
orderings are stable, not draws.

### Ablation F cont. — 16k re-tests, SQuAD curriculum, and generative
### (SIPDO-faithful) synthesis (2026-08-20/21)

16k-budget re-tests of all five math skills (both solvers, both
benchmarks): AIME lifts a few points for verbose skills (32B seed 0.225 →
0.267, now the best 32B AIME number of any arm at any budget; 8B direct
0.200 → 0.233, best 8B number) while every evolved skill converges to
~0.225 at 32B; LiveBench barely moves (32B loop 0.188 → 0.172 — the
transfer win is real, not a truncation artifact; hard-only-8B stays
cratered at 0.068 — skill damage, not budget). Sharpened law: on
capability-walled tasks, skill text has a SIGN, not just a magnitude —
minimal prompts win once the budget confound is removed; the 7k AIME gaps
between arms were mostly budget artifacts (28% test-call truncation).

SQuAD filtering-curriculum (16k rollouts): 8B DRY-FAILS (0 accepts, ships
seed, 0.662) — the frontier band (~5% of items; at r0 by construction
"items where the seed's own phrasing hurts") starves a solver whose
rephrase fidelity is weak. 32B: 0.836 — ties the saturated top cluster
(unfiltered 0.820 / diagnose 0.845 / self 0.852), no win, no starvation.

Generative version (--sipdo; faithful to SIPDO's mechanism per the user's
correction — GENERATION every round, not hard-item selection): the
frontier agent synthesizes ~45 new items per round targeted at the
current diagnosis, self-verifying answers (generic instruction, agent
decides how); solver-side probe gate drops unverifiable items; reflection
sees natural real mix + synth; acceptance and frozen val stay ALL-REAL
(anti-skew anchor). Machinery validated: 41–45/45 items probe-validate
per round; 32B accepted r0 (+9.3pp frozen) and reached the plateau in 1
accept. Results: 32B 0.834 (= the same 0.83–0.85 saturation band); 8B
0.664 (one accept, correctly rejected by frozen val; ships seed).

Program verdict (filtering AND generation, both scales, math and SQuAD):
no data policy beats the plain unfiltered loop anywhere, because the two
failure regimes are exactly the ones data cannot fix — capability walls
(AIME; 8B rephrase fidelity on precise conventions) and convention
ceilings the unfiltered loop already reaches (SQuAD-32B ~0.84). The
curriculum's guards and the synthesis pipeline are validated components
(no-regress held everywhere; generation+verification yield is high), but
skill-space optimization saturates too fast for difficulty scheduling to
have room to pay off. Data policy is not the binding constraint of the
closed loop; reflection authorship (Ablation A/B) and solver capability
are.

## Baseline skills — existing general prompts, adapted variants
## (reviewer-proofing the direct-vs-system comparison; 2026-08-27/28)

Conditions: CoT = zero-shot CoT (Kojima et al. 2022) verbatim; PS+ =
Plan-and-Solve+ (Wang et al., ACL 2023) verbatim; PS+A = PS+ with ONE
task-naming sentence prepended (the "trivially adapt a general file"
move). Note: Anthropic's public skill library contains no applicable
general problem-solving skill (all tool/domain-bound) — the literature
prompts ARE the existing general skills.

| 32B | direct | CoT | PS+ | PS+A | P2S system |
|---|---|---|---|---|---|
| SearchQA | 0.613 | 0.693 | 0.698 | 0.742 ± 0.005 (3) | **0.777 ± 0.019** |
| SQuAD | 0.695 | 0.615 | 0.640 | 0.659 ± 0.003 (3) | **0.820** |
| AIME | 0.217 | 0.217 | 0.233 | 0.208 | 0.242 (n.s.) |

| 8B | direct | CoT | PS+ | PS+A | P2S system |
|---|---|---|---|---|---|
| SearchQA | 0.433 | 0.569 | 0.571 | 0.642 ± 0.003 (3) | 0.640 ± 0.020 (TIE) |
| SQuAD | 0.737 | 0.697 | 0.647 | 0.677 ± 0.004 (3) | **0.825** |
| AIME | 0.200 | 0.192 | 0.175 | 0.175 | 0.175 |

**Task-crafted skills** (authored by the assisting LLM from task
knowledge + train-side conventions, ~30 min each; honestly labeled: NOT
human-written — for genuinely human-written skills found online see the
SkillOpt-skills rows below; 3 evals per cell):
| | SearchQA | SQuAD | AIME |
|---|---|---|---|
| hand-crafted 32B | 0.611 ± 0.000 | 0.773 ± 0.003 | 0.211 ± 0.013 |
| hand-crafted 8B | 0.432 ± 0.002 | 0.781 ± 0.002 | 0.175 ± 0.025 |
| P2S | **0.777 / 0.640** | **0.820 / 0.825** | 0.242 / 0.175 |

Hand-crafting never matches P2S: on SQuAD careful span rules buy +5-8pp
over direct yet stay ~5pp below the loop at both scales; on SearchQA the
expert Jeopardy skill is a NO-OP (= direct) at both scales while P2S is
+16pp — and note the inversion vs adapted-PS+ (hand-crafted wins SQuAD
0.773 vs 0.659 but loses SearchQA 0.611 vs 0.742): what a skill SAYS
matters less than whether its phrasing lands in the solver's dialect —
the loop optimizes both at once, a human author cannot.

**SkillOpt's published skills on our harness** (verbatim from
microsoft/SkillOpt; only the answer-tag harness sentence appended):
their human-written SearchQA initial skill is an EMPTY placeholder ("No
learned rules yet") — documenting that even SkillOpt's authors start
from nothing on this task; their human-written LiveMath heuristics and
SB skill are real. We evaluate the initials AND their gpt5.5-trained
checkpoints (ckpt-qa 9.9KB, ckpt-math 3.3KB) at both scales — the
trained-artifact-vs-trained-artifact comparison. Results pending
(labels qonly-hw/ckpt-*, lm-hw/ckpt-*).

Readings: general prompts help SearchQA (reasoning scaffold + domain
naming buys +8-12pp) but plateau — P2S beats the best general condition
by +3.5pp at 32B (0.777±0.019 vs 0.742±0.005, z≈3.1; P2S's worst run
exceeds PS+A's best); at 8B PS+A ties P2S (0.642±0.003 vs 0.640±0.020 —
honest cell).
On SQuAD every general skill lands BELOW direct at both scales (span
conventions are in no general file; P2S +16pp over the best general).
AIME: capability wall, all conditions within noise. One-shot generated
skills (Ryan's condition) = Ablation C (≈direct or worse) — appendix.

## Prompt2Skill vs Prompt2Model — same-dataset cross-table (2026-08-27)

**September 23 audit correction:** The historical numbers and interpretations
below are retained as notes, not a controlled comparison. Saved MCoNaLa
summaries included all 210 examples, including three demonstrations; the
38.78 ChrF++ corrected score on 207 items supersedes the 39.1 claim below.
The corrected other example-conditioned runs score 33.31 and 38.93. See
[the pilot audit](paper/automl_pilot_audit.md) for consistent rescoring and
limitations, including different prompts/backbones and truncated predictions.
No new Qwen3-8B/LoRA comparison has been run.

Input = the identical NL prompt for both systems (prompt-only, no
examples); both powered by local Qwen3-32B end to end; identical test
sets and metric code. P2M rerun = their open-source pipeline
(generation-only: dataset-retrieval dep unbuildable, and on SQuAD it
would retrieve the eval set itself; 1000-example cap; flan-t5-base).

| dataset (metric) | P2S system | P2M rerun | P2M paper* |
|---|---|---|---|
| SQuAD (EM) | **0.820** | 0.171 | 0.615 |
| MCoNaLa-ja (ChrF++) | **30.6** | 11.4 | 13.1 |
| Temporal (ChrF++) | **25.7** | 15.1 | 55.2 |
| Ecommerce Text (acc) | **0.877** | 0.787 | — |
| Textual Entailment (acc) | **0.837** | 0.637 | — |

**P+E arm (input parity with P2M's protocol — same prompt + 3
exemplars, exemplars leakage-clean):** MCoNaLa 39.1 ChrF++ (exemplar-
excluded n=207: see note; beats gpt-3.5's 37.3 and is 3x their 13.1);
Temporal **68.8** ChrF++ / 0.69 EM (vs their 55.2 — the last losing row
FLIPS once the input carries the format their protocol always had; the
shipped artifact is the prompt-with-examples floor candidate). With P+E,
P2S beats P2M's published numbers on all three of their tasks.

*paper numbers use gpt-3.5 generation + dataset/model retrieval +
few-shot examples in the prompt. Matched-condition: P2S 5/5. Vs their
published numbers: P2S wins SQuAD +20.5pp and MCoNaLa 2.3x; Temporal is
their one win (55.2), attributable to few-shot format access — the
identical Qwen scores 69.8 the moment one sentence specifies the target
format, and prompt-only synthesis invented a DIFFERENT format (loop
accepted it at z=4.9; zero exact-format matches on test). Lesson pair:
(a) only real data carries real conventions; (b) P2M's published wins
ride on example-carrying prompts (P+E), which is the input-parity rerun
to add if contested.

Framework changes shipped during this program: router generate-branch
(discovery failure -> synthesis-mode training), prompt-as-floor final
selection (user prompt always a candidate; ties break toward it), stem-
match entailment scoring (verb-form answers), Qwen think-block/format
shims for the P2M baseline harness.

## tau2-bench retail — executable tool use (rebuttal, 2026-11-08/09)

Added for the reviewer concern that 3/4 benchmarks evaluate text answers.
tau2-bench retail (sierra-research/tau2-bench @033bf08): multi-turn customer
service where the agent calls tools that mutate a store database; reward =
final DB state match AND NL assertions (judge gpt-5.4-mini). Official split,
74 train / 40 test, disjoint. User simulator gpt-5.5 for every arm. Skill
appended to tau2's stock LLMAgent prompt as a `<skill>` block (direct =
unmodified stock prompt). Test: 40 tasks × 2 trials, same trial seeds
across arms. Scripts: `scripts/tau2_runner.py`, `scripts/tau2_closedloop.py`,
`scripts/tau2_report.py`; runs under `runs/tau2-retail/`.

Loop = diagnose mode (GPT-5.5 analyst, solver rephrases), data-blind seed
from one NL prompt, official TRAIN split replaces discovery (disclosed
deviation), 14 frozen-val + three 20-task batches, 2 rounds × 2 candidates,
fresh-batch paired acceptance (wins > losses, z ≥ 1.0), prompt/seed/accepted
final selection on frozen val.

| solver | direct | seed | system (shipped skill) |
|---|---|---|---|
| Claude Haiku 4.5 | 0.800 (pass^2 0.700) | 0.787 (+6/−7 vs direct) | 0.825 (+6/−4, p=0.75) |
| GPT-5.5 | 0.863 (pass^2 0.800) | 0.825 (+4/−7, p=0.55) | 0.850 (+5/−6, p=1.0) |

All 8 candidate edits were rejected at the fresh-batch gate (Haiku +4/−4,
+3/−5, +2/−0, +1/−3; GPT-5.5 +0/−2, +1/−2, +0/−0, +0/−0); both loops shipped
the seed, so the "system" column is an identical-skill replicate of the seed
column — its spread (Haiku 0.787 vs 0.825, GPT-5.5 0.825 vs 0.850) bounds
harness noise at ±2.5–4pp. Pooled shipped-skill: Haiku 0.806 vs direct
0.800; GPT-5.5 0.838 vs direct 0.863. No arm differs significantly from
direct (sign tests p ≥ 0.55). Reading: same pattern as SpreadsheetBench for
frontier solvers — with the domain policy and tool schemas already in
context, 80–86% direct success leaves little skill-learnable headroom; the
gate prevents harmful edits but the loop adds nothing here. Limits: one
domain, n=40, 2 rounds, no open-weight solver (no free GPUs during run).
The loop used the official train split directly — the data-discovery stage
was NOT run (it is defined over static input/output datasets), so this tests
refinement only, not the full prompt-to-skill pipeline.

## SpreadsheetBench — why frontier solvers do not improve (2026-11-09)

Post-hoc analysis of existing test records/traces (no new rollouts):
`python scripts/sb_failure_analysis.py`.

1. Frontier failures are almost never wrong values. Of 280 test tasks, Haiku
   / GPT-5.5 runs have only 7–23 value mismatches; the rest are "expected
   cell is empty" (90–143) and "no output file" (37–103).
2. Empty cells = unrecalculated formulas. The comparator loads outputs with
   `data_only=True`; openpyxl saves formulas without cached values and the
   harness never recalculates (the candidate skill dir holds only SKILL.md,
   no recalc.py). 86–95% of empty-cell failures wrote a formula; only 2–8 of
   72–88 passes did. 56% of test instructions ask for a formula/function;
   frontier solvers pass 0.10–0.11 of those vs 0.45–0.57 of the rest. (Whether
   those formulas were correct is unknown — outputs were not retained.)
3. GPT-5.5 premature completion: 91–142/280 rollouts open with
   `ACTION: TASK_COMPLETE` before any tool call; 71–101 of those end with no
   output file. Haiku never does this; its no-output runs include API
   failures (60/99 zero-token rollouts in seed-haiku-r2).
4. The loop could not see either failure: the synthetic training pool has
   13% formula requests (vs 56% on test) and is easier (incumbent 0.38–0.93
   on generated batches vs 0.26–0.31 on test), and SB reflection receives
   only the first 260 chars of failed instructions — no traces or verifier
   messages (`closedloop_sb.py` `instruction_of`). The GPT-5.5 skill even says
   to use formulas when requested.
5. Noise exceeds any plausible effect: identical-skill replicates flip 43–56
   of 280 tasks (Haiku seed 0.314 vs 0.268 with the same skill).
6. Why Qwen gains: its failures are generic — Qwen3-32B direct → draft cuts
   no-output 33 → 6 and lifts formula tasks 0.064 → 0.192 (the draft's
   example code writes computed values). Frontier solvers already have that
   competence.
7. Haiku's no-output failures are tool calls written as Anthropic XML
   (`<function_calls>`) instead of the harness's `Action: {json}` format, so
   they never execute (62/62, 37/37, 45/45 in direct/seed/loop runs).

## SpreadsheetBench with a shared stored-values note (2026-11-09)

Same skills, one change to the harness for EVERY method: the task prompt
ends with `configs/sb_stored_values_note.md` (checker reads stored values, no
recalculation; recalculate with LibreOffice after writing formulas, or write
values). One run per arm, 280-task test split, scorable tasks only (130-9
excluded; 3 Haiku rollouts hit the 30-min timeout and are unscored).
Launcher `scripts/sb_stored_values_eval.py`, table
`python scripts/sb_stored_values_report.py` (labels `sb-sv-*`).

| solver | method | old (no note) | new (note) | new vs direct (W/L, sign p) |
|---|---|---|---|---|
| Claude Haiku 4.5 | direct | 0.290 | 0.679 | -- |
| Claude Haiku 4.5 | seed = shipped P2S skill | 0.315 | 0.668 | +39/−43, p=0.74 |
| GPT-5.5 | direct | 0.258 | 0.556 | -- |
| GPT-5.5 | seed | 0.315 | 0.591 | +67/−57, p=0.42 |
| GPT-5.5 | shipped P2S skill | 0.262 | **0.631** | +66/−45, p=0.057 |

- The note lifts every method by 29–39pp; formula-request tasks go from
  ~0.10 to 0.58–0.67 (on par with other tasks). Passing GPT-5.5 rollouts that
  wrote formulas: 3–8 → 67–74, i.e. most old empty-cell failures were correct
  formulas without stored results.
- With the interface fixed, GPT-5.5 orders P2S > seed > direct (+7.5pp vs
  direct, borderline p=0.057, single run). Haiku's loop shipped its seed, so
  its P2S = seed ≈ direct.
- Remaining GPT-5.5 failures are dominated by premature completion: 108–140
  of 280 rollouts open with `ACTION: TASK_COMPLETE` (fewest with the P2S
  skill), 80–98 end with no output. Not addressed by this note.
- Main-table SB numbers are unchanged; this is a separate, harness-fixed
  evaluation.

## Superseded/legacy rows (appendix)
Sonnet SearchQA (self-reflection era): direct 0.894 / seed 0.905 / loop
0.905. NQ-open row (32B): 0.167/0.170/0.169. DocVQA-2026: VL-32B 0.130,
VL-7B 0.133 (seed=loop both scales). All AIME noise-floor work (±5 flips
on n=120 below temp-0 serving reproducibility; 8/18 reruns flip).
