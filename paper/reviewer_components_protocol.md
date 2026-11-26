# Reviewer component comparisons

Authorized on 2026-11-08: one independent run each on SQuAD and SearchQA.
Only this campaign resumes; historical results remain unchanged. The user
authorized stopping the jobs occupying both GPUs.

## Conditions

All target inference uses Qwen3-32B BF16 at revision
`9216db5781bf21249d130ec9da846c4624c16137`, with thinking disabled.
GPT-5.5 authors the Data Agent setup, synthetic items, and reflective edits.
Each task has one optimization seed, numbered 0.

1. Full Data Agent plus the Skill Agent, with final skill selection.
2. Description-only synthetic proxy data, followed by the identical Skill
   Agent and final skill selection, starting from the same initial skill.
3. GPT-5.5 authors one skill from the task specification and ten constructed
   input-reference examples, without execution feedback or reflective editing.
4. Qwen3-32B authors one skill using the identical prompt and ten examples.
5. Export the full Data Agent run's last incumbent instead of its selected skill.

Both ten-example baselines use the same deterministic sample from the full
Data Agent reflection partition, excluding acceptance and selection items.
They receive no initial skill, solver predictions, or evaluation scores.
Author instructions distinguish plain skill text from the future solver's
answer tags. Only a complete outer response wrapper or code fence is removed.
AIME and SpreadsheetBench are outside the authorized scope.

## Data And Budgets

Each data condition constructs 1,600 usable proxy items: 850 reflection,
600 acceptance, and 150 final-selection items. The five reflection prefixes
have 250, 400, 550, 700, and 850 items. Each round proposes five candidates
and evaluates them and the incumbent on 120 fresh acceptance items. Thus
optimization uses 6,350 solver evaluations when all proposals are usable.
At most seven distinct initial/accepted skills require 1,050 terminal-selection
evaluations: a maximum of 7,400 adaptation solver evaluations per condition.
Realized usage and acquisition checks are recorded, not assumed equal.

Acceptance retains positive paired gain and z >= 1, a heuristic screening
threshold without multiple-comparison correction. Final selection uses the
standalone automatic driver's tie priority: Direct, initial skill, last
incumbent, then earlier accepted skills, using frozen validation scores.

The ten-example baselines use one author call each. They are lower-budget
alternatives, not fully compute-matched reflective-editing ablations.
The last-incumbent control reuses the full trajectory and changes only the
export decision. Identical skills share their target predictions.

Acquisition reuses existing dataset discovery, conversion, task-compatibility
and answerability checks, source revision recording, and input overlap
exclusion. No benchmark training examples are supplied. Synthetic generation
receives no retrieved examples. Its six-item inspection probes are excluded
from the usable pool; it does not retain only seed-solved examples. Target
inputs are used for overlap exclusion, not as author demonstrations. Lexical
checks do not establish semantic independence or absence of pretraining exposure.

Both tasks finish both optimization conditions and both one-call author
baselines before either begins target evaluation. Artifacts and hashes freeze
before evaluation on 1,000 SQuAD and 1,400 SearchQA questions. Metrics are
SQuAD EM and SearchQA containment EM. No across-run standard deviation or
statistical superiority claim is inferred from this single-run campaign.

## Execution

Two A100-SXM4-80GB GPUs run one Qwen3-32B replica each. Text inference uses
16 concurrent requests; independent reflective proposals and synthetic
generation requests use existing tested parallel helpers.
Serving uses vLLM 0.31.0 with its supported native sampling backend
(`VLLM_USE_FLASHINFER_SAMPLER=0`) consistently across all conditions; the host
CUDA compiler cannot compile the installed FlashInfer sampling extension.

The campaign allowance is $200 of shared-account increase, subject to the
existing $1,450 ceiling and $10 in-flight headroom. It is a stop limit, not a
cost forecast; account increases can include concurrent users. A 12-hour
wall-time limit blocks new calls after the deadline. The launch contract
freezes configuration and helper-code hashes. Checkpoints allow resumption
without treating recovery as another independent run.
The user raised the original $75 allowance to $200 during construction.
The runtime spending override retains the original starting balance; the
budget-only code amendment and original contract are archived separately.

## SQuAD Discovery Extension

The initial 24-source SQuAD search produced no admitted proxy items: its
three structurally usable sources had incompatible languages or answer
styles. SearchQA completed optimization and both author baselines, but
the global barrier prevented target evaluation after the SQuAD failure.
The user approved extending automatic SQuAD source discovery. Implementation
was delayed until the 2026-11-09 progress check; the worker had stopped in
the meantime. This delay is not additional optimization or an independent run.

The extension preserves the original 24 source identities, revisions, and
decisions, broadens catalog depth to 32 results per query, and adds up to
four task-only LLM-generated search keywords. At most 48 sources are
considered in total. Independent inspection calls use four workers. All
task-compatibility, answerability, overlap-exclusion, and structural checks
are unchanged. Both data conditions retain their original initial skill,
pool sizes, solver-evaluation allowance, prompts, and acceptance rule.
SearchQA's previously frozen skill texts are reused. The extension is
post-failure and not represented as a preregistered acquisition protocol.
The $200 guard and original deadline are unchanged.

## Authorized Wall-Time Extension

On 2026-11-09 the user approved adding four hours to the original wall-time
deadline to complete the delayed acquisition recovery. The deadline moves
by exactly 14,400 seconds, not four hours from each restart. The $200
shared-account-increase guard, its original starting balance, $10 headroom,
and global $1,450 ceiling remain unchanged. No optimizer settings or code
change. The original contract is archived, and the same checkpoints resume.

Code: `scripts/reviewer_components.py`.
Configuration: `configs/reviewer_components.json`.
Artifacts and final report: `runs/reviewer-components-20261108/`.