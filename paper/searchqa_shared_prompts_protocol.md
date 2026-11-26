# SearchQA reconstruction with shared text prompts

Authorized September 24, 2026: one new run each for Qwen3-8B and GPT-5.5.
No additional solvers, repetitions, seed-ablation arms, or spreadsheets.

The task request is the existing sentence, “I want a model for answering
Jeopardy! questions.” Both solvers execute the generic `AutoLoop` used by
SQuAD/AIME. They derive a specification and initial skill from this request
and discover data through the generic retrieval path. There is no copied
historical seed, accepted skill, or fixed SearchQA source bank. Protocol
`shared-text-setup-v2` appends the same domain-neutral answer contract to the
generic specification and synthesis templates: references and solver answers
must express the same semantic answer content, without an introductory or
question wrapper. A shared GPT-5.5 consistency review checks each proposed
specification against the request and contract, including task type, input
requirements, answer style, matching mode, and seed instructions. Both solvers
use identical review instructions; no dataset ID or benchmark score enters
that review. REFLECT is unchanged. Both solvers use direct reflection, with
GPT-5.5 as the reflector/data-tool author; initial specification derivation,
compatibility checks, rollouts, and acceptance use the target solver as in
AutoLoop. This changes more than reflector wording relative to the
historical specialized SearchQA driver; it is a reconstruction of the shared
pipeline, not an isolated prompt-wording ablation. Historical SQuAD/AIME runs
did not use this v2 contract or consistency review and must not be described
as having used the complete revised protocol.

Dataset discovery first tries each generated Hub query verbatim. When that
repository-name search is empty, it tries up to four lexical terms from the
query, removing only generic stop words, collecting at most ten candidates.
This fallback contains no benchmark names or fixed source IDs. Actual queries
and returned IDs are logged. Existing compatibility and exclusion checks
still decide which sources to accept; SearchQA and MRQA repositories are
excluded from construction.

The maximum is six rounds with six candidates per round and early stopping
after three successive rounds without acceptance. Retrieval starts with 400
items (250 reflection, 150 terminal selection), grows reflection by 150 per
round, and uses 120 fresh items per acceptance step. Acceptance retains the
existing paired margin and z>=1 criterion. Optimization outputs are capped
at 600 tokens, matching the old SearchQA rollout limit. The final frozen skill
is tested once on the original 1,400 question-only SearchQA items, using the
unchanged containment scorer, temperature 0, and 300-token answer limit.
Unchanged historical baseline results remain separate and reusable; the main
table is not automatically replaced.

The runtime source is copied before any model calls. A generic isolation fix
removes AutoLoop's fallback from empty reflection data to terminal-selection
examples in synthesis context. If retrieval finds
no usable bank, the original synthesis route is used with bounded accumulation
to obtain a full 400-item bootstrap; the legacy generator could otherwise
return at most 90 items and leave reflection empty. Generated items are
deduplicated, screened by the existing seed/probe checks, and excluded against
target questions. Any undersized requested data batch fails explicitly;
there is no successful result from an empty selection or acceptance set.
These generic runtime fixes are disclosed rather than silently applied to
historical runs. Discovery, setup, and template artifacts are saved separately
for the two solvers; discoveries may legitimately differ.

`configs/searchqa_shared_prompts.json` freezes scope and budgets. Executed
source hashes, original-source hashes, exact template text, rendered requests,
responses, selected skills, and per-item test outcomes are recorded under
`runs/searchqa-shared-prompts/`. Only target question strings are exported to
construction for overlap exclusion; target labels are read by evaluation.
Source snapshots refuse mutation, and a live recorded worker cannot be
duplicated. Completion checks validate skill/data hashes, all 1,400 unique
test IDs, and the score recomputed from saved predictions.

The proxy supervisor pauses both paid process groups on a failed budget lookup
and retries, resuming only after a fresh successful check. Its campaign cap is
the lower of starting account spend plus $120 and the existing $1,450 account
ceiling, leaving the original $50 headroom within the user's $1,500 total.
This polling guard is not an atomic provider-side spending limit. Credentials
are passed only in memory. Local Qwen serving reserves 40% of GPU1 (BF16,
32,768 context, maximum 16 sequences), leaving room for the already authorized
small-model AutoML evaluation. GPU0's Qwen32B server is not changed.

The local model is the existing pinned Qwen3-8B checkpoint. The isolated data
tool dependency is smolagents 1.26.0; no running environment is upgraded.
During setup, the discovery helper rejected GPT-5.5's unsupported temperature
parameter repeatedly because it required quotes around the parameter name in
the error text. The frozen helper now recognizes the unquoted name as well,
matching LLMBridge's existing fallback. Failed setup requests and the first
source snapshot are retained in `recovery/temperature-compatibility/`; already
derived specifications were retained for that compatibility retry. No
optimization or test had begun. Its template text and scientific configuration
did not change. Subsequent request records include the effective
source-manifest hash.

The subsequent setup attempts are archived in `recovery/setup-v1-failed/`.
Generated queries such as `jeopardy questions dataset` returned zero Hub
repository matches, although the keyword `jeopardy` returned suitable public
sources. The fallback generator also produced question-form references that
failed exact matching against concise solver answers; Qwen additionally
derived an inconsistent task type and answer style. Neither attempt completed
an optimization round or evaluated the held-out test. The user authorized
repairing the shared automatic setup, and both constructions restart fresh
under v2. Approximately $5.27 of failed-setup spending remains charged to the
original campaign allowance: the account-spend ceiling remains $1,116.04 and
is not reset on restart.
Progress and validated scores are published to
`paper/searchqa_shared_prompts_table.md`. Missing cells denote pending or failed
work, never zero scores. One run per model supports no across-run standard
deviation.
