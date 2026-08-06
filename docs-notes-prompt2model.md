# prompt2model (neulab) — survey takeaways for Prompt2Skill (2026-08-06)
Full agent report archived in session transcripts; repo clone in scratchpad.

Pipeline: parse (instr+demos, 6-shot metaprompt, rightmost-JSON, 5 retries) ->
dataset RETRIEVE (dual-encoder over all-HF description index @1000 -> top-25
-> LLM rerank dataset-level then config-level, 5-vote majority w/ hallucination
rejection -> LLM column selection, fail-closed vs schema, taught refusal ->
canonicalize input/output) -> optional TRANSFORM (explain -> frozen PLAN ->
per-row transform @ temp0, failure budget 33%/dataset, max 3 datasets) ->
GENERATE (temp anneal 0.5->1.7, high/low-quality example tiers, multi-vote
label cleaning) -> process -> finetune -> eval -> demo. All via one APIAgent
(LiteLLM) with content-filter sentinels + dynamic max_tokens.

Adoption ranking for us (agent's + mine, merged):
1. Plan-then-transform w/ frozen plan (amortized reasoning; auditable artifact)
2. Column selection: schema-validated, fail-closed, refusal-in-context
3. 5-vote majority + out-of-set-as-abstention on ALL discrete selections
4. Hierarchical evidence (descriptions->configs+sample rows->full rows)
5. Two-tier example conditioning + temp annealing + multi-vote labels in gen
6. HyDE (hypothetical dataset card as query; works with keyword search)
7. Per-source failure-rate budgets (not just per-item validation)
8. Rightmost-balanced-JSON + parse-failures-as-retryable
9. Cached prefiltered HF metadata index (worth it at scale; steal truncation/
   flattening conventions now)
10. status.yaml stage-checkpoint pattern (we have equivalents)

Their weakness vs us: single-turn prompt chains everywhere (hence all the
voting/validation); vestigial task types -> everything is the 2-column
contract (validates our canonical item contract).
