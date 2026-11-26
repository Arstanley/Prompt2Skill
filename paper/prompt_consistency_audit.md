# Cross-task prompt consistency audit

Audited September 24, 2026, after the user identified task-specific framework
prompts. This is a source/configuration audit and a proposed correction; it
does not change the historical prompts, scores, or running experiments.
Historical transcripts are not available for every original run, so source
inspection alone cannot certify every historical request byte-for-byte.

## Finding

The current main experiment paths do not all use the same framework templates.
For the intended shared-framework claim, handwritten templates for each stage
should be fixed across tasks. Rendered requests may differ through explicit
inputs: the user's task description, input/output contract, available tools,
current skill, adaptation examples, and feedback. Automatically generated
skills should vary with the task. The previously requested off-the-shelf domain
skills are also deliberately different baseline inputs.

| Path | Evidence | Consequence |
|---|---|---|
| SQuAD and AIME | `scripts/closedloop_auto.py:41` defines shared setup, diagnosis, rewriting, reflection, and synthesis templates. The descriptions differ in `configs/model_extension.json`. | These two tasks already share these template bodies; different task descriptions are expected. This finding is limited to prompt consistency, not a certification of the rest of their protocols. |
| SearchQA | `scripts/closedloop_qa_v2.py:88` and `:107` define Jeopardy-specific diagnosis and rewriting. Its direct-reflection template at `:120` additionally prescribes clue constraints, wordplay, category conventions, and answer granularity. | These are distinct handwritten method prompts. Which template executes depends on diagnosis/direct mode; do not attribute the direct-reflection wording to all SearchQA runs. |
| Spreadsheet | `scripts/closedloop_sb.py:53` defines a separate reflector with workbook-specific strategies and a 130-line limit, versus 40 lines in text direct reflection. The data-agent and draft prompts are also separate. | Tool availability and artifact output require an interface description, but these method instructions additionally supply domain strategies. Some main spreadsheet cells transfer a fixed draft rather than running this reflector; trace the selected artifact before assigning provenance. |

There are additional differences beyond wording. SearchQA hardcodes its seed
and source bank (`closedloop_qa_v2.py:44`); the automatic text pipeline derives
a specification. The extension config uses diagnosis/rewrite for SearchQA and
direct editing for SQuAD/AIME. Some original model launches also differ in
editing mode. Merely moving domain advice into a configuration field would
retain the same intervention and would not establish task independence.

## Proposed corrected contract

1. Put one versioned set of setup, retrieval, adaptation, validation,
   generation, and skill-editing templates in a shared module. Every runner
   must invoke those templates rather than maintain task-specific copies.
2. Define explicit runtime fields for the user request, input/output contract,
   capabilities, current skill, and observed adaptation feedback. Task-specific
   strategy advice must be generated through the common pipeline, not supplied
   as handwritten benchmark configuration. Keep scorers, file transports, and
   test-overlap exclusion in documented adapters.
3. Fix the editing procedure across tasks and solvers, or declare and test a
   common selection policy. Applying diagnosis/rewrite only to selected tasks
   is an additional method difference even with shared prompt text.
4. Freeze template hashes, rendered requests, model settings, and adapter
   provenance in a new protocol/run directory. Reject a resume if that manifest
   changes. Keep historical artifacts and their literal appendix intact.

## Result implications and smallest correction path

The existing scores measure the implementations that produced them. They do
not by themselves support a claim that one unchanged set of framework prompts
was used across all tasks, or isolate optimization from handwritten domain
guidance. Prompt differences alone do not establish test leakage.

- Start with one corrected text run per task on one accessible local solver
  (Qwen3-8B is a practical candidate), under a protocol fixed before viewing new
  test scores. This is a limited validation of the corrected implementation,
  not a replacement for all main-table model rows.
- A SearchQA reflection-only rerun can isolate the effect of replacing its
  templates if its source, seed, and other settings are held fixed. It still
  cannot establish fully automatic source discovery or initialization.
- A full shared-pipeline claim requires rerunning construction and optimization
  wherever that pipeline changes. Re-evaluating an old final skill is
  insufficient. SQuAD/AIME need no rerun solely because their task descriptions
  differ; changes to their editing mode or other protocol would require one.
- Existing Direct and fixed-skill baseline measurements can be reused only
  where the model, inference contract, evaluation data, scorer, and budgets
  remain identical. Matched seed comparisons within an old task remain
  comparisons under that old optimizer; they are not automatically results for
  the corrected shared framework.
- Spreadsheet reruns remain outside the user's latest authorized scope.
  If retained without correction, label those results as the specialized
  spreadsheet implementation and qualify cross-task claims accordingly.

No reruns were launched by this audit. No corrected-template performance is
known yet, and existing scores must not be relabeled as using the proposed
shared templates.
