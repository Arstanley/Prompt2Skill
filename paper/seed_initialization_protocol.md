# P2S initialized from an off-the-shelf skill

This experiment tests whether P2S improves an existing general domain skill,
and whether its final performance depends on the initial skill. It is a separate
initialization ablation, not a replacement for the static off-the-shelf baseline.

The first stage uses Qwen3-32B on SearchQA, SQuAD, AIME, and SpreadsheetBench,
with one optimization-and-test run for each of two arms:

- P2S from the usual initial skill (minimal/task-derived text instructions;
  data-informed draft for spreadsheets).
- P2S from the frozen off-the-shelf domain skill already used in the main table.

This produces eight optimized skills and eight held-out evaluations. The original
off-the-shelf test results supply the static comparator. Compare optimized
off-the-shelf vs static off-the-shelf to measure optimization benefit, and the
two fresh loop arms to measure initialization sensitivity under matched budgets.
On 2026-09-20 the user canceled repetitions 2 and 3 to save cost, allowing the
first off-the-shelf-seeded spreadsheet evaluation to finish. The original frozen
campaign still records its initial three-repeat plan; the scheduling override in
`configs/seed_initialization_schedule.json` and the run's `schedule.json` limits
execution and reporting to repetition 1 without changing existing receipts.

The user also authorized Qwen3-8B and GPT-5.5 on SearchQA, SQuAD, and AIME,
with one fresh optimization-and-test run per initialization: six runs per model,
12 additional runs, and 20 total ablation runs. SpreadsheetBench is omitted for
these two models. These are single-run ablations; no across-run standard
deviation or claim of repeatability is supported. The separate main-table
Llama/Gemma campaign retains its existing scope and repetition count.

Each pair shares solver, reflector, maximum rounds/candidates, rollout settings,
data-discovery/generation policy, test exclusions, and test split. SQuAD/AIME
reuse the same task specifications and discovered banks with fresh history,
cursors, train/validation state, and candidate selection. The external seed does
not rewrite that task specification or bank-discovery calibration. Adaptive data
generation/retrieval can diverge with the model's failures; this evaluates
initialization of the full adaptive system, not a fixed-data optimizer. Report
actual calls/tokens and accepted rounds as well as the maximum budgets. Skill
lengths and thus input-token costs are not equalized. Existing stopping rules
are unchanged.

The spreadsheet comparison reruns the loop in **both arms**: the existing main
table's Qwen P2S spreadsheet entry is evaluation of a fixed selected draft, so
comparing it directly with an optimized external seed would confound starting
skill with additional computation. Both fresh spreadsheet arms receive three
rounds/three candidates and the same synthetic task generation and calibration
procedure. Independently generated task pools can differ between arms; they
never include the held-out benchmark's answers or outcomes.

All seed files are copied from `runs/domain-baselines/skills/off-the-shelf/`
without content changes. SearchQA/SQuAD share the QA skill. The math and
spreadsheet skills retain their existing source provenance. Optimization is
allowed to revise the seed; the exact starting bytes and hashes are archived
for every run. The initial skill remains eligible at final validation selection,
including when no edit was accepted. This guards selection on validation; it
does not guarantee improvement on the held-out test.

`--seed-skill` was added to the three closed-loop runners. It applies only to a
fresh workspace. Resume requires the identical source bytes and preserves the
current accepted skill. Omitting or changing a bound external seed is rejected.
The default behavior of runs without this option is preserved. Test data are
used only by the existing final evaluator, never to pick a seed, accept an edit,
or select a final candidate.

`scripts/seed_initialization_ablation.py --watch` finishes the Qwen32B pilot on
GPU0. The two follow-ups use `--config configs/seed_initialization_qwen8b.json`
or `configs/seed_initialization_gpt55.json` with separate `--out` directories.
They wait for the Qwen32B pilot to finish. Qwen3-8B then takes over GPU0 on port
8003 using its cached, pinned checkpoint and the no-thinking template; GPT-5.5
runs through the proxy alongside it. The separate Llama/Gemma queue uses GPU1.
The ablation shares
the same personal-key **$1,500 total budget**, with checks before and during paid
optimization and a $1,450 pause threshold. Running this pilot is not an increase
to the budget, and completing the broader matrix within that cap is not assured.
Results are combined in `paper/seed_initialization_table.md`, with pending and
omitted cells explicit. Optimization and all remote held-out evaluations are
guarded against the shared spending ceiling. Existing results and frozen
campaign configurations are retained.
