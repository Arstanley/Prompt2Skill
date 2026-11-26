# Frozen domain skill baselines

The main table compares Direct, Off-the-shelf, LLM-generated, and P2S.
Off-the-shelf means an externally published skill; it does **not** assert human
authorship. These sources were selected for domain relevance and compatibility
before evaluating them. Do not revise or select skills using evaluation scores.

## Sources and domain mapping

| Domain | Evaluation | Off-the-shelf source | Pinned revision |
|---|---|---|---|
| General factual QA and reasoning | SearchQA and SQuAD, same skill | [general-reasoning](https://github.com/ahoynodnarb/reasoning-based-skills/tree/c7fc50a45bd3b8368ecd650eabb58ab37440e6de/general-reasoning) | `c7fc50a45bd3b8368ecd650eabb58ab37440e6de` |
| Mathematical and logical problem solving | AIME | [math-logic-reasoning](https://github.com/ahoynodnarb/reasoning-based-skills/tree/c7fc50a45bd3b8368ecd650eabb58ab37440e6de/math-logic-reasoning) | `c7fc50a45bd3b8368ecd650eabb58ab37440e6de` |
| Spreadsheet manipulation | SpreadsheetBench | [xlsx-manipulation](https://github.com/claude-office-skills/skills/tree/9c4c7d5cd2813a8936bf2c9fdb174ea883b85a11/xlsx-manipulation) | `9c4c7d5cd2813a8936bf2c9fdb174ea883b85a11` |

The QA skill is broad factual/academic reasoning guidance, not a specialized
extractive-QA or retrieval pipeline. The math source includes upstream mentions
of AIME/AMC and AIME problem difficulty. It contains general strategies and
reference formulas rather than concrete AIME questions or answer keys. Those
mentions are retained, so this is an off-the-shelf domain skill, **not a claim
that its author was unaware of the benchmark**. Neither source's authorship or
original development-data provenance is independently established.

The exact source paths and SHA-256 hashes are in
`configs/domain_baselines/manifest.json`. Raw source downloads are stored under
`runs/domain-baselines/sources/`, outside the tracked repository. The spreadsheet
source has an MIT license. No license file was found for the QA/math source at
the pinned revision, so its full text is not vendored into the tracked repository.

Candidates considered but not selected: Wholiver/Math.Skill has extensive
multi-file and search workflows; Anthropic's current XLSX file carries a
restrictive license. The selected spreadsheet skill uses the harness's existing
Python/openpyxl tools and needs no additional service or helper executable.

## LLM authorship

One fresh **Qwen3-32B** API request per domain receives only
`configs/domain_baselines/author_system.txt` and the respective `qa.txt`,
`math.txt`, or `spreadsheet.txt`. It receives no conversation history, benchmark
names, examples, answer keys, training data, off-the-shelf skill text, or previous
results. There is no optimization, best-of-N selection, or test-informed revision.
The same three generated files are reused across all solver models. This tests
a fixed local author, not a frontier-authored or solver-self-authored baseline.

For the GPT-5.5 author control, use a separate output tree:

```bash
.venv/bin/python scripts/domain_skill_baselines.py --runs runs/domain-baselines-gpt55-author generate --domains qa math --author-model gpt-5.5 --author-base-url "$P2S_AGENT_BASE_URL"
.venv/bin/python scripts/domain_skill_baselines.py --runs runs/domain-baselines-gpt55-author run --conditions llm-generated --solvers qwen32b --benchmarks searchqa squad aime --repeats 3 --concurrency 16
```

This control makes one fresh request per domain with the same frozen prompts
and 6,000-token output cap. It never restores the archived Qwen outputs or
replaces the original campaign. The prepared QA skill is shared by SearchQA
and SQuAD. Actual author usage and model identity are recorded in the generation
receipt and bound into every evaluation configuration. The three repeats measure
evaluation variability for a fixed skill, not variation between author samples.
This controls author strength and held-out evaluation settings; it does **not**
match P2S's iterative generation, proxy-rollout, or validation-selection budget.
Do not describe it as a compute-matched comparison.

The Qwen3-32B text-only author control completed all nine evaluations. Scores
below are percentages, reported as mean +/- sample standard deviation over
three evaluations of each fixed baseline skill. The P2S column retains the
existing main-table end-to-end runs, not newly matched-budget optimization runs.

| Benchmark | Qwen3-32B-authored baseline | GPT-5.5-authored baseline | Existing P2S |
|---|---:|---:|---:|
| SearchQA (1,400 items) | 60.81 +/- 0.23 | 57.26 +/- 0.11 | 77.76 +/- 1.88 (not comparable; see analysis) |
| SQuAD (1,000 items) | 63.17 +/- 0.21 | 57.10 +/- 0.17 | 82.47 +/- 0.90 |
| AIME (120 items) | 17.78 +/- 1.27 | 19.17 +/- 0.84 | 22.22 +/- 1.74 |

GPT-5.5 authorship does not close the observed P2S gap in this one-shot control:
it lowers QA scores and modestly improves AIME relative to Qwen authorship.
These results do not establish statistical significance, authorship robustness,
or an advantage under matched generation/selection compute. The GPT-5.5 author
receipts record 477 input and 3,810 output tokens across the two selected skill
generations; these counts exclude diagnostic calls or interrupted attempts.
The isolated results and completion receipts are under
`runs/domain-baselines-gpt55-author/evals/`. The GPT-5.5-authored text runs used
a shared vLLM 0.31.0 Qwen3-32B server, while the original Qwen-authored runs used
vLLM 0.26.0. Text evaluation is greedy (temperature 0), so server sampling defaults
do not apply, and both chat templates render identically with thinking disabled.
Small numerical differences between vLLM versions were not separately measured
for text.

### SpreadsheetBench extension

On 2026-11-09 the user asked to add SpreadsheetBench to this control. One fresh
GPT-5.5 request generated the spreadsheet skill from the same frozen brief and
6,000-token cap. It is evaluated three times with Qwen3-32B on the same 279-task
split, 40-turn harness, and concurrency 3. Spreadsheet rollouts sample at
temperature 0.7. The original server (vLLM 0.26.0) applied Qwen's
`generation_config.json` defaults (`top_k=20`, `top_p=0.95`). The shared server
uses `--generation-config vllm`, so these values are sent explicitly with
`--vllm-sampling-json` and recorded in each result configuration. The
remaining difference is the vLLM version. To measure it, the identical archived
Qwen-authored skill (same hash) is evaluated once on the same server under
`runs/domain-baselines-gpt55-author-calibration/`. This calibration result is
not a replacement for the original baseline. Spreadsheet P2S entries in the
main table evaluate a fixed selected draft rather than end-to-end runs.
Runs are registered as `gpt55-author-baseline-v1` in
`runs/EXPERIMENTS_STOPPED.json`; `--campaign` stops a cell when that scope is
removed. Execution is sequential and resumable via
`runs/domain-baselines-gpt55-author/spreadsheet-launch.sh`.

All three GPT-5.5-authored spreadsheet evaluations and the calibration completed
with validated receipts (279 tasks each; task `535-20` is the verified
context-limit failure counted as incorrect, as in the original runs).

| SpreadsheetBench (279 items) | Score (%) |
|---|---:|
| Qwen3-32B-authored baseline (original server) | 17.92 +/- 2.58 |
| Qwen3-32B-authored, same-server calibration (1 run) | 19.71 |
| GPT-5.5-authored baseline | 17.20 +/- 1.64 |
| Existing P2S (fixed selected draft) | 23.30 +/- 1.86 |

The calibration is within the original runs' range, so the server change does
not materially shift this comparison. GPT-5.5 and Qwen authorship are
indistinguishable here, while the GPT-5.5 skill raises median input tokens per
rollout from about 7.1k to 9.9k. See the analysis below for failure modes.

### Why one-shot authorship does not close the gap

This descriptive audit uses the saved per-item records and traces of all
Qwen3-32B evaluations above, pooled over three evaluations per condition.
It explains observed differences; it does not control P2S's larger generation
budget. Because each author produced one skill per domain, it also does not show
that GPT-5.5 is generally a worse author.

**Skill content.** Both one-shot skills are general domain guidance; P2S skills
encode the benchmark's observable answer contract.

- QA: the Qwen skill (5.4k characters) gives generic steps and repeatedly asks
  for concise answers. The GPT-5.5 skill (9.3k) is careful assistant guidance:
  calibrated uncertainty, disambiguating context, "the passage implies", and
  clarifying questions. Neither specifies answer granularity. The P2S SQuAD skill
  (1.2k) says to choose the shortest complete answer and never restate the
  sentence.
- Spreadsheet: the Qwen skill (4.6k) is a general openpyxl/pandas procedure.
  The GPT-5.5 skill (10.0k) is more expert and correctly notes that openpyxl does
  not evaluate formulas, but it recommends writing and preserving formulas and
  never says to store computed values. The P2S draft (3.3k) contains worked
  openpyxl examples that compute results in Python and write values.
- Math: both one-shot skills are strategy catalogues (GPT-5.5: 9.6k characters,
  more olympiad techniques). The three P2S math skills range from 0.3k to 2.2k
  characters and mainly add a verification checklist and answer format.

**SQuAD (strict EM).** Errors are dominated by answer granularity:

| Condition | EM | Mean answer words | Error rate | Over-long answer containing an accepted span | Wrong answer of 8+ words |
|---|---:|---:|---:|---:|---:|
| Direct | 69.4 | 3.83 | 30.6 | 16.5 | 17.5 |
| Qwen3-32B-authored | 63.2 | 4.12 | 36.8 | 19.2 | 22.8 |
| GPT-5.5-authored | 57.1 | 4.71 | 42.9 | 21.0 | 29.0 |
| P2S | 82.5 | 3.09 | 17.5 | 10.1 | 5.9 |

Rates are percentages of all items. Accepted answers have a mean of 2.23 words
(shortest accepted answer per item).
Qwen-authored was correct and GPT-5.5-authored wrong on 289 item-runs, versus 107 in
the reverse direction; the GPT-5.5 answer was longer in 263 of the 289. GPT-5.5
abstentions are rare (0.9% of items). Of 458 Direct-wrong/P2S-correct item-runs,
55.0% had a Direct answer that already contained an accepted span, so about
half of the P2S gain is span trimming; the rest are different span selections.

**SearchQA.** GPT-5.5 authorship loses 304 item-runs versus 155 gained against Qwen
authorship. A longer answer explains only 101 of those losses; most are different
(wrong) entities. The P2S SearchQA score is not comparable with the baselines:
87% of P2S extracted outputs exceed eight words because responses are free-form
reasoning rather than short tagged answers. The selected P2S skill is itself
wrapped in one `<answer>` envelope, the shared answer-format adapter is applied
only to the two baselines, and the containment scorer then searches the entire
300-token response. Saved records retain only 120 characters, so no rescoring is
possible. A strict re-evaluation with full responses and the same output contract
is required before citing a SearchQA P2S gain.

**AIME.** All differences are within evaluation variability (one item = 0.83
points). Pooled accuracies are 21.1 (Direct), 17.8 (Qwen-authored), 19.2
(GPT-5.5-authored), and 22.2 (P2S). The fraction without an integer final answer is
24-30% in every condition, so no format mechanism is identified.

**SpreadsheetBench.** The checker reads stored cell values and does not
recalculate; openpyxl-written formulas are stored without values. Of 521
audited rollouts across all conditions that wrote formulas without recalculating,
only one passed. Rollouts wrote formulas in 21.1% (Qwen-authored), 20.5%
(GPT-5.5-authored), and 14.6% (P2S) of cases. Among rollouts without formulas,
P2S also passed more often (27.2%, versus 22.7% and 21.5%). GPT-5.5's added Excel
expertise therefore does not address the main observed failure mode.

**Interpretation.** In these comparisons, the P2S advantage is primarily
task-contract alignment learned from execution feedback: SQuAD answer granularity
and SpreadsheetBench stored values. It is not evidence of greater domain
knowledge. A stronger one-shot author writes more expert and cautious guidance,
but cannot observe the scorer; on QA, that caution lengthens answers and lowers
strict EM.

The request, raw response, model, generation parameters, token usage, skill hash,
and timestamp are saved in `runs/domain-baselines/author/<domain>/`. Three
evaluations of each fixed skill quantify evaluation variability, not authorship
variability. Failed infrastructure requests may be resumed; an existing response
is never replaced by a newly selected candidate.
The exact three author outputs and receipts are also archived under
`configs/domain_baselines/generated/`. A clean checkout's `generate` command
restores these outputs after validating the frozen request and content hash;
it does not call the model again while that archive is available.
Markdown fences are normalized mechanically when necessary (including a fenced
YAML header converted to frontmatter). The normalization is recorded and does
not change the instruction body or invoke the author again.

## Harness parity and adaptation

- SearchQA and SQuAD use exactly the same prepared QA skill for each condition.
- The entrypoint's metadata is removed as in the existing text evaluators.
  All referenced Markdown files are included verbatim in manifest order because
  the text harness cannot read files. Their full contents are included, with no
  question-dependent retrieval or selective truncation.
- The same application-level answer-tag instruction is prepended and appended
  to both text baseline conditions. Only presentation format is adapted; the
  domain instruction bodies are preserved. Existing Direct/P2S conditions already
  specify this answer-tag interface and retain their published evaluation settings.
- Spreadsheet instructions are preloaded by the existing Trace2Skill executor.
  Both new conditions use the same tools, 40-turn limit, and held-out split.
  For task `130-9`, the existing comparator splits the commas inside the quoted
  worksheet name in `'b2b, sez, de'!A5:V10`, then rejects `b2b` as a range.
  This is a comparator limitation, not an invalid workbook or model error.
  Both new conditions exclude this task in advance and use
  the same 279 scorable items. Original data and legacy records are not modified.
  Most legacy spreadsheet summaries already report 279 scorable tasks; a few
  report 280, so their denominator is not strictly identical. New spreadsheet
  results require a model response or a trace-verified context-capacity rejection
  counted as incorrect under the fixed context/output budget.
- SearchQA uses 1,400 question-only items and a 300-token output limit; SQuAD
  uses 1,000 items and 600 tokens; AIME uses 120 items and 7,000 tokens. Text
  evaluations retain temperature 0, seed 0, and disabled Qwen thinking mode.
- Instruction lengths are recorded by the prepared artifacts and are not
  equalized. Tool and output budgets are equal, but input-token costs can differ.
- Each new result is bound to the skill, source/author provenance, model endpoint,
  evaluator hash, and expected sample count. The table only accepts summaries
  with matching completion receipts and full sample counts without infrastructure
  errors. Missing cells remain `--`; one or two runs are marked explicitly.

The legacy `sb-direct-haiku-r3` summary reports 0/280 but its 280 records all
have zero input and output tokens and missing output files. The main-table
generator excludes this failed run rather than averaging it as model accuracy.
The other two saved Haiku Direct spreadsheet evaluations remain available;
their two-run mean is explicitly marked as incomplete replication.

## Reproduction

From the repository root, with the original benchmark data and Python environment:

```bash
.venv/bin/python scripts/domain_skill_baselines.py fetch
.venv/bin/python scripts/domain_skill_baselines.py generate
.venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen8b --dry-run
.venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen8b --benchmarks searchqa squad aime --concurrency 16
.venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen32b --benchmarks searchqa squad aime --concurrency 16
.venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen8b qwen32b --benchmarks spreadsheet --concurrency 3
```

Separate solver processes may run concurrently. Each run takes an exclusive
per-cell lock. To resume, repeat the same command with the same parameters.
The launched text evaluations use concurrency 16 per condition and solver;
spreadsheet evaluations use concurrency 3. These settings are recorded in each
cell's configuration and must be retained when resuming those cells.
Haiku and GPT-5.5 use concurrency 4 for text and 3 for spreadsheets.
The 32B spreadsheet jobs were subsequently queued after its text jobs because
simultaneous requests saturated its KV cache. One spreadsheet rollout timeout
and unfinished work directories were archived under
`runs/domain-baselines/recovery/20260917T210927Z/` before resumption. Completed
model successes and failures were preserved; only the infrastructure timeout
and unfinished tasks are retried, with the same frozen settings. The runner's
`--after-process` option waits for PID/command records to finish before starting.
All baselines and three evaluation replicates are selected by default. Use
`--benchmarks searchqa squad aime` for the text-only subset, or
`--conditions off-the-shelf` to evaluate external skills independently of author
generation. `--runs` before the subcommand selects an isolated output tree.

Local endpoints default to Qwen3-32B on port 8000 and Qwen3-8B on port 8001.
`P2S_QWEN32B_BASE_URL` and `P2S_QWEN8B_BASE_URL` override those locations.
Remote solvers use `P2S_AGENT_BASE_URL`/`P2S_DATA_AGENT_BASE_URL` and the existing
API-key environment variables; `P2S_HAIKU_BASE_URL` and `P2S_GPT55_BASE_URL` can
override their endpoints. Source the established environment configuration before
running `--solvers haiku gpt55`. A 401 is an infrastructure block, never a score.

Proxy jobs were paused when the user confirmed a $500 total budget on a key
that had approximately $376.94 in existing spend. The user subsequently supplied
a fresh key and authorized $1,500 total. It reported zero starting spend and no
enforced key-level limit. Haiku and GPT-5.5 were restarted from saved records
with the new credential; the stopped workers never resumed with the old key.
Completed items were retained and unfinished spreadsheet work directories were
archived before restarting, to prevent stale outputs from affecting retries.
The switch is recorded under
`runs/domain-baselines/recovery/20260918T055514Z-proxy-key-switch/`.
Local Qwen evaluations continue independently.
`scripts/proxy_budget_guard.py` polls the proxy's own spend and pauses only
matching recorded Haiku/GPT-5.5 process groups at a selected ceiling, or if the
budget lookup fails. The new $1,450 ceiling leaves $50 for pending charges. This is a
local polling guard, not an atomic proxy-side spending limit, and it cannot
control other clients sharing the key. Credentials remain in process memory.
LLM call references now include a unique session identifier so a restarted
worker's new token charges are not dropped as duplicate ledger events. This
changes accounting identifiers only; model prompts and evaluation settings
are unchanged.

On 2026-09-18, validation was corrected to distinguish fixed-budget capacity
failures from infrastructure failures. Qwen spreadsheet task `535-20` is rejected
before generation: the 32,768-token context cannot accommodate at least 24,577
input tokens plus the requested 8,192 output tokens. The original Direct and
P2S draft traces for both Qwen sizes show the identical HTTP 400 context error
and already count the task as incorrect. The new baseline summaries do likewise.
The original blanket zero-token check had unnecessarily withheld their entire
runs. The revised validator accepts only a failed, zero-turn trace matching
the record's rollout ID with the explicit context-limit error and a provably
over-limit token total. It keeps the case in the 279-task denominator and changes
no raw outcomes, scores, skills, prompts, or model budgets. Completion receipts
record the validation policy, raw-record hash, and hashes of the capacity-error
traces. Timeouts, authentication/service failures, unexplained zero-response
items, and wrong/incomplete sample sets still block completion. The monitor can
finalize previously withheld, fully computed cells under their runner lock;
this performs no model calls and also covers older live workers after they finish.

```bash
.venv/bin/python scripts/make_main_table.py --output paper/main_table.tex
.venv/bin/python scripts/make_main_table.py --format markdown --output paper/main_table.md
```

For the launched jobs, `scripts/monitor_domain_baselines.py` refreshes both
tables as verified results arrive and writes `runs/domain-baselines/progress.json`.
It watches process IDs together with their recorded commands, exits when all
recorded evaluation jobs exit, and reports an incomplete matrix with a nonzero
exit status. It does not restart failed jobs or change their configurations.
Paused jobs are reported separately from actively running jobs.

`--include-seed` retains the earlier prompt-derived-seed ablation as an additional
row. Older PS+, adapted-PS+, task-crafted, and frontier-draft results remain
separate ablations; they are not relabeled as these new domain baselines.
