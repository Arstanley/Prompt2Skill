# Final proofread: prompt2skill-9.pdf

Reviewed the 52-page supplied PDF, including the narrative, equations, figures,
tables, and appendix framing. Page and line numbers below refer to that PDF.
Literal prompt and skill bodies are archived experimental artifacts: their
awkward wording or malformed tags should not be silently copyedited.

## Results that check out

Recomputing from the 19 displayed model–benchmark pairs in Table 1 gives:

- Mean absolute P2S gain over Direct: **10.7842 percentage points**, rounding
  to **10.8 percentage points**.
- Mean pairwise relative gain over Direct: **36.1132%**, rounding to **36.1%**.
- Mean pairwise relative gain over Off-the-shelf: **82.9867%**, rounding to
  **83.0%**.
- Per-model relative gains: Qwen3-8B **29.1%**, Qwen3-32B **26.1%**,
  Llama-3.2-1B **93.5%**, Haiku **22.0%**, GPT-5.5 **24.3%**.
- P2S has the strict highest displayed mean in **10** pairs, including all
  five SQuAD pairs and all four Qwen3-32B pairs.
- Relative to Direct, the displayed P2S means improve in **14** pairs, tie in
  **1**, and regress in **4**.

Thus, the abstract's 10.8 and the conclusion's 36.1 need not be equal: they
use different measures. The units and aggregation should be explicit.
The theorem and proof in Appendix A are internally consistent under their
stated independence and bounded-mismatch assumptions. I found no unresolved
`??`, `TODO`, `TBD`, or `FIXME` markers in the extracted PDF.

## Corrections to make before circulation

### 1. Check the SpreadsheetBench uncertainty values against completed runs

**Page 8, Table 1, lines 393–398.** The PDF now prints uncertainties that are
not all supported by the main-table run artifacts available in this workspace.

| Cell | Printed in PDF | Available mapped results | Supported reporting |
|---|---|---|---|
| Haiku Direct | 0.297 ± 0.010 | 0.2903225806, 0.3046594982 | 0.297 ± 0.010, explicitly **2 runs** |
| Haiku P2S | 0.269 ± 0.012 | 0.2688172043; r2/r3 summaries absent | **0.269, 1 run**, with no across-run SD |
| GPT-5.5 P2S | 0.263 ± 0.009 | 0.2607142857, 0.2652329749; r3 absent | **0.263 ± 0.003, 2 runs**, if reporting a two-run sample SD |

If additional completed evaluations exist elsewhere, link and recompute from
them. Otherwise remove the unsupported SD and correct the GPT SD. The Haiku
Direct r3 zero is explicitly excluded as an infrastructure failure by
`scripts/make_main_table.py`, so it should not be counted as a third valid run.

Evidence:

- `runs/sb-test-evals/test_eval/sb-direct-haiku{,-r2}.json`
- `runs/sb-test-evals/test_eval/sb-loop-haiku.json`
- `runs/sb-test-evals/test_eval/sb-loop-gpt55{,-r2}.json`
- `scripts/make_main_table.py:87` onward, including the exclusion rule.

Restore the table's explanation of **mean ± sample SD**, the number and type
of repetitions, metric definitions, and evaluation sample sizes. Fixed-skill
re-evaluations and separately optimized text skills are different kinds of
replication. The superscript **c** after Llama Direct's `0.0%` currently has
no corresponding note.

The Llama Spreadsheet caption also needs a precise distinction: completed
evaluations with zero successful tasks are **0.000**, whereas unavailable or
unscorable evaluations are **N/A**. The current wording, “was not able to
complete any ... task,” does not explain which is intended. The local main
table generator currently reports zero scores for that pair. If those zeros
are included in an absolute-gain aggregate, the mean over 20 pairs becomes
**10.245 points**, rather than 10.8 over the 19 currently reported pairs.
Relative changes from a zero baseline remain undefined and must be excluded
or handled explicitly. Do not change the headline aggregate without fixing
and documenting that reporting convention.

### 2. Reconcile Figure 1 with Table 1 and label gains in percentage points

**Page 1, Figure 1.** The teaser shows approximately `+10.5%`, `+19.7%`, and
`+10.0%` for QA, reading, and mathematics. Its caption does not specify the
model subset or aggregation, and these annotations do not match the current
table under either the five-model average or the four-model average excluding
Llama.

If the figure summarizes all five current models, the displayed table gives:

| Benchmark | Direct mean | P2S mean | Absolute gain |
|---|---:|---:|---:|
| SearchQA | 57.60% | 69.30% | **11.70 percentage points** |
| SQuAD | 54.12% | 74.60% | **20.48 percentage points** |
| AIME | 28.56% | 35.66% | **7.10 percentage points** |

If it intentionally excludes Llama, the gains are **9.625**, **18.475**, and
**8.875** points, respectively. Regenerate from the chosen current rows and
state the scope in the caption. Use `pp` or “percentage points” for absolute
score differences. Preserve the original plotting source rather than a
generatively redrawn numerical chart.

### 3. Correct the headline units and remove unsupported significance claims

**Page 1, line 24; page 2, lines 69, 74, 84.**

- `10.8%` in the abstract should be **10.8 percentage points**.
- `10.8% points, on average` should be **10.8 percentage points**; remove the
  duplicate “on average.”
- Replace “consistently outperforms” with an explicitly aggregate statement.
- Remove “never significantly regresses” unless accompanied by a specified,
  reported test supporting that claim. The table has four negative differences;
  means and SDs alone do not establish their significance or insignificance.
- Replace “statistically significant paired comparison” with **“paired
  screening criterion.”** Appendix D correctly states that the implemented
  threshold is 1, not a conventional 5% significance criterion, and that
  comparisons across candidates and rounds are not adjusted.

Suggested abstract results sentence:

```latex
Across four benchmarks and five target models, \method{} improves
performance over direct prompting by an average of \textbf{10.8
percentage points} across the 19 reported model--benchmark pairs.
```

This replacement assumes the paper retains its present 19-pair reporting
scope; see item 1 before changing that scope.

### 4. Restore the overlap-audit limitations and describe actual data access

**Pages 13–14, Appendix C; page 2, lines 98–107; page 14, lines 748–749.**
The earlier coverage-limit paragraph has disappeared from this PDF. The
remaining table caveat (“audited artifacts”) is useful but does not disclose
the material gaps in historical coverage. Restore a short paragraph:

```latex
\paragraph{Coverage limits.}
Historical acceptance batches and discovery previews are not fully
archived, and dataset revisions and item-level source identifiers
were not retained. The checks do not detect arbitrary paraphrases,
edited workbook copies, or exposure through model pretraining.
These findings therefore do not establish the absence of all
contamination.
```

The protocol also uses **target input text for overlap exclusion**:
`scripts/closedloop_qa_v2.py:214` loads target questions, and the automatic
driver accepts exclusion-question files. This is separate from using target
labels or scores for optimization, but conflicts with the absolute statement
that the system “receives no samples from the task distribution.” Describe
the setting as **no user-supplied training set**, disclose the exclusion-only
use of target inputs, and qualify the blanket claim of historical separation
on page 14. The method does acquire labeled proxy supervision.

For the same reason, **“Unsupervised” in the title is potentially misleading**.
A more precise title is:

> Prompt2Skill: Skill Optimization from Natural-Language Task Descriptions

The source audit in the workspace also covers model-extension runs beyond the
19-pair table. If its 57-directory/66-evaluation counts are restored, identify
that broader scope rather than calling them the main-table construction runs.

### 5. Restore the qualification on the matched SkillOpt comparison

**Page 9, Table 2 and lines 446–456.** The saved table source explicitly says
that this is **one run per task**, and that P2S uses a standalone tie-breaking
order **replayed post hoc on frozen validation scores**. Both disclosures
are absent from the PDF caption. Restore them; they explain the reported
SQuAD P2S value of 82.50 versus the original pilot's 81.00.

Suggested caption:

```latex
\caption{Matched-budget results (\%; one run per task).
P2S uses the standalone tie-breaking order, replayed post hoc
on frozen validation scores.}
```

The common **cap** of 7,400 adaptation solver evaluations is not necessarily
equal actual usage or equal editor cost. Do not imply either. This comparison
evaluates the combined refinement/selection procedure; it does not isolate
the statistical gate. The source `paper/p2s_vs_skillopt_ablation.tex` already
contains that qualification, but the PDF replaces it with a stronger claim.

The displayed SearchQA subtraction is 48.71 − 45.79 = **2.92** points. A gain
of **2.93** can be correct using unrounded scores; state that gains use the
unrounded values if retaining it. Do not round intermediate results merely
to force agreement.

Evidence: `paper/reviewer_skillopt.md`, `paper/p2s_vs_skillopt_table.tex`,
and `paper/p2s_vs_skillopt_ablation.tex`.

### 6. Fix the counts, authoring-model description, and contribution scope

| Location | Current wording | Correction |
|---|---|---|
| p.2, lines 83–85 | “four ... target models” | **five target models** |
| p.7, line 373 | “four baselines” | **three baselines** |
| p.2, line 75 | skills “authored by a frontier LLM” | **authored by Qwen3-32B**, matching pp.7 and 16 |
| p.2, lines 84–85 | “Extensive ablations and case studies ... isolate ... each component” | Describe the initialization/example sensitivity studies and the matched optimization comparison actually shown. |
| p.7, line 377 | both baseline skill details in Appendix F.4 | **Appendices F.3 and F.4** for the generated-baseline prompts and off-the-shelf bodies; F.4 contains only the latter. |

Suggested contribution bullet:

```latex
\item \textbf{A comprehensive empirical study.}
Across four benchmarks and five target models, \method{} improves
over direct prompting by 10.8 percentage points on average across
the 19 reported model--benchmark pairs. Initialization and
optional-example studies examine sensitivity to user inputs,
while a matched-budget comparison evaluates refinement against
SkillOpt using the same proxy data and initial skill.
```

### 7. Repair references to material that is not actually in the PDF

- **p.6, line 300:** Appendix D is cited for round budgets and stopping criteria,
  but it contains only paired acceptance. E.2 provides batch sizes, not maximum
  rounds, proposal counts, or stopping rules. Restore those settings and point
  to their actual location. Code defaults are not automatically the settings
  of every reported launch; use the archived launch configurations.
- **p.3, lines 160–161; p.17, lines 864–877 and 880–881:** the text promises the
  optional-example block, spreadsheet prompts, and diagnosis/rephrasing
  templates. F.2 currently contains only the generic automatic text prompts
  and direct reflection. Add the missing actually used templates or narrow
  the coverage claims. SearchQA's specialized diagnosis/rewrite and the
  spreadsheet data/reflector instructions matter for reproducibility.
- **p.17, line 881:** “as specified below” has no corresponding optional-example
  injection specification below it.
- **p.2, line 107:** define `\mathcal G` and `B` when introducing the procedure;
  introduce the retrieval resources `\mathcal R` there as well.

The local `paper/appendix_prompts.tex` and
`paper/appendix_experimental_details.tex` contain fuller source-grounded
material that can be selectively restored without changing the literal
skill artifacts.

### 8. Distinguish the evaluated task drivers from the generic framework

**Pages 3–4, task setup/retrieval; Appendix F.** The paper currently reads as
though all evaluated runs jointly generate a specification/seed and discover
their sources through the same generic procedure. In the recorded runs:

- SQuAD and AIME use the automatic text driver.
- SearchQA has a fixed Jeopardy seed and source bank and separate
  task-specific reflection templates.
- Spreadsheet runs use a specialized driver; some reported Qwen results use
  data-informed drafts, as the skill appendix itself acknowledges.

Add a concise implementation qualification and include the actual prompts.
Do not relabel historical runs as a later shared-prompt implementation.
Evidence: `paper/prompt_consistency_audit.md`,
`scripts/closedloop_qa_v2.py:44`, and the artifact provenance in Appendix F.5.

### 9. Keep the final-selection guarantee conditional

**p.3, Figure 2 caption; pp.11–12, Appendix A.** The bound is correct under
the assumptions stated. A frozen set and a single scoring stage alone do
not prove the required independence. The automatic driver's synthesis
fallback at `scripts/closedloop_auto.py:743` can use frozen items as examples
when its reflection pool is empty. This is a possible implementation path,
not evidence that the reported main runs actually executed it.

Check which runs, if any, activate that fallback before asserting that frozen
contents are never consulted during construction. “Evaluated in a single
terminal selection stage” is more precise than “consulted exactly once.”
Retain the theorem's explicit independence assumption and avoid presenting
the bound as an empirical guarantee that P2S always improves on Direct.

### 10. Complete metric and exploratory-experiment reporting

- **SearchQA, p.14, lines 751–755:** the paragraph ends after normalization
  and omits the pass criterion. The implementation accepts any normalized
  reference contained in the prediction (`g == got or g in got` in
  `scripts/test_eval_qa_qonly.py:103` onward). Add this rule and consistently
  call the score **question-only containment accuracy** or explicitly
  defined **containment EM**, including Table 2. It is not strict equality.
- **SpreadsheetBench, p.15, lines 773–776:** add the success criterion
  (comparison of the edited workbook against the reference at specified
  answer locations) and the scorable denominator. Current mapped runs have
  279 or 280 scored tasks; saying only “280 test tasks” omits that difference.
- **Figure 3, p.9, lines 442–444:** keep the disclosure that zero-example P2S
  values are substituted main-table means. Also state that their acquisition
  and optimization settings differ. Those points are references, not matched
  zero-example controls. The direct zero-example condition uses the original
  task description, which also explains why it is not the main-table Direct
  baseline; the protocol should identify that prompt difference.
- **Appendix B, pp.12–13:** use **Qwen3-32B** consistently, identify the actual
  fixed-backbone **LoRA** variant, specify **corpus ChrF++**, and say P2S/P2M
  bars average three adaptation seeds. Both methods receive the same
  demonstrations and shared synthetic pool in the saved protocol. The figure
  shows near-equal MCoNaLa scores but P2S lower on Temporal (76.12 vs 81.71),
  so “a strong alternative” is stronger than this exploratory comparison
  establishes. The fuller, current source is
  `paper/automl_matched_backbone.tex`.

## Copyediting and presentation fixes

| PDF location | Current text | Suggested replacement |
|---|---|---|
| p.1, line 11 | “performance on specialized domains” | “performance in specialized domains” or “performance on specialized tasks” |
| p.1, line 17 | “Recent works have explored” | “Recent work has explored” |
| p.1, line 20 | “from natural-language task description alone” | “from a natural-language task description alone” |
| pp.1–2 | “Large Language Models”; “markdown” | Use ordinary prose **large language models** and **Markdown** consistently. |
| p.2, lines 58–60 | “limiting a more realistic setting where a user who has only...” | “limiting their applicability when a user has only a task description and perhaps a few examples.” |
| p.2, line 60 | “wikipedia”; closing-style opening quotation mark | **Wikipedia**; use LaTeX opening quotes ``. |
| p.2, line 77 | “skill authorization” | **skill authoring** |
| p.2, line 77 | “In summary, our contributions can be summarized as follows” | “Our contributions are as follows.” |
| p.3, lines 148–149 | “infer the task requirements from d, when available, to clarify...” | “infer the task requirements from $d$ and use $\mathcal E$, when available, to clarify the intended input and output format.” |
| p.3, lines 156–157 | “required output format where the skill agent can optimize from” | “required output format, providing the starting point for Skill Agent refinement.” |
| p.4, lines 164–168 | “data agent”; “requirement inferred from the requests”; “more details” | **Data Agent**; “requirements inferred from the request”; “more detail.” |
| p.4, lines 191–193 | “if the user requests about a task on Wikipedia based question answering...” | “For Wikipedia-based question answering, retrieved articles must be converted into passages, questions, and reference answers.” |
| p.5, line 266 | “Given the items pool P, The Skill Agent ... edits, and” | “Given the item pool $\mathcal P$, the Skill Agent ... edits and” |
| p.6, heading | “Rollouts and Executions” | “Rollout Execution” or “Rollouts” |
| p.7, heading | “Experiment” | **Experiments** |
| p.7, line 377 | “baselines details” | **baseline details** |
| p.9, line 446 | “Comparing to Skill Optimization” | **Comparison with SkillOpt.** |
| p.9, lines 454–456 | repeated “support ... optimization procedure ... showing ... optimization procedure” | State the numerical gains once, then identify the comparison's scope and limitation. |
| p.12, heading | “Application on NLP AutoML” | **Application to NLP AutoML** |
| p.13, lines 660–661 | “alternative to NLP autoML tasks” | “alternative approach to NLP task specialization”; capitalize **AutoML**. |
| p.13, lines 667–669 | “hacking the metrics by retrieving the exact data...” | “A potential concern is overlap between automatically acquired proxy data and held-out test examples.” |
| p.13, line 669 | “audit the retrieved data source across datasets” | “audit the archived proxy data across tasks.” |
| p.16, line 826 | “three domains are factual question answering and reading comprehension...” | “three domain groups are (i) factual QA and reading comprehension, (ii) mathematical reasoning, and (iii) spreadsheet manipulation.” |

### Equation-reference formatting

The rendered PDF literally says **“Eq. equation 1”**, **“Eq. equation 20”**,
**“Eq. equation 17”**, and **“Eq. equation 14”** at p.2 line 102, p.7 line 336,
p.12 lines 628–629, and p.14 line 708. This is a source macro-formatting issue,
not a missing label. Check whether `math_commands.tex` redefines `\eqref`.
A safe local form is:

```latex
Eq.~(\ref{eq:acceptance_statistic})
```

Alternatively restore the usual amsmath `\eqref` behavior and then use
`Eq.~\eqref{...}` consistently. Equation numbers themselves resolve.

### Figure and bibliography polish

- Figure 1's small chart labels and Figure 2's internal text are difficult
  to read at manuscript size. Use vector exports or larger diagram text.
- Figure 2 visually assigns specification/seed creation to **Task Setup**;
  its caption should follow that naming instead of attributing everything
  to the Data Agent. The seed also participates in source/item validation
  in Eqs. (7)–(8); a dotted dependency arrow or caption note would make the
  diagram agree with that implementation detail.
- The teaser's document/question-mark thought bubble does not explicitly
  say the missing resource is an optimization dataset. If retaining that
  motivation, label the initial resources “No user-supplied training set.”
- Protect capitalization in BibTeX titles with braces: **GEPA, SearchQA,
  SQuAD, AutoML, MLZero, AIDE, SkillOpt, Trace2Skill, Prompt2Model, AIME**.
- Every page still says **ICLR 2025**, although the paper cites 2026 work.
  Update the submission template/year to the intended venue.
- The code URL uses `/status/Prompt2Skill-714F`. Verify that it opens the
  intended anonymous repository for a logged-out reviewer. The browser tool
  could not access that URL, so I have not verified its availability or
  inferred that it is broken.

## AI-use disclosure: wording and scope

**Page 10, lines 488–497.** Correct `brainstroming` → `brainstorming`,
`research idea` → `research ideas`, and the nonparallel verb forms:
`formulate` → `formulating`, `draft` → `drafting`, `create` → `creating`,
`summarize` → `summarizing`.

More substantively, the statement that AI was not used to “provide feedback
on methodology” does not match the methodological and theorem/proof
discussion in this task. Replace broad negative claims with an accurate
description of the assistance actually used. A concise candidate is:

```latex
We used generative AI tools to assist with brainstorming research
ideas, implementing and reviewing code, discussing methodological
choices, developing the theoretical argument, drafting and editing
the manuscript, reviewing related work, and creating or modifying
figures. The authors reviewed the AI-assisted materials and take
responsibility for the final text, claims, code, and experimental
results.
```

Keep any additional venue-required disclosures, and only retain statements
about reviews or verification that the authors actually performed.

## Review boundaries

No new model experiments were run and no results were changed. This review
uses the submitted PDF, current saved result summaries, the actual acceptance
and scoring code, and the archived protocol/audit documents named above.
The full source of this exact PDF is not in the workspace, so the PDF itself
has not been edited. External citation contents and the anonymous repository
were not independently verified in this pass.
