# Appendix integration and manuscript corrections

Audit date: 2026-09-24. The supplied PDF is `prompt2skill-3.pdf` (12 pages).
These are editorial notes, not text to include verbatim in the paper. The
new appendix files document the implementation; they cannot repair
contradictory statements that remain in the main text.

**Cross-task prompt consistency:** the user identified this as a substantive
method issue on September 24. SearchQA and spreadsheet paths use distinct
handwritten framework instructions; SQuAD/AIME share the automatic text
templates. The existing results cannot be described as using one unchanged
set of framework prompts across all tasks. See `prompt_consistency_audit.md`
for evidence, result implications, and the proposed correction. Updating the
appendix wording alone does not correct the experiments.

## Missing cross-references and promised material

- PDF p.3: `Algorithm??` should resolve to `alg:framework` in the new
  `appendix_algorithm.tex` (`app:algorithm`).
- PDF p.4: the task-setup schema, prompt, and optional-example block need
  `app:prompts`.
- PDF p.5: adaptation/generation and validation prompts need `app:prompts`.
- PDF p.6: reflection prompts and authoring procedures need `app:prompts`;
  remove the visible `TODO`. Round budgets and stopping need the experiment
  settings appendix and `app:algorithm`.
- PDF p.7: exact task descriptions and templates need `app:prompts`;
  benchmark splits, metrics, execution settings, and spreadsheet exclusions
  need `app:datasets` (or the final chosen setup label). Baseline sources and
  preparation also need an explicit appendix reference.
- PDF pp.11–12: preserve the existing A.1 proof and A.2 exploratory AutoML
  section. Remove `You may include other additional sections here.`
- The already generated Qwen3-32B skill appendix is additional reproducibility
  material and can follow the missing prompt/setup/algorithm appendices.

## Main-text corrections that an appendix cannot substitute for

1. **Significance claim (p.2).** Replace “statistically significant paired
   comparison” with “paired screening criterion” or the already used
   “statistical screening.” The actual threshold is `z >= 1.0` and `w > l`;
   no multiple-comparison correction is applied. See
   `scripts/closedloop_auto.py:888–903`,
   `scripts/closedloop_qa_v2.py:378–385`, and
   `scripts/closedloop_sb.py:357–373`.

2. **Frozen-set independence (p.3 figure caption; p.11 theorem framing).**
   “Consulted exactly once” should mean a single terminal *scoring stage*,
   not one model call or a blanket claim that the contents are inaccessible.
   `scripts/closedloop_auto.py:743–751` uses frozen inputs and references as
   synthesis context when the stored reflection pool is empty. This can
   affect later candidates and violates the theorem's independence
   assumption for those runs. The new algorithm appendix discloses the
   exception. Keep the theorem conditional; do not present its bound as an
   empirically certified guarantee for every implementation path. Even
   without this fallback, deterministic shuffling of acquired records is
   not by itself evidence of i.i.d. sampling from a fixed proxy distribution.

3. **Different initialization paths (pp.3–4).** Jointly deriving the task
   specification and seed describes the automatic text driver
   (`scripts/closedloop_auto.py:243–274`). SearchQA instead has a fixed prompt,
   seed, and source bank (`scripts/closedloop_qa_v2.py:44–47`); spreadsheets
   start from a preexisting data-informed draft
   (`scripts/closedloop_sb.py:155–160`) and derive their specification
   separately (`scripts/closedloop_sb.py:186–190`). The appendix explains
   these task-specific instantiations. Avoid saying that every evaluated
   run independently executes the joint setup operator.

4. **Seed-to-data dependency (figure).** The automatic text driver uses the
   seed to screen candidate sources (`scripts/closedloop_auto.py:350–360`)
   and synthesized items (`scripts/closedloop_auto.py:800–809`). A diagram
   with the seed connected only to the Skill Agent omits this validation
   dependency. A dotted arrow to validation, or a caption qualification,
   would match the implementation.

5. **Results and model counts (pp.1–2).** The abstract's 13.6%, the
   introduction's 13.6 percentage points, and the contribution bullet's
   11.9 points and four models conflict with the current five-model main
   table and conclusion. Use one clearly defined aggregate consistently.
   Also replace “consistently outperforms” and “never significantly
   regresses”: the main table contains individual regressions, and no
   formal test supporting the latter statement is supplied.

6. **Baseline count (p.7).** Three baselines are listed: Direct,
   Off-the-shelf, and LLM-generated. Change “four baselines” to “three.”
   Qwen3-32B authors the fixed LLM-generated skills; the introduction's
   “frontier LLM” wording should be aligned with that actual author.
   Do not add “human-authored” to Off-the-shelf unless its authorship is
   separately verified.

7. **Baseline isolation and ablations (pp.2,7–9).** The main comparison
   varies acquisition, authoring, and optimization together. Claims that
   the experiment “isolates the contribution of each component” are
   stronger than the shown initialization/example sensitivity studies.
   The example figure already discloses that the matched zero-example
   optimization runs failed during acquisition and substitutes main-table
   averages. Keep that limitation visible and avoid interpreting these
   substituted points as a controlled zero/one/four-example trajectory.

8. **Target-input access (p.3 problem definition; p.7 protocol).** Test
   labels and test scores are not used to optimize skills, but acquisition
   filters inspect target question text for overlap exclusion.
   `scripts/closedloop_qa_v2.py:214–242` loads SearchQA test-question text;
   `scripts/closedloop_auto.py:975–984` parses the supplied exclusion
   questions. Do not interpret “withheld” as complete inaccessibility of
   every target input. The setup appendix should state this restricted use.

9. **Final selection entries (p.6 Eq.15; pp.11–12 theorem).** Selection
   dictionaries contain the final incumbent and accepted-round entries,
   which may have identical text. Each entry is evaluated separately
   (`scripts/closedloop_auto.py:924–948`,
   `scripts/closedloop_qa_v2.py:423–432`,
   `scripts/closedloop_sb.py:394–404`). Under stochastic inference, identical
   bodies can receive different measured scores. For a literal guarantee
   about these repeated evaluations, index the candidates by evaluated
   entries and let K count those entries, or require shared scores for
   identical text. The union-bound argument extends directly to indexed
   entries. This is separate from the frozen-content independence issue.

10. **Production placeholders (pp.1,10–11).** Remove inline editorial
    comments in the abstract, replace the example repository URL, remove
    the acknowledgment template, and update the ICLR 2025 review header
    if it is not the intended submission template. The paper cites work
    from 2026.

## Sources for algorithm defaults and qualifications

- Ordinary automatic text loop: `scripts/closedloop_auto.py:872–914`.
  Bootstrap 400, selection 150, reflection growth 150, acceptance 120;
  default 5 rounds and 5 candidates at lines 964–965; three-rejection
  early stopping at lines 997–1012.
- SearchQA loop: `scripts/closedloop_qa_v2.py:354–416`.
  Same ordinary bootstrap/selection/growth/acceptance targets, default
  6 rounds and 6 candidates at lines 444–445; flags can override growth
  and acceptance counts at lines 462–465; three-rejection early stopping
  at lines 477–484.
- Spreadsheet loop: `scripts/closedloop_sb.py:318–405`.
  Initial generation target 22, selection target 12, new reflection target
  8, acceptance target 10. Failure memory stores up to 24 instructions.
  Acceptance items enter the nonselection pool afterward. Default 3 rounds
  and 3 candidates at lines 416–417; no rejection-based early stopping in
  the main loop at lines 429–431. Generation can yield fewer or more than
  its requested count because it operates in sessions; the implementation
  requests 8 items per session and caps the stored session index at 80
  (`scripts/closedloop_sb.py:198–219`).
- These are **driver defaults, not a reconstructed table of all reported
  experiment launches**. For example, `scripts/launch_matrix_rgpt.sh`
  contains task/model-specific budgets; runs and resumed campaigns can
  override defaults. The main experiment audit must identify the applicable
  launch or receipt for every reported budget.
- Text duplicate keys and lack of permanent acceptance registry:
  `scripts/closedloop_auto.py:485–530`,
  `scripts/closedloop_qa_v2.py:225–244`. Advancing cursors reduces reuse of
  source rows but does not prove semantic uniqueness or independence.
- The automatic text empty-validation fallback is
  `scripts/closedloop_auto.py:928–940`; the SearchQA driver lacks an
  equivalent guard. Do not describe that fallback as universal.

## Build dependencies

`appendix_algorithm.tex` uses `amsmath`, `amssymb`, `booktabs`, and a float
environment named `algorithm`; its body uses ordinary `enumerate` and does
not require `algorithmicx` or `algpseudocode`. If the paper does not already
load an algorithm package, the common preamble can use:

```latex
\usepackage{float}
\newfloat{algorithm}{tbp}{loa}
\floatname{algorithm}{Algorithm}
```

Do not define a second `algorithm` environment if one already exists.
