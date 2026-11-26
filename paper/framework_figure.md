# Prompt2Skill framework figure

![Horizontal Prompt2Skill framework](../figures/prompt2skill_framework.png)

- [Vector PDF for LaTeX](../figures/prompt2skill_framework.pdf)
- [Editable SVG](../figures/prompt2skill_framework.svg)
- [LaTeX figure and caption](framework_figure.tex)
- [Generator](../scripts/plot_framework.py)

The figure is horizontal (approximately 3.48:1), with a white background and
vector shapes. PDF embeds fonts; SVG preserves editable text. Regenerate with:

```bash
python scripts/plot_framework.py
```

Use the PDF at the full manuscript text width. The LaTeX snippet assumes
compilation from the repository root; use `../figures/` if compiling from
`paper/`. The default PNG is a high-resolution preview, not required by LaTeX.

This diagram follows the closed-loop system in the current paper experiments:
`scripts/closedloop_auto.py`, `scripts/closedloop_qa_v2.py`,
`scripts/closedloop_sb.py`, and `scripts/paper_ablations.py`. It does not depict
the earlier graph-search engine. The proposal block covers both direct
reflector rewriting and diagnosis followed by target-solver rephrasing.

Here, *initial skills* covers the task-derived seed and other eligible initial
fallbacks (the prompt, a data-informed draft, or the external seed, depending
on the experiment). `w` and `l` count paired candidate-only and incumbent-only
successes. The implemented statistic is
`z = (abs(w - l) - 1) / sqrt(w + l)` when `w + l > 0`, and zero otherwise;
the main loop uses `kappa = 1`. The figure labels this an acceptance threshold,
without claiming a significance level or guaranteed improvement on test data.
The dashed path denotes data withheld from iterative refinement and used for
terminal selection. Target-benchmark evaluation happens after export and is
not part of this optimization loop.
