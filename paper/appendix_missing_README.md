# Missing appendix material for prompt2skill-3.pdf

This supplement fills the appendix references in the supplied 12-page draft.
It adds the framework algorithm, experimental details, and prompt templates.
The proof and NLP AutoML comparison already present in the PDF are retained
in the manuscript; they are not duplicated here. No new experiment was run.

## Include in the manuscript

Keep the new files together under `paper/`, `Sections/appendix/`, or the
project root. The shared preamble now supports pdfLaTeX as well as XeLaTeX
and LuaLaTeX. Under pdfLaTeX, listings use the document's typewriter font;
under Unicode engines they use DejaVu Sans Mono, with a Latin Modern Mono
fallback. The standalone preview uses XeLaTeX/LuaLaTeX because it sets its
own preview fonts.

```latex
% Before \begin{document}:
\input{paper/appendix_missing_preamble}

% After the existing appendix proof and NLP AutoML comparison:
\input{paper/appendix_missing}
```

The manuscript should issue `\appendix` only once. The supplement does not
reset appendix numbering. It reuses an existing `algorithm` environment if
one is already defined. Load any manuscript algorithm package before the
supplement preamble.

The supplement preamble already loads `tcolorbox` with the libraries needed
for the prompt and abstract boxes. Remove a later
`\usepackage[most]{tcolorbox}` from the manuscript; alternatively move that
line before the supplement preamble to avoid a package-option clash.
Do not escape underscores in file paths: use `iclr2025_conference`, not
`iclr2025\_conference`.

For the user's `Sections/appendix/` layout, use:

```latex
% Preamble:
\input{Sections/appendix/appendix_missing_preamble}

% After the existing proof and AutoML material:
\input{Sections/appendix/appendix_missing}
```

The wrapper recognizes this nested directory. Plain `\input{filename}`
inside a nested file does not automatically search that file's directory.

For a standalone review copy, compile `paper/appendix_missing_preview.tex`.
The checked PDF is `paper/appendix_missing_preview.pdf` (20 pages). The
preview uses a plain article layout with a 5.5-inch text width rather than
the conference template.

## Files

- `appendix_algorithm.tex`: framework pseudocode and implementation qualifications.
- `appendix_experimental_details.tex`: benchmark protocols, model settings,
  optimization budgets, baseline construction, replication, and ablations.
- `appendix_prompts.tex`: task descriptions and literal framework templates,
  with runtime substitutions and pipeline differences identified.
- `appendix_missing.tex`: includes those three sections in order.
- `appendix_missing_preamble.tex`: package dependencies and colored prompt boxes.
- `appendix_manuscript_notes.md`: corrections needed in the main paper; these
  are kept separate from the appendix prose.
- `appendix_prompts_sources.md` and `appendix_experiments_sources.md`:
  implementation evidence, source locations, and provenance qualifications.

Source notes accompany the sections. They distinguish the current code from
historical run records. The attached manuscript, rather than a potentially
newer workspace table, defines the results discussed in this supplement.

## Appendix references in the supplied draft

| Location in PDF | Reference |
|---|---|
| Page 3, framework algorithm | `Algorithm~\ref{alg:framework}` |
| Page 4, setup prompt and optional example block | `Appendix~\ref{app:prompts}` |
| Page 5, adaptation, generation, acquisition and validation prompts | `Appendix~\ref{app:prompts}` |
| Page 6, reflection prompts and authoring procedures | `Appendix~\ref{app:prompts}` |
| Page 7, task descriptions and templates | `Appendix~\ref{app:prompts}` |
| Page 7, benchmark splits and metrics | `Appendix~\ref{app:datasets}` |
| Page 6, round budgets and stopping | `Appendix~\ref{app:implementation}` |
| Page 7, baseline sources and authoring | `Appendix~\ref{app:baselines}` |
| Page 7, decoding and spreadsheet scoring exclusions | `Appendix~\ref{app:implementation}` and `Appendix~\ref{app:benchmark_metrics}` |
| Figure 3, ablation protocols | `Appendix~\ref{app:ablations}` |
| Conclusion, aggregate improvement definition | `Appendix~\ref{app:aggregation}` |
| Existing AutoML comparison, metric details | `Appendix~\ref{app:automl_scoring}` |

More specific labels for budgets, baselines, and ablations are listed in the
LaTeX source. Replace the unresolved references in the manuscript source;
adding a labeled appendix cannot fix an empty `\ref{}` key automatically.

## Existing full skill appendix

The previously prepared `qwen32b_skills_appendix.tex` contains all four
methods' actual skill texts for Qwen3-32B. It can be included separately after
loading `qwen32b_skills_preamble.tex` before `appendix_missing_preamble.tex`
in the preamble. This order avoids package-option conflicts with the older
skill-box preamble. Its 40-page preview and portable bundle
remain available under `paper/`; the new supplement does not repeat it.

## Scope of verification

The supplement was checked against local implementation and saved records.
All 39 prompt listings match the extraction checksums. All 20 labels are
unique, and the supplement's internal cross-references resolve. The preview
was compiled and representative pages were inspected for layout issues.
This is a documentation task, not a new evaluation or a change to the method.
The supplied PDF has no accompanying complete manuscript source in this
workspace, so the integration points are given above rather than applied to
the original manuscript.
