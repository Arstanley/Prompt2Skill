# Qwen3-32B skill appendix

The appendix contains all four main-table conditions for SearchQA, SQuAD,
AIME, and SpreadsheetBench in colored, page-breaking `tcolorbox` boxes.
All three P2S text runs are included. Fixed baseline skills and the fixed
spreadsheet P2S skill are shown once per dataset. The shared spreadsheet
execution template is included separately, giving 23 boxes in total.

## Include in a paper

Keep the `paper/` directory structure, including `paper/fonts/`.
Use **XeLaTeX or LuaLaTeX**, with the DejaVu Sans Mono font installed.

```latex
% Before \begin{document}:
\input{paper/qwen32b_skills_preamble}

% In the appendix, after your document's \appendix command:
\input{paper/qwen32b_skills_appendix}
```

The preamble loads `fontspec`, `tcolorbox` (`breakable`, `skins`), and `fvextra`.
It defines a dedicated listing font without changing the manuscript's main
font. `paper/fonts/P2SSkillSymbols.otf` supplies two additional Unicode symbols;
its license and provenance are included beside it.

For a standalone document, compile `paper/qwen32b_skills_preview.tex`. The
checked PDF is `paper/qwen32b_skills_preview.pdf`. All skill text is embedded
in the LaTeX section; no model checkpoints, run directories, external text
files, shell escape, or model calls are needed to compile it.

## Fidelity and provenance

- Instruction text is copied without editorial corrections, including original
  Markdown, code examples, answer tags, full bundled references, and answer-format
  adapters. YAML packaging metadata is removed as in the actual loaders.
- Line endings and terminal blank lines are normalized for verbatim display.
- AIME Direct uses its actual evaluation override, not the evaluator's default.
- Spreadsheet Direct has an empty additional skill body; the common agent
  system prompt still applies.
- The spreadsheet P2S main-table artifact is the data-informed draft. Its
  first-run source has different YAML metadata but an identical effective body.
- `qwen32b_skills_sources.json` records source paths, evaluation labels, source
  and body checksums, and the basis for mapping each artifact to the table.
  Historical SearchQA P2S result summaries do not contain immutable skill
  hashes; those mappings use matching run labels and saved workspace states.

The source manifest is not a new evaluation or a change to any experiment.
To regenerate from this repository's saved artifacts:

```sh
python scripts/make_qwen32b_skills_appendix.py
```
