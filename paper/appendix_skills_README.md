# Prompt appendix with complete skills

`appendix_prompts_with_skills.tex` preserves the supplied prompt appendix and
appends two subsections:

- `app:off_the_shelf_skills`: three complete prepared baseline skills, shared
  across target models. SearchQA and SQuAD share the same QA skill.
- `app:final_skills`: 19 final selected P2S skills, one per reported model/task
  pair, consistently using the first completed run. Llama-3.2-1B has no
  SpreadsheetBench entry in the main table.

The P2S listings cover Qwen3-8B, Qwen3-32B, Llama-3.2-1B, Claude Haiku 4.5,
and GPT-5.5. Task-specific labels are `app:final_skills_searchqa`,
`app:final_skills_squad`, `app:final_skills_aime`, and
`app:final_skills_spreadsheet`.

## Manuscript integration

Use **XeLaTeX or LuaLaTeX** for these full skill listings: their original text
includes Unicode mathematical symbols and emoji. The supplied preview was
compiled with Tectonic's XeTeX engine. DejaVu Sans Mono must be installed.
The bundled `fonts/P2SSkillSymbols.otf` supplies
two extra symbols; retain its license and attribution files.

Copy the `.tex` files and `fonts/` into `Sections/appendix/`. In the manuscript
preamble, load these files **once**, before `\begin{document}`:

```latex
% If you use \usepackage[most]{tcolorbox}, put it before these inputs.
\input{Sections/appendix/appendix_missing_preamble}
\input{Sections/appendix/appendix_skills_preamble}
```

If the first input is already present, add only the second. Do not load
`tcolorbox` again with new package options afterward.

Replace the existing input for the supplied prompt appendix with:

```latex
\input{Sections/appendix/appendix_prompts_with_skills}
```

Alternatively, keep your current prompt appendix and append the two new
subsections with:

```latex
\input{Sections/appendix/appendix_skill_artifacts}
```

Use **one** of these two approaches; the combined file already includes the
new subsections. Do not add another `\appendix` command inside either file.

Example references in the main paper:

```latex
The complete off-the-shelf skills are provided in
Appendix~\ref{app:off_the_shelf_skills}; final selected P2S skills for
all reported model--task pairs appear in Appendix~\ref{app:final_skills}.
```

## Fidelity and provenance

The boxes reproduce saved evaluation instruction bodies, including inlined
references and answer adapters. YAML packaging metadata is omitted according
to the skill loaders; line endings and terminal blank lines are normalized.
No instruction text is rewritten, corrected, or abbreviated. A final selected
artifact can be an initial seed or draft; it need not be a refined candidate.
The first-run convention is independent of test scores.

`appendix_skill_artifacts_sources.json` records exact bodies, source paths,
SHA-256 hashes, evaluation labels, extraction rules, and verification evidence.
Llama artifacts have matching optimization and evaluation hash receipts.
The historical Qwen and commercial text-result summaries did not save skill
hashes; their mappings rely on archived launchers, result labels, and saved
final exports. Spreadsheet artifacts additionally have archived body or
previously audited source evidence. The manifest retains these limitations.

The spreadsheet baseline's MIT license is reproduced in the LaTeX. The skill
sources are externally published artifacts; human authorship is not assumed.

The existing prompt section is preserved verbatim from the supplied attachment.
Its coverage and wording have not been expanded beyond the requested skills.

## Rebuild

In the repository, run:

```sh
python scripts/make_all_model_skills_appendix.py
```

The exporter checks stored body hashes and renders from the saved manifest;
it does not run a model or query evaluation services. The manifest and exporter
are included in this package. The preview driver can be compiled from the
directory containing the `.tex` files with XeLaTeX or LuaLaTeX.
