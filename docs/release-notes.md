# Framework source release

This release separates reusable framework code from the experiment workspace.
It does not include research results, benchmark answer files, execution logs,
local account settings, model caches, or the workspace's Git history.

The `p2s-auto` entrypoint packages the generic closed-loop implementation and
shared setup repair: answer-content contract, specification consistency
review, keyword fallback for empty Hub searches, bounded synthesis, explicit
undersized-batch failures, and separation of synthesis context from terminal
selection examples. These changes are task-independent. The latest SearchQA
reruns used that setup repair, but older SQuAD/AIME and specialized benchmark
runs must not be relabeled as this complete release protocol.

Portability cleanup removes the dependency on a SearchQA-specific launcher for
solver configuration, uses the active Python interpreter for dataset workers,
and includes markdown agent resources in wheels. Optimizer integrations are
optional dependencies. External seed provenance is independent of experiment
configuration. A workspace-path check uses path containment rather than a
string prefix.

The test suite and installation checks do not call paid models or validate
benchmark accuracy. Real optimization requires a configured model endpoint.

## Previous framework release validation

- Python 3.12 editable installation: 67 passed, 7 skipped.
- Python 3.10 wheel installation, tested outside the source checkout: 67 passed, 7 skipped.
- Skips cover optional SkillsBench and SpreadsheetBench integration tests whose external checkouts/data are absent.
- All three CLI help commands and the offline task-package verifier passed.
- Source distribution and wheel build successfully; wheel includes agent definitions, skill docs, and optimizer resources.
- Optional SkillOpt resource installation passed. All 44 bundled upstream files match the pinned provenance manifest.
- The staged source scan found no API-key patterns or private runtime paths/endpoints.
- Validation used no paid model calls and did not rerun benchmark experiments.

## Public interface and native skill preparation

- `p2s` now runs the automatic paper loop; `p2s-auto` is an alias. The old graph
  CLI moved to `prompt2skill.research_cli`, and `p2s-harness` is no longer an
  installed command. Historical modules and integration tests are retained.
- The README uses the paper source's first-page teaser (`framework_final.png`)
  and method figure (`framework_v2.png`). Image bytes are preserved.
- `skills/prompt2skill` adds an experimental native workflow for Claude Code and
  Codex, with standard-library split, paired-gate, selection, and export helpers.
  The agent performs data collection, target execution, and reflective editing.
- The native helper preallocates batches and does not reproduce the Python
  implementation's adaptive acquisition schedule. No live host performance or
  new benchmark results are claimed.
- The [public paper](https://arxiv.org/abs/2609.38593) is linked from the README
  and package metadata, with a BibTeX citation and figure attribution.
- Original project code, documentation, and the portable skill use Apache-2.0.
  The repository and standalone skill include LICENSE and NOTICE files. Package
  metadata declares the SPDX license and bundles the license notices. The paper
  figures retain CC BY 4.0; bundled SkillOpt resources retain their MIT license.

Validation on macOS with Python 3.12: **88 passed, 7 skipped** (optional external
benchmark integrations). The portable skill passed format validation; installer
tests exercised both host locations. CLI help, the offline package verifier,
local documentation links, source archive, and wheel checks passed. The source
archive includes the standalone skill, installer, and unmodified paper figures.
No paid model runs or live Claude Code/Codex optimization runs were performed.
