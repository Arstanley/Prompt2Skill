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

## Release validation

- Python 3.12 editable installation: 67 passed, 7 skipped.
- Python 3.10 wheel installation, tested outside the source checkout: 67 passed, 7 skipped.
- Skips cover optional SkillsBench and SpreadsheetBench integration tests whose external checkouts/data are absent.
- All three CLI help commands and the offline task-package verifier passed.
- Source distribution and wheel build successfully; wheel includes agent definitions, skill docs, and optimizer resources.
- Optional SkillOpt resource installation passed. All 44 bundled upstream files match the pinned provenance manifest.
- The staged source scan found no API-key patterns or private runtime paths/endpoints.
- Validation used no paid model calls and did not rerun benchmark experiments.
