# Optional integrations

The public paper workflow and portable agent skill work without these checkouts.
These integrations belong to the retained research components described in
[the migration guide](../docs/research.md). No benchmark datasets
or model weights are included in this release.

## GEPA and SkillOpt

Install `python -m pip install -e ".[optimizers]"` for the graph integrations.
GEPA is pinned to 0.1.4 and SkillOpt to 0.2.0.

SkillOpt 0.2.0 omits some markdown files from its wheel. The required resources
are included in `prompt2skill/resources/skillopt/`, copied from the upstream
[v0.2.0 tree](https://github.com/microsoft/SkillOpt/tree/e4ea6a6771e797ef820cdd8bfea64c57e0481065).
`UPSTREAM.json` records source paths and SHA-256 hashes; `LICENSE.md` preserves
the upstream MIT license. The integration copies missing resources into the
installed SkillOpt package, so use a writable virtual environment.

## Trace2Skill

For the Trace2Skill operator or spreadsheet executor, clone the upstream
repository into this source checkout:

```bash
git clone https://github.com/Qwen-Applications/Trace2Skill third_party/Trace2Skill
git -C third_party/Trace2Skill checkout c65e2f43eb4c58cdacd15f2a9eb5531ec32afc86
```

Install its dependencies and prepare SpreadsheetBench data according to its
README. Run the integrations from an editable Prompt2Skill installation.
The upstream source and datasets retain their own licenses.

## SkillsBench and benchmark adapters

The adapter accepts a local SkillsBench root. Obtain the upstream repository
from https://github.com/benchflow-ai/skillsbench and follow its setup
instructions. Benchmark execution can require Docker and benchmark-specific
assets. SearchQA and LiveMath adapters likewise require separately
materialized train/validation/test splits; set `benchmark.root` explicitly.
The tests skip external datasets that are not present.
