# Migration and retained research components

The public entry point is now `p2s WORKDIR --prompt "..."`, which runs the
paper's automatic text loop. `p2s-auto` remains an alias to that same function.

| Earlier entry point | Current status |
| --- | --- |
| `p2s-auto WORKDIR --prompt ...` | Still works; prefer `p2s` in new documentation |
| `p2s skill`, `p2s run`, `p2s analyze`, `p2s report`, `p2s eval-node` | Legacy graph interface, retained as `python -m prompt2skill.research_cli` |
| `p2s-harness` | Installed command removed; legacy module remains `python -m prompt2skill.harness.cli` |
| Text ablation flags (`--curriculum`, `--sipdo`, `--diagnose-mode`, `--difficulty-filter`) | Removed from the public CLI; experimental methods remain internal |

The graph engine, allocator, GEPA/SkillOpt/Trace2Skill operators, benchmark
adapters, and markdown harness remain in source for existing research consumers.
They are not alternative public quick starts or the protocol for claiming paper
reproduction. The harness's internal optimizer invocation explicitly uses the
research CLI, so it cannot accidentally dispatch to the new paper entry point.

Optional integrations still use `pip install -e ".[optimizers]"`; the historical
Claude Agent SDK harness extra is `.[claude]`. Neither is required to install
the portable Claude Code/Codex skill. See [third-party notes](../third_party/README.md).

No run artifacts, datasets, branches, or Git history were deleted as part of this
migration. Source and wheel packaging retain the Python modules; the portable
agent skill and installer are distributed in the repository/source archive.
