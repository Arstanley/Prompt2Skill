<div align="center">

# Prompt2Skill

### Unsupervised Skill Optimization From Natural Language Instructions

**Describe a task. Build practice data. Learn a reusable skill.**

[![arXiv](https://img.shields.io/badge/arXiv-2609.38593-b31b1b)](https://arxiv.org/abs/2609.38593)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)
[![Tests](https://github.com/Arstanley/Prompt2Skill/actions/workflows/tests.yml/badge.svg)](https://github.com/Arstanley/Prompt2Skill/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Agent Skills](https://img.shields.io/badge/Agent_Skills-Claude_Code_%26_Codex-555)](#use-in-claude-code-or-codex)

[Paper](https://arxiv.org/abs/2609.38593) · [Quick start](#quick-start) · [Agent skill](#use-in-claude-code-or-codex) · [How it works](#how-it-works) · [Citation](#citation)

<img src="docs/assets/teaser.png" alt="Paper teaser comparing direct prompting with Prompt2Skill: a Data Agent acquires practice data and a Skill Agent learns reusable instructions through reflective optimization." width="100%">

</div>

Prompt2Skill turns a natural-language task description into a reusable
`SKILL.md`, tailored to a target model through execution feedback. A **Data
Agent** discovers or synthesizes practice items. A **Skill Agent** proposes
instruction edits, tests them against the incumbent, and selects the final
skill on a frozen validation set. No model weight updates or user-curated
training dataset are required.

The [paper](https://arxiv.org/abs/2609.38593) studies question answering, reading comprehension, spreadsheet
manipulation, and mathematical reasoning, reporting an average gain of
**10.8 percentage points** over direct prompting. These are paper results,
not a guarantee for new tasks; see [implementation scope](docs/paper-workflow.md).

## Quick start

The reference implementation supports objectively scored text tasks on Python
3.10+. Linux is the CI platform. Use an existing OpenAI-compatible target model
endpoint; Prompt2Skill does not start a model server or require a local GPU.

```bash
git clone https://github.com/Arstanley/Prompt2Skill.git
cd Prompt2Skill
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

p2s runs/my-skill \
  --prompt "Read a passage and answer its question with a concise answer." \
  --solver-base-url http://127.0.0.1:8000/v1 \
  --solver-model Qwen/Qwen3-8B \
  --rounds 3 --cands 3
```

Your learned instructions are saved to **`runs/my-skill/final_skill/SKILL.md`**.
The run also retains its task specification, candidate history, and token ledger.
Use `p2s --help` for options. `p2s-auto` is a compatibility alias for the same
implementation.

For a remote target, export `P2S_SOLVER_API_KEY` and pass its URL and model. To
use a separate model for authoring, set `P2S_AGENT_MODEL`, `P2S_AGENT_BASE_URL`,
and `P2S_AGENT_API_KEY`. Otherwise, the target also authors the skill. See
[configuration and run artifacts](docs/paper-workflow.md) and [`.env.example`](.env.example).

## Use in Claude Code or Codex

Prompt2Skill is also a **skill that builds skills**. The coding agent performs
data collection, target execution, reflection, and selection using its own tools.
A small standard-library helper checks data splits and computes the paper's
acceptance rule. This does not require installing the Python package above.

From a clone of this repository, install the same skill bundle into either host:

```bash
# Choose your host; --user makes the skill available across your projects.
python scripts/install_skill.py --agent claude --user
python scripts/install_skill.py --agent codex --user
```

For a project-local installation, replace `--user` with `--project /path/to/project`.
The installer refuses to overwrite an existing skill. Open a new agent session,
then invoke it:

**Claude Code**

```text
/prompt2skill Build a skill for extracting invoice fields as JSON.
Use Claude Code as the target, evaluate with an exact-field checker,
and limit refinement to 3 rounds with 2 candidates per round.
```

**Codex**

```text
Use $prompt2skill to build a skill for fixing small Python bugs.
Use Codex as the target and unit tests as the evaluator.
Limit refinement to 3 rounds with 2 candidates per round.
```

The agent needs a runnable target and a reliable verifier to measure improvement.
If either is unavailable, it returns an explicitly unevaluated draft. This
integration is **experimental**; host compatibility and offline protocol tests
do not establish benchmark performance. See [the agent guide](docs/agent-skill.md).

## How it works

<p align="center">
  <img src="docs/assets/framework.png" alt="Prompt2Skill method: task setup, Data Agent acquisition and validation, Skill Agent rollouts and reflective edits, paired acceptance, and frozen-set final selection." width="900">
</p>

1. **Define the task.** Infer the input/output contract and evaluator, then write
   a seed skill before observing acquired data or model failures.
2. **Build practice data.** Retrieve, adapt, or synthesize task-matched items;
   validate references and remove duplicates.
3. **Refine through execution.** Diagnose failures and propose reusable
   instruction changes. Test every candidate and the incumbent on the same
   fresh acceptance batch.
4. **Accept measured gains.** Require more paired wins than losses and the
   paper's acceptance statistic `z ≥ 1`; retain accepted checkpoints.
5. **Select and export.** Compare initial and accepted skills on a frozen set
   in one terminal selection stage. Export the winner as `SKILL.md`.

The frozen set is reserved for final selection, never for writing candidate
edits. The Python CLI and the native agent skill share this protocol; their
execution environments and data-acquisition schedules differ.

## Documentation

| Guide | Contents |
| --- | --- |
| [Paper workflow](docs/paper-workflow.md) | Configuration, scoring, data roles, artifacts, and scope |
| [Claude Code and Codex](docs/agent-skill.md) | Installation, target execution, evaluation, and limitations |
| [Migration and research code](docs/research.md) | Retired entry points and retained optimizer integrations |
| [Release notes](docs/release-notes.md) | Release history and validation boundaries |
| [Third-party integrations](third_party/README.md) | Upstream resources, provenance, and optional adapters |

## Development

```bash
python -m pip install -e ".[dev]" build
pytest -q
python examples/check_package.py
python -m build
```

The tests use offline fixtures; optional benchmark integrations skip when their
external data/checkouts are absent. Contributions that improve task-independent
data validation, evaluation, agent portability, or reproducibility are welcome.
Include a minimal reproducer and relevant tests with behavior changes.

```text
prompt2skill/auto.py       Paper workflow reference implementation
prompt2skill/agents/       Task setup and data acquisition
skills/prompt2skill/       Portable skill for Claude Code and Codex
scripts/install_skill.py  Host-specific installation of the shared bundle
docs/                     Usage, protocol, and migration notes
tests/                    Offline regression tests
```

Model calls use your configured provider or agent account and may incur charges.
Round/candidate limits bound refinement; the token ledger is not a provider
spending cap. Generated code and verifiers need an isolated execution environment;
a subprocess alone is not a security sandbox.

## Citation

If you use Prompt2Skill in your research, please cite our paper:

```bibtex
@misc{ni2026prompt2skill,
  title         = {Prompt2Skill: Unsupervised Skill Optimization From Natural Language Instructions},
  author        = {Bo Ni and Li Li and Ryan A. Rossi and Franck Dernoncourt and Tyler Derr},
  year          = {2026},
  eprint        = {2609.38593},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2609.38593}
}
```

## License

Original project code, documentation, and the Prompt2Skill agent skill are
licensed under [Apache-2.0](LICENSE), unless otherwise indicated.
See [NOTICE](NOTICE) for attribution and third-party licensing.

Bundled third-party files retain their own license notices. The figures are
reproduced unchanged from [the paper](https://arxiv.org/abs/2609.38593) by Bo Ni
et al., published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
