# Prompt2Skill

Prompt2Skill builds a reusable `SKILL.md` from a natural-language task request.
It discovers or generates practice data, evaluates a target model, proposes
instruction changes, and selects a skill using held-out validation examples.
A separate author model can write the skill while the target model performs
rollouts and determines whether an edit is accepted.

## Install

Python 3.10+ on Linux is supported. Start in a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
p2s-auto --help
pytest -q
```

The automatic text workflow does not require a GPU in this process. Point it
at an existing OpenAI-compatible model server, such as a separately running
vLLM server. Remote endpoints work through the same interface.

## Build a text skill

```bash
p2s-auto runs/my-skill \
  --prompt "Answer short factual questions with a concise answer." \
  --solver-base-url http://127.0.0.1:8000/v1 \
  --solver-model Qwen/Qwen3-8B \
  --rounds 3 --cands 3
```

The output is `runs/my-skill/final_skill/SKILL.md`. The directory also contains
setup decisions, optimization state, candidate skills, and token accounting.
Repeat the command with the same arguments to resume. Use a new directory
when changing the task or initialization.

To use a separate author, export `P2S_AGENT_MODEL`, `P2S_AGENT_BASE_URL`, and
`P2S_AGENT_API_KEY`. For a remote solver, set `P2S_SOLVER_API_KEY` and pass its
URL and model via the solver flags. Credentials stay in environment variables;
`.env.example` lists the available settings and is not loaded automatically.
The author defaults to the solver when no separate author is configured.

To initialize from an existing skill, add `--seed-skill path/to/SKILL.md`.
Its bytes are archived and checked on resume; the original seed remains a
candidate during final selection.

## How the text workflow works

1. Derive a task specification and seed from the request, then review their
   consistency against a shared answer-format contract.
2. Search public Hugging Face datasets, broaden empty descriptive queries to
   keywords, and validate schema, task compatibility, and answerability.
3. Bootstrap 400 practice items, reserving 150 for final skill selection. If
   retrieval fails, use bounded generation and solver-side probe validation.
4. Reflect on failures, evaluate candidate edits on fresh acceptance examples,
   and accept an edit only when its paired improvement clears the gate.
5. Stop after the round limit or three rounds without an accepted edit; select
   the final skill on the reserved examples.

Framework instruction templates are shared across tasks. Generated task
specifications and learned skills are expected to differ by task. The text
workflow supports exact short-answer, numeric, and containment scoring; it is
not a general semantic grader for arbitrary long-form outputs. Its current
normalization is primarily suited to English and numeric answers.

`--exclude-datasets` and `--exclude-questions` allow an evaluation harness to
exclude known held-out sources and questions during construction. No
benchmark datasets or benchmark-specific prompting scripts are included in
this release. Historical paper experiments may use older protocols; see
[the release notes](docs/release-notes.md).

## Graph optimizers and agent harness

The repository also includes the graph engine, task-package data agent,
markdown agent harness, and GEPA, SkillOpt, and Trace2Skill integrations:

```bash
python -m pip install -e ".[optimizers]"
p2s --help
p2s-harness --help
p2s --llm-base-url http://127.0.0.1:8000/v1 --llm-model Qwen/Qwen3-8B \
  skill --prompt "Answer short factual questions." --out runs/graph-skill \
  --n-items 200 --budget 400 --max-steps 10
```

This `p2s skill` command uses the task-package/graph workflow; `p2s-auto` uses
the shared text loop described above. They are separate research workflows,
not interchangeable experiment protocols. External integrations and dataset
setup are described in [third_party/README.md](third_party/README.md).
Use `p2s analyze RUN_DIR` to inspect graph runs.

The offline example in `examples/tiny_qa/` illustrates a task package without
requiring network access. Run `python examples/check_package.py` to check its
verifier and disjoint splits.

## Runtime and costs

Model calls can incur provider charges. Round/candidate limits bound the text
loop; graph runs additionally support rollout limits. The token ledger records
usage, but OpenAI-compatible calls are currently recorded with zero dollar
cost: a configured dollar budget is not a reliable provider spending cap.
Set spending limits at your provider when using paid APIs.

Data agents and file-mode verifiers can execute generated Python and shell
commands. Subprocesses are not an OS security sandbox. Run these workflows in
an isolated container or machine with only the files and credentials required
for the task.

## Repository layout

- `prompt2skill/auto.py`: shared automatic text workflow.
- `prompt2skill/agents/`: task setup, data retrieval, and data-agent tools.
- `prompt2skill/engine.py`, `graph/`, `policy/`, `operators/`: graph optimization.
- `prompt2skill/harness/`: packaged agent definitions and optimizer skill docs.
- `prompt2skill/bench/`, `rollout/`: benchmark and execution adapters.
- `tests/`: offline regression tests; optional external integrations skip when absent.

Experiment outputs, API keys, datasets, model weights, and machine-specific
launchers are excluded from this source release.
