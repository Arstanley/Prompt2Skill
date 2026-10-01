# Prompt2Skill in Claude Code and Codex

The portable bundle in [`skills/prompt2skill`](../skills/prompt2skill/SKILL.md)
teaches the host agent to perform Prompt2Skill. The host collects and validates
data, runs the selected target, proposes instruction changes, and packages the
winner. It does not merely launch `p2s`.

## Installation

Clone the repository and use Python 3.10+; the skill and installer need only the
standard library, not the research package's dependencies.

```bash
python scripts/install_skill.py --agent codex --project /path/to/project
python scripts/install_skill.py --agent claude --project /path/to/project
```

Use `--user` instead of `--project` to install for your account. The installer
copies the entire shared bundle and refuses to overwrite an existing destination.
To update, first move the installed bundle aside, then rerun the command.

| Host | Project location | User location | Invocation |
| --- | --- | --- | --- |
| Codex | `.agents/skills/prompt2skill/` | `~/.agents/skills/prompt2skill/` | `$prompt2skill` |
| Claude Code | `.claude/skills/prompt2skill/` | `~/.claude/skills/prompt2skill/` | `/prompt2skill` |

These locations follow the official [Codex skill documentation](https://learn.chatgpt.com/docs/build-skills)
and [Claude Code skill documentation](https://code.claude.com/docs/en/skills).
Open a new session after installation. The bundle's `agents/openai.yaml` provides
Codex UI metadata; the shared `SKILL.md`, references, and scripts work in both hosts.

## A useful request

```text
Use Prompt2Skill to build a skill for fixing small Python bugs.
Target: Codex, with Python and the project's test tools.
Use synthetic, self-contained bug-fix exercises with hidden unit tests.
Limit the run to 3 rounds and 2 candidates per round within my stated budget.
Save the learned skill and a report under runs/python-repair/.
```

Specify the actual target model/version and execution budget when known. Optional
examples clarify the task; a supplied skill can serve as the starting baseline.
The host must be able to execute the target in fresh contexts and grade its saved
outputs. The target may be the same host agent, the other coding agent, or a
separately configured model endpoint.

The bundle includes deterministic split, gate, selection, and export helpers.
It intentionally leaves task-specific data acquisition and evaluator construction
to the coding agent. See the bundled [protocol](../skills/prompt2skill/references/protocol.md)
and [target runner guidance](../skills/prompt2skill/references/targets.md).

## Evaluation boundaries

Keep reference answers, hidden tests, selection data, and other candidates out
of target contexts. Run paired evaluations with identical target settings and
fresh workspaces; grade in a separate process. Candidate authoring sees reflection
feedback, not the terminal selection set. Partition files are bookkeeping, not a
filesystem sandbox; the runner must enforce isolation.

The native helper preallocates acceptance batches, whereas the Python CLI can
acquire new data during refinement. Both preserve the paper's three data roles
and paired gate, but they are distinct executions of the protocol. Log sample
counts, targets, tools, and this acquisition difference in the report.

If there is no runnable target, trustworthy verifier, or sufficient data/budget,
the skill must label its output an **unevaluated draft** or an incomplete run.
It must not claim a score from imagined executions or transfer paper results to
a new host. Offline tests validate helper mechanics, not live model quality.

The exported task skill is separate from the installed Prompt2Skill meta-skill.
Keep the exact evaluated instruction body and required resources when installing
it. Changing instructions, tools, or target model calls for reevaluation.
