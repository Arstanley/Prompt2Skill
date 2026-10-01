# Running a target model or coding agent

The authoring agent and target are different roles even when they use the same
model. Use a fresh target context per item and candidate. Do not solve an item in
the authoring conversation and count that as a target rollout.

## Available execution tools

Prefer an existing target runner the user has configured. Otherwise inspect
installed tools and their help before choosing a runner. A Codex host can optimize
a Claude Code target, and a Claude Code host can optimize a Codex target, if the
requested target runtime and authentication are available. Do not switch targets
just because a different runner is easier to access.

Both CLIs offer noninteractive execution. Typical text-only invocations are:

```bash
codex exec --ephemeral --skip-git-repo-check --sandbox read-only \
  --output-last-message response.txt - < request.txt
claude -p --output-format text --tools "" < request.txt > response.txt
```

Check `codex exec --help` or `claude --help` for the installed version. These
examples illustrate a fresh invocation, not a complete task runner. Select and
record the exact target model and relevant settings. Each invocation must run
from a new isolated directory with only its input and candidate instructions.
Compose `request.txt` from the fixed task contract, candidate instruction body,
and item input; omit reference answers and other candidates. Do not invoke
Prompt2Skill recursively inside the target session.

For coding or artifact tasks, allow only the tools and writable files required by
the task using the runtime's normal permission controls. Do not disable approval
or sandbox controls globally. Project instructions, globally installed skills,
MCP tools, and user configuration can affect target behavior; use a controlled
profile where supported and document anything inherited. A separate working
directory alone does not restrict filesystem access.

Run subprocesses with an argument list and stdin/file input, a timeout, captured
output, and checked return codes. Avoid constructing shell commands from dataset
text. Keep raw stdout, stderr, model/configuration identifiers, and the evaluated
candidate hash. Distinguish a tool crash or timeout from an ordinary wrong answer.
Stop to repair infrastructure failures before comparing candidates. Limit retries
and apply the same retry policy across the paired evaluations.

An API endpoint is also a valid target when explicitly selected. Its model calls
must have fresh histories and the same tool/decoding configuration across paired
runs. A coding-agent login does not imply API endpoint credentials are available.

## Grading

Write a deterministic evaluator suited to the contract and calibrate it before
optimization. Grade in a separate process that can see reference answers and
saved responses; the target must not see those references. Use executable checks
for code/artifacts and a fixed normalization policy for exact answers. A subjective
LLM judgment needs a separately specified, calibrated evaluation protocol and must
be reported as such; do not fabricate a boolean success value by inspecting a
candidate's apparent quality.

If the host cannot provide fresh target sessions or the required task tools,
produce a draft and record what prevented evaluation. Installing the skill on
both hosts establishes format compatibility, not measured performance parity.

Official references: [Codex noninteractive execution](https://learn.chatgpt.com/docs/non-interactive-mode)
and [Claude Code programmatic execution](https://code.claude.com/docs/en/headless).
