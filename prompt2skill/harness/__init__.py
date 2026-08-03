"""Prompt2Skill harness: agents defined by markdown, optimizers packaged as
skills, everything expensive behind deterministic tools.

Layout (user design, 2026-08-03):
  agents/*.md        agent definitions — frontmatter (name, tools, limits) +
                     body (the system instructions). Data, not code.
  skills/*/SKILL.md  documents the agent can read: optimizer paradigms
                     (gepa, xgepa, skillopt, trace2skill) and the TaskPackage
                     format. The modeling agent chooses among them.
  tools.py           the tool registry: retrieval, workspace ops, package
                     calibration, and run_optimizer() wrapping the existing
                     deterministic engine (rollouts on the TARGET model,
                     billed to the shared ledger).
  runtime.py         runs an agent .md on the configured frontier model
                     (smolagents backend today; the .md format is
                     runtime-agnostic so a Claude Agent SDK backend can slot
                     in — the proxy speaks /v1/messages).
  cli.py             p2s-harness: prompt -> dataset -> skill, end to end.

Test evaluation stays OUTSIDE the harness: agents see train/val only.
"""
