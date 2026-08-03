"""Run a markdown-defined agent.

The .md format is runtime-agnostic. Current backend: smolagents CodeAgent on
the configured frontier model (agents/frontier.py seam). The pluto proxy also
speaks the Anthropic Messages API, so a Claude Agent SDK backend can slot in
behind the same AgentDef without touching agent definitions.
"""
from __future__ import annotations

import os
from pathlib import Path

from .loader import AgentDef, load_agent
from .tools import TOOL_REGISTRY

_SAFE_IMPORTS = ["json", "os", "re", "random", "pathlib", "hashlib", "math",
                 "string", "unicodedata", "collections", "itertools",
                 "textwrap", "csv", "uuid", "time"]


def run_agent(agent: AgentDef | str, task: str, workspace: Path, *,
              ledger=None,
              llm_base_url: str = "http://127.0.0.1:8000/v1",
              llm_model: str = "Qwen/Qwen3-32B") -> str:
    """Execute one agent session; returns the agent's final summary.

    Backend selected by P2S_HARNESS_BACKEND: 'claude' runs the agent on
    Claude Code via the Agent SDK (harness tools served over MCP);
    'smolagents' (default) uses the sandboxed python loop.
    """
    from smolagents import CodeAgent

    from ..agents.frontier import agent_model

    if isinstance(agent, str):
        agent = load_agent(agent)
    if os.environ.get("P2S_HARNESS_BACKEND", "").lower() == "claude":
        from .runtime_claude import run_agent_claude
        return run_agent_claude(agent, task, Path(workspace), ledger=ledger)
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["P2S_WORKSPACE"] = str(workspace)

    missing = [t for t in agent.tools if t not in TOOL_REGISTRY]
    if missing:
        raise KeyError(f"agent {agent.name!r} requests unknown tools: {missing}")
    code_agent = CodeAgent(
        tools=[TOOL_REGISTRY[t] for t in agent.tools],
        model=agent_model(llm_base_url, llm_model),
        max_steps=agent.max_steps, verbosity_level=1,
        additional_authorized_imports=sorted({*_SAFE_IMPORTS, *agent.imports}))
    prompt = f"{agent.body}\n\nWorkspace: {workspace}\n\n{task}"
    summary = code_agent.run(prompt)
    if ledger is not None:
        try:
            ledger.record(
                "datagen_llm", f"{agent.name}-{workspace.name}", 0.0,
                input_tokens=int(code_agent.monitor.total_input_token_count),
                output_tokens=int(code_agent.monitor.total_output_token_count))
        except Exception:
            pass
    (workspace / f"{agent.name}_summary.txt").write_text(str(summary),
                                                         encoding="utf-8")
    return str(summary)
