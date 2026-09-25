"""Claude Agent SDK backend: run a markdown-defined agent on Claude Code.

The agent .md body becomes the system prompt; the harness tool registry is
exposed to the agent as an in-process MCP server; Claude Code's native tools
(Bash, Read, Write, Glob, Grep) replace the sandboxed python loop, so the
agent works in the workspace like an engineer in a checkout. The proxy
speaks the Anthropic Messages API (ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN).
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .loader import AgentDef

_JSON_TYPES = {"string": "string", "integer": "integer", "number": "number",
               "boolean": "boolean", "object": "object", "array": "array",
               "any": "string"}


def _mcp_server(tool_names: list[str]):
    """Expose the harness tool registry as an SDK MCP server."""
    from claude_agent_sdk import create_sdk_mcp_server, tool as sdk_tool

    from .tools import TOOL_REGISTRY

    wrapped = []
    for name in tool_names:
        t = TOOL_REGISTRY[name]
        props, required = {}, []
        for pname, meta in (t.inputs or {}).items():
            props[pname] = {
                "type": _JSON_TYPES.get(str(meta.get("type", "string")), "string"),
                "description": str(meta.get("description", ""))}
            if not meta.get("nullable"):
                required.append(pname)
        schema = {"type": "object", "properties": props, "required": required}

        def make_handler(smol_tool):
            async def handler(args):
                out = await asyncio.to_thread(smol_tool.forward, **args)
                return {"content": [{"type": "text", "text": str(out)}]}
            return handler

        wrapped.append(sdk_tool(t.name, t.description or t.name, schema)
                       (make_handler(t)))
    return create_sdk_mcp_server(name="p2s", version="1.0.0", tools=wrapped)


def run_agent_claude(agent: AgentDef, task: str, workspace: Path, *,
                     ledger=None) -> str:
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, query

    from ..agents.frontier import frontier_config

    cfg = frontier_config()
    env = dict(os.environ)
    if cfg is not None and "anthropic.com" not in cfg.base_url:
        env["ANTHROPIC_BASE_URL"] = cfg.base_url.rstrip("/").removesuffix("/v1")
        env["ANTHROPIC_AUTH_TOKEN"] = cfg.api_key.removeprefix("Bearer ").strip()
        env.pop("ANTHROPIC_API_KEY", None)
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    os.environ["P2S_WORKSPACE"] = str(workspace)  # add_items etc. resolve here
    env["P2S_WORKSPACE"] = str(workspace)

    mcp_tools = [f"mcp__p2s__{t}" for t in agent.tools]
    options = ClaudeAgentOptions(
        system_prompt=f"{agent.body}\n\nWorkspace: {workspace}",
        model=(cfg.model if cfg else None),
        cwd=str(workspace),
        env=env,
        mcp_servers={"p2s": _mcp_server(agent.tools)},
        allowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep",
                       *mcp_tools],
        permission_mode="bypassPermissions",
        max_turns=agent.max_steps,
        setting_sources=[],
    )

    async def go() -> str:
        final, cost, usage = "", 0.0, {}
        async for msg in query(prompt=task, options=options):
            if isinstance(msg, ResultMessage):
                final = msg.result or final
                cost = float(msg.total_cost_usd or 0.0)
                usage = msg.usage or {}
            elif isinstance(msg, AssistantMessage):
                for block in msg.content:
                    text = getattr(block, "text", None)
                    if text:
                        print(f"  [{agent.name}] {text[:200]}", flush=True)
        if ledger is not None:
            try:
                ledger.record(
                    "datagen_llm", f"{agent.name}-{workspace.name}", cost,
                    input_tokens=int(usage.get("input_tokens", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)))
            except Exception:
                pass
        return final

    summary = asyncio.run(go())
    (workspace / f"{agent.name}_summary.txt").write_text(str(summary),
                                                         encoding="utf-8")
    return str(summary)
