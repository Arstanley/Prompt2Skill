"""Run tau2-bench text tasks with an optional skill in the agent system prompt.

Execute with the tau2-bench venv (scratch/tau2-bench/.venv/bin/python). The
agent, user simulator, and NL-assertion judge all go through the
OpenAI-compatible proxy in P2S_AGENT_BASE_URL / P2S_AGENT_API_KEY. The skill
is appended to tau2's stock LLMAgent prompt as a <skill> block; with no skill
the prompt is identical to tau2's llm_agent (the direct baseline).

Writes <out> as JSON: per-simulation reward, failed checks, and a compact
transcript for reflection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

GPT_REASONING = ("gpt-5", "o3", "o4")


def proxy_args(model: str, temperature: float | None) -> dict:
    base = os.environ["P2S_AGENT_BASE_URL"].rstrip("/")
    args = {"api_base": base if base.endswith("/v1") else base + "/v1",
            "api_key": os.environ["P2S_AGENT_API_KEY"]}
    if temperature is not None and not model.startswith(GPT_REASONING):
        args["temperature"] = temperature
    return args


def skill_text(path: str) -> str:
    if not path:
        return ""
    text = Path(path).read_text(encoding="utf-8")
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2]
    return text.strip()


def compact_messages(messages, limit: int = 700) -> list[dict]:
    out = []
    for m in messages or []:
        d = m.model_dump() if hasattr(m, "model_dump") else dict(m)
        row = {"role": d.get("role")}
        if d.get("content"):
            row["content"] = str(d["content"])[:limit]
        if d.get("tool_calls"):
            row["tool_calls"] = [{"name": c.get("name"),
                                  "arguments": c.get("arguments")}
                                 for c in d["tool_calls"]]
        if d.get("error"):
            row["error"] = True
        out.append(row)
    return out


def failed_checks(ri) -> dict:
    if ri is None:
        return {"no_reward_info": True}
    out = {}
    if ri.db_check is not None and not ri.db_check.db_match:
        out["db_mismatch"] = True
    for c in ri.nl_assertions or []:
        if not c.met:
            out.setdefault("nl_assertions", []).append(
                {"assertion": c.nl_assertion, "why": c.justification[:300]})
    for c in ri.communicate_checks or []:
        if not c.met:
            out.setdefault("communicate", []).append(c.info)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="retail")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--task-ids", default="",
                    help="comma-separated subset of the split (default: all)")
    ap.add_argument("--skill", default="", help="SKILL.md/text; empty = direct")
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--user-model", default="gpt-5.5")
    ap.add_argument("--judge-model", default="gpt-5.4-mini")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = os.environ["P2S_AGENT_BASE_URL"].rstrip("/")
    os.environ["OPENAI_API_KEY"] = os.environ["P2S_AGENT_API_KEY"]
    os.environ["OPENAI_API_BASE"] = base if base.endswith("/v1") else base + "/v1"

    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator import evaluator_nl_assertions
    from tau2.registry import registry
    from tau2.runner import get_tasks
    from tau2.runner.batch import run_tasks
    from tau2.utils import llm_utils

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from proxy_rate import limited

    llm_utils.completion = limited(llm_utils.completion)
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = f"openai/{args.judge_model}"
    skill = skill_text(args.skill)

    class SkillAgent(LLMAgent):
        def set_seed(self, seed: int):
            # The proxy serves Claude via Bedrock, which rejects `seed`.
            if "claude" not in (self.llm or ""):
                super().set_seed(seed)

        @property
        def system_prompt(self) -> str:
            prompt = super().system_prompt
            return f"{prompt}\n<skill>\n{skill}\n</skill>" if skill else prompt

    def create_skill_agent(tools, domain_policy, **kw):
        return SkillAgent(tools=tools, domain_policy=domain_policy,
                          llm=kw.get("llm"), llm_args=kw.get("llm_args"),
                          additional_stop_tool_names=kw.get(
                              "additional_stop_tool_names", frozenset()))

    if "p2s_skill_agent" not in registry.get_agents():
        registry.register_agent_factory(create_skill_agent, "p2s_skill_agent")

    ids = [t for t in args.task_ids.split(",") if t] or None
    tasks = get_tasks(args.domain, task_split_name=args.split, task_ids=ids)
    if ids and len(tasks) != len(ids):
        sys.exit(f"requested {len(ids)} task ids, {len(tasks)} are in split {args.split}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = TextRunConfig(
        domain=args.domain, agent="p2s_skill_agent", user="user_simulator",
        llm_agent=f"openai/{args.agent_model}",
        llm_args_agent=proxy_args(args.agent_model, 0.0),
        llm_user=f"openai/{args.user_model}",
        llm_args_user=proxy_args(args.user_model, 0.0),
        num_trials=args.trials, max_steps=args.max_steps,
        max_concurrency=args.concurrency, seed=args.seed,
        log_level="WARNING", auto_resume=True)
    results = run_tasks(config, tasks,
                        save_path=out.with_suffix(".tau2.json"),
                        console_display=False)

    sims = []
    for s in results.simulations:
        ri = s.reward_info
        sims.append({
            "task_id": str(s.task_id), "trial": s.trial,
            "reward": None if ri is None else float(ri.reward),
            "termination": str(s.termination_reason),
            "agent_cost": s.agent_cost, "user_cost": s.user_cost,
            "duration_s": s.duration, "failed_checks": failed_checks(ri),
            "messages": compact_messages(s.messages)})
    payload = {"split": args.split, "agent_model": args.agent_model,
               "user_model": args.user_model, "judge_model": args.judge_model,
               "skill_path": args.skill, "skill_chars": len(skill),
               "n_tasks": len(tasks), "trials": args.trials,
               "seed": args.seed, "simulations": sims}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    scored = [x["reward"] for x in sims if x["reward"] is not None]
    print(json.dumps({"out": str(out), "n": len(sims), "scored": len(scored),
                      "mean_reward": (sum(scored) / len(scored)) if scored else None}))


if __name__ == "__main__":
    main()
