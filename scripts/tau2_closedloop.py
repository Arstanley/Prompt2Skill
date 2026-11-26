"""Prompt2Skill closed loop on tau2-bench (tool-use agent, real tool execution).

Same skeleton as closedloop_auto.py (diagnose mode), adapted to an agentic
environment whose episodes are scored by the final database state plus
natural-language assertions:
  STAGE 0     spec + data-blind seed skill derived by the solver from one
              natural-language prompt.
  DATA        tau2's official retail TRAIN split only (no test task is ever
              rolled out before final evaluation). Replaces the paper's
              dataset-discovery stage, which has no tool-use analogue here.
  SPLIT       train shuffled once (seed 0): 14 frozen-val tasks used once at
              final selection; three 20-task batches B0, B1, B2.
  REFLECTION  diagnose mode: the GPT-5.5 analyst diagnoses failed training
              episodes (customer goal, reference actions, the agent's tool
              calls, failed checks); the solver rephrases its own skill.
  ACCEPTANCE  round r reflects on failures of the incumbent on B_r, then
              candidates vs incumbent are compared pairwise on fresh B_{r+1};
              accept iff wins > losses and z >= 1.0.
  FINAL       prompt / seed / accepted candidates on the frozen val; ties
              favor prompt, then seed.

Rollouts run through scripts/tau2_runner.py. Run this script with tau2's venv
too (it ships openai); the main venv's lazy openai imports can stall on the
shared network filesystem.

Usage: scratch/tau2-bench/.venv/bin/python scripts/tau2_closedloop.py <workdir>
           --solver-model claude-haiku-4.5
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from proxy_rate import limited  # noqa: E402

TAU2 = ROOT / "scratch" / "tau2-bench"
TAU2_PY = TAU2 / ".venv" / "bin" / "python"
RETAIL = TAU2 / "data" / "tau2" / "domains" / "retail"

PROMPT = ("Build a customer-service agent for an online retail store. It chats "
          "with customers and uses the store's backend tools (look up users, "
          "orders and products; cancel, modify, return or exchange orders; "
          "change addresses or payment methods) to resolve their requests while "
          "following the store's written policy. An episode succeeds when the "
          "store database ends in the correct state and the customer is told "
          "the information they asked for.")

SPEC_PROMPT = """A user wants an AI agent built. Their request:
"{prompt}"

The agent will run in a tool-calling environment; the domain policy and the
tool schemas are given to it separately. Reply with JSON only:
{{"task_description": "<one paragraph: what the agent receives and what a
successful episode looks like>",
 "input_desc": "<one sentence: what one episode looks like>",
 "seed_skill": "<a minimal 1-3 sentence skill (system-prompt addendum) for
this agent>"}}"""

DIAGNOSE = """You are the ANALYST for an agent's skill refinement.
Task: {prompt}
{input_desc}

CURRENT SKILL:
---
{skill}
---
Pass rate on training episodes: {score:.0%}.

Failed episodes of the CURRENT skill (customer goal, reference write actions,
the agent's actual tool calls, which checks failed, the agent's last message):
{failures}

Write a DIAGNOSIS only - do NOT write a skill. In at most 5 short bullets:
what recurring failure pattern do you see in how the agent gathers
information, uses tools and handles the conversation, and what PROCESS-level
change would fix it (e.g. what to verify against tool outputs before acting,
how to confirm and then execute every requested change, how to apply the
policy, what to tell the customer)? No rules about specific customers,
orders, products, items or IDs. Output only the bullets."""

REPHRASE = """Your current skill (system-prompt addendum) for this task:
---
{skill}
---
An analyst reviewed your failed episodes and advises:
{diagnosis}

Rewrite your skill to incorporate this advice, in your own words and your
own style. Keep it compact (under 40 lines). Strategies only - no customer-,
order-, product- or ID-specific rules. Output ONLY the new skill text."""


def proxy_config(model: str) -> LLMConfig:
    return LLMConfig(base_url=os.environ["P2S_AGENT_BASE_URL"], model=model,
                     api_key=os.environ["P2S_AGENT_API_KEY"],
                     vllm_extras=False)


def rate_limited_bridge(cfg: LLMConfig, ledger: BudgetLedger) -> LLMBridge:
    bridge = LLMBridge(cfg, ledger)
    completions = bridge._client.chat.completions
    completions.create = limited(completions.create)
    return bridge


def _rightmost_json(text: str) -> dict | None:
    end = text.rfind("}")
    while end != -1:
        start = text.rfind("{", 0, end)
        while start != -1:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                start = text.rfind("{", 0, start)
        end = text.rfind("}", 0, end)
    return None


def _call(c: dict) -> str:
    args = c.get("arguments")
    return f"{c.get('name')}({json.dumps(args, ensure_ascii=False)[:160]})"


class Tau2Loop:
    def __init__(self, wd: Path, solver_model: str, reflector_model: str,
                 concurrency: int):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.solver_model = solver_model
        self.concurrency = concurrency
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        self.bridge = rate_limited_bridge(proxy_config(solver_model), self.ledger)
        self.reflect_bridge = rate_limited_bridge(proxy_config(reflector_model),
                                                  self.ledger)
        self.tasks = {str(t["id"]): t for t in
                      json.loads((RETAIL / "tasks.json").read_text())}
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "spec": None, "skill": None, "splits": None,
                       "accepted": [], "history": [], "results": {}})

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    def write_skill(self, name: str, body: str) -> Path:
        d = self.wd / "skills" / name
        d.mkdir(parents=True, exist_ok=True)
        p = d / "SKILL.md"
        p.write_text(f"---\nname: skill\ndescription: {name}\n---\n{body}\n",
                     encoding="utf-8")
        return p

    # ---------- stage 0 ----------
    def derive_spec(self) -> None:
        if self.state["spec"]:
            return
        for attempt in range(4):
            out = self.bridge.chat_text(
                [{"role": "user", "content": SPEC_PROMPT.format(prompt=PROMPT)}],
                kind="operator_llm", temperature=0.3, seed=attempt,
                max_tokens=1500)
            spec = _rightmost_json(out)
            if spec and spec.get("seed_skill") and spec.get("task_description"):
                self.state["spec"] = spec
                self.state["skill"] = spec["seed_skill"].strip()
                self.write_skill("seed", self.state["skill"])
                self.write_skill("prompt", PROMPT)
                self.save()
                print(f"[tau2 spec] seed={self.state['skill'][:100]!r}", flush=True)
                return
        raise RuntimeError("spec derivation failed after 4 attempts")

    def make_splits(self) -> None:
        if self.state["splits"]:
            return
        split = json.loads((RETAIL / "split_tasks.json").read_text())
        train = [str(t) for t in split["train"]]
        assert not set(train) & {str(t) for t in split["test"]}
        random.Random(0).shuffle(train)
        self.state["splits"] = {"frozen_val": train[:14], "B0": train[14:34],
                                "B1": train[34:54], "B2": train[54:74]}
        self.save()

    # ---------- rollouts ----------
    def rollout(self, tag: str, skill: str, ids: list[str]) -> dict[str, dict]:
        """Run the solver with `skill` on train task ids; cached by tag."""
        if tag in self.state["results"]:
            return self.state["results"][tag]
        skill_path = self.write_skill(tag, skill)
        out = self.wd / "rollouts" / f"{tag}.json"
        if not out.exists():
            cmd = [str(TAU2_PY), str(ROOT / "scripts" / "tau2_runner.py"),
                   "--split", "train", "--task-ids", ",".join(ids),
                   "--skill", str(skill_path), "--agent-model", self.solver_model,
                   "--concurrency", str(self.concurrency), "--out", str(out)]
            log = out.with_suffix(".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "w", encoding="utf-8") as fh:
                subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT)
        sims = json.loads(out.read_text())["simulations"]
        res = {s["task_id"]: s for s in sims if s["reward"] is not None}
        self.state["results"][tag] = {
            t: {"passed": s["reward"] >= 1.0, "failed_checks": s["failed_checks"],
                "calls": [_call(c) for m in s["messages"]
                          for c in (m.get("tool_calls") or [])],
                "last_agent": next((m.get("content", "") for m in
                                    reversed(s["messages"])
                                    if m["role"] == "assistant"
                                    and m.get("content")), "")[:240]}
            for t, s in res.items()}
        self.save()
        n = len(res)
        print(f"[tau2 rollout] {tag}: {sum(r['reward'] >= 1.0 for r in res.values())}"
              f"/{n} passed ({len(ids) - n} unscored)", flush=True)
        return self.state["results"][tag]

    # ---------- reflection ----------
    def render_failure(self, tid: str, r: dict) -> str:
        task = self.tasks[tid]
        us = (task.get("user_scenario") or {}).get("instructions") or {}
        goal = " ".join(str(us.get(k) or "") for k in
                        ("reason_for_call", "task_instructions")).strip() or str(us)
        ref = [a for a in (task.get("evaluation_criteria") or {}).get("actions") or []
               if not str(a.get("name", "")).startswith(("get_", "find_", "list_",
                                                          "calculate"))]
        ref_s = "; ".join(_call(a) for a in ref)[:500] or "(no write actions)"
        writes = [c for c in r["calls"]
                  if not c.startswith(("get_", "find_", "list_", "calculate"))]
        fc = r["failed_checks"]
        checks = ", ".join(
            ["final database state wrong"] * bool(fc.get("db_mismatch"))
            + [f"assertion not met: {a['assertion'][:160]}"
               for a in fc.get("nl_assertions", [])]
            + [f"did not tell customer: {c}" for c in fc.get("communicate", [])]
        ) or "unknown"
        return (f"- customer goal: {str(goal)[:380]!r}\n"
                f"  reference write actions: {ref_s}\n"
                f"  agent tool calls ({len(r['calls'])} total; writes): "
                f"{'; '.join(writes)[:500] or '(no write calls)'}\n"
                f"  failed checks: {checks[:400]}\n"
                f"  agent's last message: {r['last_agent']!r}")

    def reflect_candidates(self, inc_res: dict, k: int, rnd: int) -> list[str]:
        fails = [t for t, r in inc_res.items() if not r["passed"]]
        score = 1 - len(fails) / max(1, len(inc_res))
        if not fails:
            return []
        cands = []
        for j in range(k):
            picked = random.Random(rnd * 100 + j).sample(fails, min(6, len(fails)))
            shown = "\n".join(self.render_failure(t, inc_res[t]) for t in picked)
            diagnosis = self.reflect_bridge.chat_text(
                [{"role": "user", "content": DIAGNOSE.format(
                    prompt=PROMPT, input_desc=self.state["spec"]["input_desc"],
                    skill=self.state["skill"], score=score, failures=shown)}],
                kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                max_tokens=6000).strip()
            if len(diagnosis) < 20:
                continue
            text = self.bridge.chat_text(
                [{"role": "user", "content": REPHRASE.format(
                    skill=self.state["skill"], diagnosis=diagnosis)}],
                kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                max_tokens=3000).strip()
            if len(text) > 40:
                cands.append({"diagnosis": diagnosis, "skill": text})
        return cands

    # ---------- loop ----------
    def round(self, rnd: int, n_cands: int) -> None:
        st = self.state
        sp = st["splits"]
        inc_tag = st.get("inc_tag") or "seed-B0"
        inc_res = self.rollout(inc_tag, st["skill"], sp[f"B{rnd}"])
        cands = self.reflect_candidates(inc_res, n_cands, rnd)
        fresh = sp[f"B{rnd + 1}"]
        inc_fresh = self.rollout(f"r{rnd}-inc-B{rnd + 1}", st["skill"], fresh)
        best, best_stat, best_tag = None, (0, 0.0), None
        cand_log = []
        for k, c in enumerate(cands):
            tag = f"r{rnd}-c{k}-B{rnd + 1}"
            cr = self.rollout(tag, c["skill"], fresh)
            both = [t for t in fresh if t in cr and t in inc_fresh]
            w = sum(1 for t in both if cr[t]["passed"] and not inc_fresh[t]["passed"])
            l = sum(1 for t in both if inc_fresh[t]["passed"] and not cr[t]["passed"])
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            print(f"[tau2 r{rnd} cand{k}] +{w}/-{l} z={z:.2f}", flush=True)
            cand_log.append({"tag": tag, "wins": w, "losses": l, "z": round(z, 2),
                             "diagnosis": c["diagnosis"], "skill": c["skill"]})
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat, best_tag = c["skill"], (w - l, z), tag
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0], "z": round(best_stat[1], 2)})
            st["skill"] = best
            st["inc_tag"] = best_tag
        else:
            st["inc_tag"] = f"r{rnd}-inc-B{rnd + 1}"
        inc_score = sum(r["passed"] for r in inc_res.values()) / max(1, len(inc_res))
        st["history"].append({"round": rnd, "inc_score_reflect_batch": round(inc_score, 3),
                              "n_cands": len(cands), "accepted": accepted,
                              "margin": best_stat[0], "z": round(best_stat[1], 2),
                              "candidates": cand_log})
        st["round"] = rnd + 1
        self.save()
        print(f"[tau2 r{rnd}] inc={inc_score:.2f} cands={len(cands)} "
              f"accepted={accepted} margin=+{best_stat[0]}", flush=True)

    def finalize(self) -> None:
        st = self.state
        cands = {"prompt": PROMPT, "seed": st["spec"]["seed_skill"].strip()}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        scores = {}
        for name, body in cands.items():
            res = self.rollout(f"fsel-{name}", body, st["splits"]["frozen_val"])
            scores[name] = sum(r["passed"] for r in res.values()) / max(1, len(res))
            print(f"[tau2 final-select] {name}: {scores[name]:.3f}", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k == "prompt", k == "seed"))
        st["final"] = {"winner": winner, "scores": scores}
        self.save()
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: tau2 closed-loop skill\n---\n"
            + cands[winner] + "\n", encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--solver-model", required=True)
    ap.add_argument("--reflector-model", default="gpt-5.5")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--cands", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    if args.rounds > 2:
        ap.error("the 74-task train split supports at most 2 rounds")
    loop = Tau2Loop(Path(args.workdir), args.solver_model, args.reflector_model,
                    args.concurrency)
    loop.derive_spec()
    loop.make_splits()
    while loop.state["round"] < args.rounds:
        loop.round(loop.state["round"], args.cands)
    loop.finalize()


if __name__ == "__main__":
    main()
