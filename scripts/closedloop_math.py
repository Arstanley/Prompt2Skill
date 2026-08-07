"""Closed-loop v2 recipe for math olympiad QA (overnight run, 2026-08-06).

User prompt (the entire interface): "I want a model that answers math
olympiad questions." Test: 120 held-out AIME problems (never touched by the
loop; leakage-guarded).

v2 skeleton: frozen val (60, used once at final selection), fresh-batch
acceptance (paired sign test on newly collected problems), process-only
reflection, failure-steered collection. Collection = the general data agent
retrieving REAL competition problems with verified answers (NuminaMath-class
banks — its choice, guided by the retrieval playbook + new tools).

Usage: closedloop_math.py <workdir> [--rounds 5] [--cands 5]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

PROMPT = "I want a model that answers math olympiad questions."
SEED_SKILL = ("Solve the math problem. Reason step by step, then give your "
              "final answer inside <answer></answer> tags.")

REFLECT = """You are refining the SYSTEM PROMPT (skill) of a model that
solves olympiad math problems. Task: {task}

CURRENT SKILL:
---
{skill}
---
Pass rate on held-out real competition problems: {score:.0%}.

Problems the CURRENT skill got wrong (with the model's wrong final answer):
{failures}

Write an IMPROVED complete skill. STRICT RULES:
- Allowed: PROCESS instructions — how to read the problem carefully (what is
  actually asked, constraints, edge cases), how to choose and verify a
  solution strategy, how to organize casework/algebra to avoid slips, how to
  CHECK the answer (sanity bounds, substitution back, parity/modular checks,
  small cases), when to restart an approach, and exact answer formatting.
- FORBIDDEN: topic-specific formulas dumps, memorized answer patterns from
  the examples, or rules naming specific problem types from the failures.
  Rules must help THOUSANDS of unseen problems.
Keep it under 40 lines. Output ONLY the new skill text."""


def _norm_answer(x: str) -> str:
    x = re.sub(r"[\s$,]", "", str(x))
    return x.lstrip("0") or "0"


def answers_match(gold: str, pred: str) -> bool:
    g, p = _norm_answer(gold), _norm_answer(pred)
    if g == p:
        return True
    try:
        return abs(float(g) - float(p)) < 1e-6
    except ValueError:
        return False


def extract_answer(resp: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
    if m:
        return m[-1].strip()
    b = re.findall(r"\\boxed\{([^{}]+)\}", resp)
    if b:
        return b[-1].strip()
    tail = resp.strip().splitlines()
    return tail[-1].strip() if tail else ""


def _norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


class MathLoop:
    def __init__(self, wd: Path):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        self.bridge = LLMBridge(LLMConfig(), self.ledger)  # :8000 Qwen-32B
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "skill": SEED_SKILL, "train": [],
                       "frozen_val": [], "accepted": [], "session": 0,
                       "failures": [], "history": []})
        sys.path.insert(0, str(ROOT / "scripts"))
        from test_eval_math import load_test
        self.test_norms = {_norm_text(r["problem"])[:150] for r in load_test()}

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    # ---------- collection (general data agent) ----------

    def collect(self, n_target: int, feedback: str) -> list[dict]:
        import os

        from smolagents import CodeAgent

        from prompt2skill.agents.frontier import agent_model
        from prompt2skill.agents.tools import ALL_TOOLS
        from prompt2skill.harness.loader import load_agent

        agent_def = load_agent("data-agent")
        new_items: list[dict] = []
        while len(new_items) < n_target and self.state["session"] < 40:
            s = self.state["session"]
            ws = self.wd / f"data-{s}"
            if not (ws / "items.jsonl").exists():
                ws.mkdir(parents=True, exist_ok=True)
                os.environ["P2S_WORKSPACE"] = str(ws)
                (ws / "item_contract.json").write_text(
                    json.dumps({"min_input_chars": 30}))
                task = (
                    f"TASK SPEC: the user wants: {PROMPT}\n\n"
                    "COLLECT REAL competition math problems WITH verified "
                    "final answers — actual olympiad/AMC/AIME-style problems "
                    "from public banks (HuggingFace hosts large competition-"
                    "math datasets with answers; use the retrieval playbook: "
                    "search, select_dataset_columns, bulk fetch_hf_rows or "
                    "plan+transform for near-miss shapes). Do NOT write "
                    "problems yourself; do NOT include proofs-only problems "
                    "— every item needs a short checkable final answer.\n"
                    f"Deliver {n_target + 10} items via add_items as "
                    '{"id", "input": "<the problem statement>", '
                    '"reference_output": "<the final answer, as a short '
                    "string>\"}. Deliver incrementally.\n"
                    "CONTEXT LIMIT (important): your context is small — "
                    "fetch at most 30 rows per fetch_hf_rows call, deliver "
                    "them via add_items immediately, then fetch the next 30 "
                    "with a higher skip. Never fetch large batches.\n"
                    f"ANTI-REDUNDANCY: use skip={s * 80} or higher when "
                    "re-fetching a dataset an earlier session used, or a "
                    "different dataset/config.\n"
                    + (feedback or ""))
                agent = CodeAgent(
                    tools=ALL_TOOLS,
                    model=agent_model("http://127.0.0.1:8000/v1",
                                      "Qwen/Qwen3-32B"),
                    max_steps=30, verbosity_level=1,
                    additional_authorized_imports=[
                        "json", "os", "re", "random", "pathlib", "hashlib",
                        "math", "string", "collections", "itertools",
                        "textwrap", "csv", "uuid", "time"])
                try:
                    agent.run(agent_def.body + "\n\nWorkspace: " + str(ws)
                              + "\n\n" + task)
                except Exception as e:
                    print(f"[mcollect s{s}] session error: {e}", flush=True)
                try:
                    self.ledger.record(
                        "datagen_llm", f"m-{s}", 0.0,
                        input_tokens=int(agent.monitor.total_input_token_count),
                        output_tokens=int(agent.monitor.total_output_token_count))
                except Exception:
                    pass
            self.state["session"] = s + 1
            self.save()
            # idempotent rescan of all sessions
            seen = {i["input"][:120] for i in
                    (self.state["train"] + self.state["frozen_val"]
                     + new_items)}
            for sess_ws in sorted(self.wd.glob("data-*")):
                jl = sess_ws / "items.jsonl"
                if not jl.exists():
                    continue
                for line in jl.read_text(encoding="utf-8").splitlines():
                    try:
                        it = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    q = str(it.get("input", ""))
                    a = str(it.get("reference_output", ""))
                    if len(a) > 40:
                        # solution text delivered instead of final answer:
                        # extract the boxed/final value mechanically
                        m = re.findall(r"\\boxed\{([^{}]+)\}", a)
                        a = m[-1].strip() if m else ""
                    if not q or not a or len(a) > 40 or q[:120] in seen:
                        continue
                    nq = _norm_text(q)
                    if any(nq[:150] == t or (len(nq) > 120 and nq[:120]
                           in t) for t in self.test_norms):
                        continue
                    seen.add(q[:120])
                    new_items.append({"id": f"{sess_ws.name}-{it['id']}",
                                      "input": q, "reference_output": a})
            print(f"[mcollect s{s}] total new this call: {len(new_items)}",
                  flush=True)
        return new_items

    # ---------- solving ----------

    def solve(self, skill: str, it: dict) -> tuple[bool, str]:
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": str(it["input"])}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=7000)
        except Exception as e:
            if "400" in str(e)[:40]:
                return False, "[error]"
            raise
        pred = extract_answer(resp)
        return answers_match(it["reference_output"], pred), pred

    def eval_on(self, skill: str, items: list[dict]) -> list[tuple[bool, str]]:
        with ThreadPoolExecutor(8) as ex:
            return list(ex.map(lambda it: self.solve(skill, it), items))

    # ---------- rounds ----------

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        if not st["frozen_val"]:
            items = self.collect(150, "")
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:60]
            st["train"] = items[60:]
            self.save()
        fb = ""
        if st["failures"]:
            shown = "\n".join(f"- {f['input'][:180]}" for f in
                              st["failures"][:8])
            fb = ("\nFAILURE FEEDBACK: the current skill fails problems "
                  f"like:\n{shown}\nCollect MORE real problems of similar "
                  "type and difficulty.")
        st["train"].extend(self.collect(40, fb))
        self.save()
        res = self.eval_on(st["skill"], st["train"])
        fails = [dict(it, got=g) for it, (ok, g) in zip(st["train"], res)
                 if not ok]
        st["failures"] = [{"input": f["input"],
                           "reference_output": f["reference_output"],
                           "got": f["got"]} for f in fails][:20]
        score = 1 - len(fails) / max(1, len(st["train"]))
        cands = []
        for j in range(n_cands):
            random.Random(rnd * 10 + j).shuffle(fails)
            shown = "\n".join(
                f"- Problem: {f['input'][:220]}\n  correct: "
                f"{f['reference_output']!r}; model answered: {f['got'][:30]!r}"
                for f in fails[:6])
            text = self.bridge.chat_text(
                [{"role": "user", "content": REFLECT.format(
                    task=PROMPT, skill=st["skill"], score=score,
                    failures=shown)}],
                kind="operator_llm", temperature=0.9, seed=rnd * 10 + j,
                max_tokens=1500).strip()
            if len(text) > 40:
                cands.append(text)
        fresh = self.collect(40, fb)
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for k, c in enumerate(cands):
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            print(f"[math r{rnd} cand{k}] +{w}/-{l} z={z:.2f}", flush=True)
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0]})
            st["skill"] = best
        st["train"].extend(fresh)
        st["history"].append({"round": rnd, "train": len(st["train"]),
                              "score": round(score, 3), "accepted": accepted,
                              "margin": best_stat[0]})
        st["round"] = rnd + 1
        self.save()
        print(f"[math r{rnd}] train={len(st['train'])} score={score:.3f} "
              f"accepted={accepted} margin=+{best_stat[0]}", flush=True)
        return st["history"][-1]

    def finalize(self) -> None:
        st = self.state
        cands = {"seed": SEED_SKILL, "final": st["skill"]}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        scores = {}
        for name, body in cands.items():
            res = self.eval_on(body, st["frozen_val"])
            scores[name] = sum(ok for ok, _ in res) / max(1, len(res))
            print(f"[math final-select] {name}: {scores[name]:.3f} on "
                  f"{len(st['frozen_val'])} frozen", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k == "seed"))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: math closed-loop skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--cands", type=int, default=5)
    args = ap.parse_args()
    loop = MathLoop(Path(args.workdir))
    no_accept = 0
    while loop.state["round"] < args.rounds:
        rec = loop.round(loop.state["round"], args.cands)
        no_accept = 0 if rec["accepted"] else no_accept + 1
        if no_accept >= 3:
            print("stopping: 3 rounds without acceptance", flush=True)
            break
    loop.finalize()


if __name__ == "__main__":
    main()
