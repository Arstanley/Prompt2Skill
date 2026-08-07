"""Closed-loop v2 on extractive reading comprehension (SQuAD-style).

User prompt: "I want a model that reads a passage and answers questions
about it." Eval = SQuAD v1.1 validation sample (see test_eval_squad.py).
Collection pulls REAL non-SQuAD RC data (adversarial_qa, quoref) — the eval
dataset and known supersets (mrqa) are barred; a normalized-question guard
additionally filters any test overlap. Same v2 recipe: frozen val (used
once), fresh-batch paired acceptance (w>l, z>=1.0), process-only reflection.

Usage: closedloop_squad.py <workdir> [--rounds 5] [--cands 5]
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
from scripts.closedloop_qa_v2 import solver_config  # noqa: E402
from scripts.test_eval_squad import squad_norm, token_f1  # noqa: E402

PROMPT = "I want a model that reads a passage and answers questions about it."
SEED_SKILL = (ROOT / "work/squad/seed-skill/SKILL.md").read_text().split(
    "---", 2)[2].strip()
# Real RC banks that are NOT the eval dataset (squad/mrqa barred).
BANKS = [("adversarial_qa", "adversarialQA", "train"),
         ("quoref", None, "train")]

REFLECT = """You are refining the SYSTEM PROMPT (skill) of a reading-\
comprehension model.
Task: {task}
The input is a passage plus a question; the model must answer from the \
passage.

CURRENT SKILL:
---
{skill}
---
Score of the current skill on held-out real questions: {score:.0%}.

Failures of the CURRENT skill (question, correct answer, model's wrong \
answer):
{failures}

Write an IMPROVED complete skill. STRICT RULES for what a skill may contain:
- Allowed: PROCESS instructions — how to locate the sentence(s) that answer
  the question, how to resolve pronouns/coreference to the right entity, how
  to choose the exact SPAN GRANULARITY (copy the passage's wording verbatim;
  shortest span that fully answers; when to include units, titles, or
  modifiers), how to handle questions whose answer needs combining two
  sentences, how to format output. Reasoning before answering is allowed if
  the final answer is inside <answer></answer> tags.
- FORBIDDEN: any rule naming specific topics, entities, or domains; any rule
  of the form "when the passage is about X, do Y"; rules must plausibly help
  THOUSANDS of unseen passages, not fix the examples above.
Keep it under 40 lines. Output ONLY the new skill text."""


def fetch_bank(n: int, skip: int) -> list[dict]:
    """Round-robin real RC rows from the bank list, subprocess-isolated."""
    import subprocess

    from prompt2skill.agents.tools import _worker_python
    out: list[dict] = []
    share = max(1, n // len(BANKS))
    for name, config, split in BANKS:
        cfg = f", '{config}'" if config else ""
        worker = (
            "import json\n"
            "from datasets import load_dataset\n"
            f"ds = load_dataset('{name}'{cfg}, split='{split}',"
            " streaming=True)\n"
            "rows = []\n"
            f"for i, r in enumerate(ds):\n"
            f"    if i < {skip}: continue\n"
            "    a = r.get('answers', {}).get('text', [])\n"
            "    if r.get('context') and r.get('question') and a:\n"
            "        rows.append({'context': r['context'][:4000],"
            " 'question': r['question'],"
            " 'answers': list(dict.fromkeys(a))})\n"
            f"    if len(rows) >= {share * 2}: break\n"
            "print(json.dumps(rows, ensure_ascii=False))\n")
        try:
            r = subprocess.run([_worker_python(), "-c", worker],
                               capture_output=True, text=True, timeout=600)
            for line in reversed(r.stdout.strip().splitlines()):
                if line.startswith("["):
                    out.extend(json.loads(line))
                    break
        except Exception as e:  # noqa: BLE001 — a dead bank must not kill the loop
            print(f"fetch_bank {name}: {e}", flush=True)
    random.Random(skip).shuffle(out)
    return out[:n * 2]


class Loop:
    def __init__(self, wd: Path, base_url: str = "http://127.0.0.1:8000/v1",
                 model: str = "Qwen/Qwen3-32B"):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        cfg = solver_config(base_url, model)
        self.bridge = LLMBridge(cfg, self.ledger)
        self.conc = 8 if cfg.vllm_extras else 4
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "skill": SEED_SKILL, "train": [],
                       "frozen_val": [], "accepted": [], "bank_cursor": 0,
                       "history": []})
        from scripts.test_eval_squad import load_test
        self.test_norms = {squad_norm(r["question"])
                           for r in load_test(1000)}

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    def clean_fetch(self, n: int) -> list[dict]:
        seen = {squad_norm(i["question"])[:120] for i in
                self.state["train"] + self.state["frozen_val"]}
        out: list[dict] = []
        tries = 0
        while len(out) < n and tries < 6:
            batch = fetch_bank(n, self.state["bank_cursor"])
            self.state["bank_cursor"] += n * 2
            tries += 1
            if not batch:
                continue
            for it in batch:
                nq = squad_norm(it["question"])
                if nq[:120] in seen or nq in self.test_norms:
                    continue
                seen.add(nq[:120])
                out.append(it)
                if len(out) >= n:
                    break
        return out

    def solve(self, skill: str, it: dict) -> tuple[bool, str]:
        user = f"Passage:\n{it['context']}\n\nQuestion: {it['question']}"
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": user}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=600)
        except Exception as e:
            if "content filter" in str(e).lower() or "400" in str(e)[:40]:
                return False, "[blocked]"
            raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = (m[-1] if m else resp).strip()
        ok = any(squad_norm(g) == squad_norm(got) for g in it["answers"])
        return ok, got

    def eval_on(self, skill: str, items: list[dict]) -> list[tuple[bool, str]]:
        with ThreadPoolExecutor(self.conc) as ex:
            return list(ex.map(lambda it: self.solve(skill, it), items))

    def reflect_candidates(self, fails: list[dict], score: float,
                           k: int, rnd: int) -> list[str]:
        cands = []
        for j in range(k):
            random.Random(rnd * 100 + j).shuffle(fails)
            shown = "\n".join(
                f"- Q: {f['question'][:150]}\n  correct: "
                f"{f['answers'][0]!r}; model said: {f['got'][:60]!r}"
                for f in fails[:8])
            text = self.bridge.chat_text(
                [{"role": "user", "content": REFLECT.format(
                    task=PROMPT, skill=self.state["skill"], score=score,
                    failures=shown)}],
                kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                max_tokens=1500).strip()
            if len(text) > 40:
                cands.append(text)
        return cands

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        if not st["frozen_val"]:
            items = self.clean_fetch(400)
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:150]
            st["train"] = items[150:]
            self.save()
        if rnd > 0:
            st["train"].extend(self.clean_fetch(150))
            self.save()
        train = st["train"]
        res = self.eval_on(st["skill"], train)
        fails = [dict(it, got=g) for it, (ok, g) in zip(train, res) if not ok]
        score = 1 - len(fails) / max(1, len(train))
        cands = self.reflect_candidates(fails, score, n_cands, rnd)
        fresh = self.clean_fetch(120)
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for c in cands:
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0],
                                   "z": round(best_stat[1], 2)})
            st["skill"] = best
        rec = {"round": rnd, "train": len(train), "train_score": round(score, 4),
               "n_cands": len(cands), "accepted": accepted,
               "margin": best_stat[0], "z": round(best_stat[1], 2)}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[squad r{rnd}] train={len(train)} score={score:.3f} "
              f"cands={len(cands)} accepted={accepted} "
              f"margin=+{best_stat[0]} z={best_stat[1]:.2f}", flush=True)
        return rec

    def finalize(self) -> None:
        st = self.state
        cands = {"seed": SEED_SKILL, "final": st["skill"]}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        scores = {}
        for name, skill in cands.items():
            res = self.eval_on(skill, st["frozen_val"])
            scores[name] = sum(ok for ok, _ in res) / len(res)
            print(f"[squad final-select] {name}: {scores[name]:.3f} on "
                  f"frozen val ({len(st['frozen_val'])})", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k == "seed"))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: closed-loop v2 squad skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--cands", type=int, default=5)
    ap.add_argument("--solver-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--solver-model", default="Qwen/Qwen3-32B")
    args = ap.parse_args()
    loop = Loop(Path(args.workdir), base_url=args.solver_base_url,
                model=args.solver_model)
    no_accept = 0
    while loop.state["round"] < args.rounds:
        rec = loop.round(loop.state["round"], args.cands)
        no_accept = 0 if rec["accepted"] else no_accept + 1
        if no_accept >= 3:
            print("stopping: 3 rounds without an accepted candidate",
                  flush=True)
            break
    loop.finalize()


if __name__ == "__main__":
    main()
