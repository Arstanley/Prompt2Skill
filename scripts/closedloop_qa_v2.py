"""Closed-loop iterative skill refinement v2 — pure QA setting.

User requirements (2026-08-04): the user prompt is "I want a model for
answering Jeopardy! questions"; input = question only. The positive result
must come from THIS loop (retrieved real data + iterative refinement), with
honest statistics:

  FROZEN VAL   150 items from round-0 unconditioned retrieval; never trained
               on, never queried during acceptance; used ONCE at the end for
               final selection.
  FRESH-VAL    every accept/reject decision is made on a NEWLY retrieved,
  ACCEPTANCE   never-before-queried batch (the bank can mint unlimited val) —
               no adaptive reuse, no winner's curse on a shared set.
  PAIRED +     a candidate ships only if it beats the incumbent on the same
  THRESHOLD    fresh items by a sign-test margin.
  PROCESS-ONLY the reflector must propose strategies (how to recall, how to
  REFLECTION   verify constraints, how to choose granularity) and is barred
               from topic/entity-specific rules — the anti-legislation guard
               derived from the 108/118 answer-flip failure analysis.
  SCALE        train pool grows by ~150 real questions per round, steered by
               the current skill's failures.

Usage: closedloop_qa_v2.py <workdir> [--rounds 6] [--cands 6]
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
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.seed_initialization import initialize_external_seed, initial_skill  # noqa: E402

PROMPT = "I want a model for answering Jeopardy! questions."
SEED_SKILL = ("Answer the Jeopardy! question. Reply with only the answer, "
              "inside <answer></answer> tags.")
BANK = "openaccess-ai-collective/jeopardy"

REFLECT_PATCH = """You are refining the SYSTEM PROMPT (skill) of a trivia
model by MINIMAL EDITING (SkillOpt-style patch mode).
Task: {task}
The input is a Jeopardy! question alone; the model must produce the answer.

CURRENT SKILL (written in the target model's own voice — PRESERVE that
voice, wording, and structure):
---
{skill}
---
Score on held-out real questions: {score:.0%}.

Failures of the CURRENT skill:
{failures}
{feedback}
Propose a MINIMALLY-EDITED version of the current skill: keep its existing
sentences and phrasing wherever possible; add, modify, or delete AT MOST
two sentences to address the failure pattern. Do NOT restructure, do NOT
reformat into lists, do NOT change its voice. Same content rules as always:
process strategies only, no topic/entity-specific rules. Output ONLY the
complete edited skill text."""

REFINE_EDIT = """You proposed this edit to a trivia model's skill:
---
{edit}
---
Original skill:
---
{skill}
---
The model's failures:
{failures}
{meta}
Critique your own edit against these failures: does it address the real
pattern? Is anything counterproductive or redundant? Then output an
IMPROVED final version (still a minimal edit of the original: at most two
sentences changed, voice preserved, process strategies only). Output ONLY
the final skill text."""

DIAGNOSE = """You are the ANALYST for a trivia model's skill refinement.
Task: {task}
The input is a Jeopardy! question alone; the model must produce the answer.

CURRENT SKILL:
---
{skill}
---
Score on held-out real questions: {score:.0%}.

Failures of the CURRENT skill (question, correct answer, model's wrong answer):
{failures}

Write a DIAGNOSIS only — do NOT write a skill. In at most 5 short bullets:
what recurring failure pattern do you see, and what PROCESS-level strategy
change would fix it (recall strategy, constraint checking, answer
granularity, output discipline)? No topic/entity-specific rules. Output
only the bullets."""

REPHRASE = """Your current system prompt (skill) for answering Jeopardy!
questions:
---
{skill}
---
An analyst reviewed your mistakes and advises:
{diagnosis}

Rewrite your skill to incorporate this advice, in your own words and your
own style. Keep it compact (one paragraph is fine). Strategies only — no
topic or entity-specific rules. The final answer must go inside
<answer></answer> tags. Output ONLY the new skill text."""

REFLECT = """You are refining the SYSTEM PROMPT (skill) of a trivia model.
Task: {task}
The input is a Jeopardy! question alone; the model must produce the answer.

CURRENT SKILL:
---
{skill}
---
Score of the current skill on held-out real questions: {score:.0%}.

Failures of the CURRENT skill (question, correct answer, model's wrong answer):
{failures}

Write an IMPROVED complete skill. STRICT RULES for what a skill may contain:
- Allowed: PROCESS instructions — how to read the clue, how to recall
  candidates, how to check every constraint in the clue (dates, wordplay,
  category conventions), how to choose the expected answer GRANULARITY
  (person vs work vs concept; short common phrasing), how to format output.
  Reasoning before answering is allowed if the final answer is inside
  <answer></answer> tags.
- FORBIDDEN: any rule naming specific topics, entities, or categories; any
  rule of the form "when the clue is about X, answer Y-type things"; any
  formatting superstition (capitalization/punctuation are normalized away).
  Rules must plausibly help THOUSANDS of unseen questions, not fix the
  examples above.
Keep it under 40 lines. Output ONLY the new skill text."""


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def fetch_bank(n: int, skip: int) -> list[dict]:
    import time

    from prompt2skill.agents.tools import fetch_hf_rows
    raw = ""
    for attempt in range(4):
        raw = fetch_hf_rows(BANK, n=min(n * 2, 1000), skip=skip)
        if raw.lstrip().startswith("["):
            break
        time.sleep(15 * (attempt + 1))   # tool returned an error string
    else:
        print(f"fetch_bank: giving up at skip={skip}: {raw[:120]}", flush=True)
        return []
    rows = json.loads(raw)
    out = []
    for r in rows:
        q, a = str(r.get("question", "")).strip("'\" "), str(r.get("answer", ""))
        if q and a:
            out.append({"input": q, "reference_output": a})
        if len(out) >= n:
            break
    return out


def solver_config(base_url: str, model: str) -> LLMConfig:
    import os
    local = "127.0.0.1" in base_url or "localhost" in base_url
    key = "EMPTY" if local else (os.environ.get("P2S_AGENT_API_KEY")
                                 or os.environ.get("P2S_DATA_AGENT_API_KEY")
                                 or "EMPTY")
    return LLMConfig(base_url=base_url, model=model, api_key=key,
                     vllm_extras=local)


class Loop:
    def __init__(self, wd: Path, base_url: str = "http://127.0.0.1:8000/v1",
                 model: str = "Qwen/Qwen3-32B",
                 reflector_base_url: str = "", reflector_model: str = ""):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        cfg = solver_config(base_url, model)
        self.bridge = LLMBridge(cfg, self.ledger)
        self.conc = 32 if cfg.vllm_extras else 4  # remote proxies: 60 req/min
        # candidate authoring on a (stronger) reflector; rollouts/acceptance
        # stay on the solver (reflector-separation law, 2026-08-08)
        self.reflect_bridge = self.bridge
        self.patch_mode = False
        self.diagnose_mode = False
        self.skillopt_mode = False
        if reflector_base_url or reflector_model:
            rcfg = solver_config(reflector_base_url or base_url,
                                 reflector_model or model)
            self.reflect_bridge = LLMBridge(rcfg, self.ledger)
            print(f"[v2] reflector = {rcfg.model}", flush=True)
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "skill": SEED_SKILL, "train": [],
                       "frozen_val": [], "accepted": [], "bank_cursor": 0,
                       "history": []})
        self.test_norms = self._test_norms()

    def _test_norms(self) -> set:
        from prompt2skill.bench.skillopt_envs import SearchQAAdapter
        ad = SearchQAAdapter()
        test = set(ad.split_ids()["test"])
        return {_norm(ad.item(t.task_id)["question"])
                for t in ad.discover() if t.task_id in test}

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    def clean_fetch(self, n: int) -> list[dict]:
        """Fresh bank items: leakage-filtered, deduped vs everything seen."""
        seen = {_norm(i["input"])[:120] for i in
                self.state["train"] + self.state["frozen_val"]}
        out: list[dict] = []
        while len(out) < n:
            batch = fetch_bank(n * 2, self.state["bank_cursor"])
            self.state["bank_cursor"] += n * 4
            if not batch:
                break
            for it in batch:
                nq = _norm(it["input"])
                if nq[:120] in seen:
                    continue
                if any(nq[-100:] in t or t[-100:] in nq
                       for t in self.test_norms if t):
                    continue
                seen.add(nq[:120])
                out.append(it)
                if len(out) >= n:
                    break
        return out

    def solve(self, skill: str, it: dict) -> tuple[bool, str]:
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": str(it["input"])}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=600)
        except Exception as e:  # per-item hard errors (e.g. content filters)
            if "content filter" in str(e).lower() or "400" in str(e)[:40]:
                return False, "[blocked]"
            raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = m[-1] if m else resp
        return _norm(it["reference_output"]) in _norm(got), got

    def eval_on(self, skill: str, items: list[dict]) -> list[tuple[bool, str]]:
        with ThreadPoolExecutor(self.conc) as ex:
            return list(ex.map(lambda it: self.solve(skill, it), items))

    def failure_retrieval_hint(self, fails: list[dict]) -> str:
        shown = "\n".join(f"- {f['input'][:180]}  (answer: "
                          f"{f['reference_output']!r})" for f in fails[:10])
        return (f"The model currently fails questions like:\n{shown}\n"
                "Retrieve MORE real questions with a similar profile.")

    def reflect_candidates(self, fails: list[dict], score: float,
                           k: int, rnd: int) -> list[str]:
        cands = []
        rejects = self.state.get("reject_buffer", [])
        for j in range(k):
            random.Random(rnd * 100 + j).shuffle(fails)
            shown = "\n".join(
                f"- Q: {f['input'][:200]}\n  correct: "
                f"{f['reference_output']!r}; model said: {f['got'][:60]!r}"
                for f in fails[:8])
            if self.skillopt_mode:
                meta = ""
                notes = self.state.get("meta_notes", [])
                if notes:
                    meta = ("\nMeta-guidance from earlier rounds (accepted/"
                            "rejected edit patterns):\n" +
                            "\n".join(f"- {n}" for n in notes[-6:]) + "\n")
                fb = ""
                if rejects:
                    fb = ("\nPreviously REJECTED edits:\n" + "\n".join(
                        f"- {r['summary'][:160]} (won {r['w']}, lost "
                        f"{r['l']})" for r in rejects[-4:]) + "\n")
                draft = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": REFLECT_PATCH.format(
                        task=PROMPT, skill=self.state["skill"], score=score,
                        failures=shown, feedback=fb + meta)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=6000).strip()
                if len(draft) < 40:
                    continue
                text = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": REFINE_EDIT.format(
                        edit=draft, skill=self.state["skill"],
                        failures=shown, meta=meta)}],
                    kind="operator_llm", temperature=0.9,
                    seed=rnd * 100 + j + 50, max_tokens=6000).strip()
                if len(text) > 40:
                    cands.append(text)
                continue
            if self.diagnose_mode:
                diagnosis = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": DIAGNOSE.format(
                        task=PROMPT, skill=self.state["skill"], score=score,
                        failures=shown)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=6000).strip()
                if len(diagnosis) < 20:
                    continue
                text = self.bridge.chat_text(
                    [{"role": "user", "content": REPHRASE.format(
                        skill=self.state["skill"], diagnosis=diagnosis)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=1500).strip()
                if len(text) > 40:
                    cands.append(text)
                continue
            if self.patch_mode:
                fb = ""
                if rejects:
                    fb = ("\nPreviously REJECTED edits (each failed to beat "
                          "the current skill on fresh questions — do not "
                          "repeat these changes):\n" + "\n".join(
                              f"- {r['summary'][:160]} (won {r['w']}, lost "
                              f"{r['l']})" for r in rejects[-4:]) + "\n")
                prompt_text = REFLECT_PATCH.format(
                    task=PROMPT, skill=self.state["skill"], score=score,
                    failures=shown, feedback=fb)
            else:
                prompt_text = REFLECT.format(
                    task=PROMPT, skill=self.state["skill"], score=score,
                    failures=shown)
            # reasoning models spend max_tokens on HIDDEN reasoning first —
            # 1500 starved the visible skill text (observed: 1-2 usable of
            # 5-8 calls). 6000 leaves room for both.
            text = self.reflect_bridge.chat_text(
                [{"role": "user", "content": prompt_text}],
                kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                max_tokens=6000).strip()
            if len(text) > 40:
                cands.append(text)
        return cands

    fresh_n = 120   # acceptance-batch size; gate detects ~8pp at this n —
    grow_n = 150    # scale fresh_n up for strong solvers with thin margins

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        # 0) bootstrap: frozen val + initial train from unconditioned retrieval
        if not st["frozen_val"]:
            items = self.clean_fetch(400)
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:150]
            st["train"] = items[150:]
            self.save()
        # 1) grow train with failure-steered retrieval (train ONLY)
        if rnd > 0:
            st["train"].extend(self.clean_fetch(self.grow_n))
            self.save()
        # 2) evaluate incumbent on train -> failures
        train = st["train"]
        res = self.eval_on(st["skill"], train)
        fails = [dict(it, got=g) for it, (ok, g) in zip(train, res) if not ok]
        score = 1 - len(fails) / max(1, len(train))
        # 3) reflect candidates (process-only guard in prompt)
        cands = self.reflect_candidates(fails, score, n_cands, rnd)
        # 4) acceptance on a FRESH never-queried batch, paired vs incumbent
        fresh = self.clean_fetch(self.fresh_n)
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for c in cands:
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
            elif self.patch_mode or self.skillopt_mode:
                # SkillOpt-style rejected-edit buffer: feed measured outcomes
                # back so the reflector adapts its edits to this solver
                buf = self.state.setdefault("reject_buffer", [])
                summary = self.reflect_bridge.chat_text(
                    [{"role": "user", "content":
                      "In one short sentence, what did this skill edit "
                      "change relative to the original?\nORIGINAL:\n"
                      + st["skill"][:800] + "\nEDIT:\n" + c[:800]}],
                    kind="operator_llm", temperature=0.0, seed=0,
                    max_tokens=80).strip()
                buf.append({"summary": summary, "w": w, "l": l})
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0],
                                   "z": round(best_stat[1], 2)})
            st["skill"] = best
            if self.skillopt_mode:
                st.setdefault("meta_notes", []).append(
                    f"r{rnd}: accepted an edit (won +{best_stat[0]})")
        rec = {"round": rnd, "train": len(train), "train_score": round(score, 4),
               "n_cands": len(cands), "accepted": accepted,
               "margin": best_stat[0], "z": round(best_stat[1], 2)}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[v2 r{rnd}] train={len(train)} score={score:.3f} "
              f"cands={len(cands)} accepted={accepted} "
              f"margin=+{best_stat[0]} z={best_stat[1]:.2f}", flush=True)
        return rec

    def finalize(self) -> None:
        st = self.state
        # final selection on the FROZEN val — its first and only use
        cands = {"seed": initial_skill(st, SEED_SKILL), "final": st["skill"]}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        scores = {}
        for name, skill in cands.items():
            res = self.eval_on(skill, st["frozen_val"])
            scores[name] = sum(ok for ok, _ in res) / len(res)
            print(f"[final-select] {name}: {scores[name]:.3f} "
                  f"on frozen val ({len(st['frozen_val'])})", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k == "seed"))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: closed-loop v2 skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cands", type=int, default=6)
    ap.add_argument("--solver-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--solver-model", default="Qwen/Qwen3-32B")
    ap.add_argument("--reflector-base-url", default="")
    ap.add_argument("--reflector-model", default="")
    ap.add_argument("--seed-skill", type=Path, help="Frozen skill file/directory used to initialize a fresh run")
    ap.add_argument("--patch-mode", action="store_true",
                    help="SkillOpt-style minimal-edit reflection + "
                         "rejected-edit feedback buffer")
    ap.add_argument("--skillopt-mode", action="store_true",
                    help="best-effort SkillOpt replica: strong reflector "
                         "authors patch edits + reject buffer + meta notes "
                         "+ teacher self-refinement")
    ap.add_argument("--diagnose-mode", action="store_true",
                    help="reflector writes DIAGNOSIS only; the solver "
                         "rephrases its own skill (dialect-preserving)")
    ap.add_argument("--fresh-n", type=int, default=120,
                    help="acceptance-batch size (gate power: 120 detects "
                         "~8pp; 400 detects ~3pp)")
    ap.add_argument("--grow-n", type=int, default=150)
    args = ap.parse_args()
    loop = Loop(Path(args.workdir), base_url=args.solver_base_url,
                model=args.solver_model,
                reflector_base_url=args.reflector_base_url,
                reflector_model=args.reflector_model)
    if initialize_external_seed(loop.state, loop.wd, args.seed_skill):
        loop.save()
    loop.patch_mode = args.patch_mode
    loop.diagnose_mode = args.diagnose_mode
    loop.skillopt_mode = args.skillopt_mode
    loop.fresh_n = args.fresh_n
    loop.grow_n = args.grow_n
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
