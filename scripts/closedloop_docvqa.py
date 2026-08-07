"""Closed-loop v2 recipe for DocVQA-2026 science subset (vision QA).

User prompt (verbatim, the entire interface):
  "I want a skill that answers questions based on Science Papers and Science
   Posters. Only provide answers found directly within the document. Only
   provide answers found directly within the document. If the question is
   unanswerable given the provided image, the response must be exactly:
   'Unknown'."

Same skeleton as closedloop_qa_v2: frozen val (used once, final selection),
fresh-batch acceptance, process-only reflection, failure-steered data rounds.
DocVQA specifics: the data agent COLLECTS real paper/poster VQA online
(fetch_hf_rows_with_images saves image columns as workspace files); items are
{question, answer, files:[images]}; the solver is a VL model on :8001; pass =
ANLS >= 0.5 (with the exact-'Unknown' rule).

Usage: closedloop_docvqa.py <workdir> [--rounds 3] [--cands 4]
       [--solver-model Qwen/Qwen2.5-VL-32B-Instruct]
"""
from __future__ import annotations

import argparse
import base64
import io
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

PROMPT = ('I want a skill that answers questions based on Science Papers and '
          'Science Posters. Only provide answers found directly within the '
          'document. If the question is unanswerable given the provided '
          'image, the response must be exactly: "Unknown".')

SEED_SKILL = ("Answer the question based on the document images. Only "
              "provide answers found directly within the document. If the "
              "question is unanswerable given the provided images, respond "
              "exactly: Unknown. Reply with only the answer, inside "
              "<answer></answer> tags.")

REFLECT = """You are refining the SYSTEM PROMPT (skill) of a vision model
that answers questions about science papers and science posters (document
images). Task: {task}

CURRENT SKILL:
---
{skill}
---
ANLS-pass rate on held-out real VQA items: {score:.0%}.

Failures (question, correct answer, model's wrong answer):
{failures}

Write an IMPROVED complete skill. STRICT RULES:
- Allowed: PROCESS instructions — how to locate the relevant region (tables,
  captions, axes, headers), how to read dense/small text carefully, how to
  distinguish similar numbers/labels, when to answer 'Unknown' (evidence
  actually absent) vs keep looking, answer granularity (exact string from
  the document, units, no elaboration), output format.
- FORBIDDEN: rules naming specific papers/topics/figures from the examples;
  rules must help THOUSANDS of unseen documents.
Keep it under 40 lines. Output ONLY the new skill text."""


def _anls(gold: str, pred: str) -> float:
    g, p = gold.strip().lower(), pred.strip().lower()
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    m, n = len(g), len(p)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1,
                        prev + (g[i - 1] != p[j - 1]))
            prev = cur
    sim = 1 - dp[n] / max(m, n)
    return sim if sim >= 0.5 else 0.0


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def _img_b64(path: str, max_dim: int) -> str:
    from PIL import Image
    img = Image.open(path)
    if max(img.size) > max_dim:
        r = max_dim / max(img.size)
        img = img.resize((int(img.width * r), int(img.height * r)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


class VLoop:
    def __init__(self, wd: Path, model: str):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        self.bridge = LLMBridge(
            LLMConfig(base_url="http://127.0.0.1:8001/v1", model=model,
                      api_key="EMPTY", vllm_extras=False, timeout_s=900),
            self.ledger)
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "skill": SEED_SKILL, "train": [],
                       "frozen_val": [], "accepted": [], "session": 0,
                       "failures": [], "history": []})
        self.test_norms = {
            _norm(r["question"]) for r in
            json.loads((ROOT / "data/docvqa2026-science/qa.json").read_text())}

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    # ---------- data collection (the general data agent) ----------

    def collect(self, n_target: int, feedback: str) -> list[dict]:
        import os

        from smolagents import CodeAgent

        from prompt2skill.agents.frontier import agent_model
        from prompt2skill.agents.tools import ALL_TOOLS
        from prompt2skill.harness.loader import load_agent

        agent_def = load_agent("data-agent")
        new_items: list[dict] = []
        while len(new_items) < n_target and self.state["session"] < 30:
            s = self.state["session"]
            ws = self.wd / f"data-{s}"
            if not (ws / "items.jsonl").exists():
                ws.mkdir(parents=True, exist_ok=True)
                os.environ["P2S_WORKSPACE"] = str(ws)
                (ws / "item_contract.json").write_text(
                    json.dumps({"min_input_chars": 10, "require_files": True}))
                task = (
                    f"TASK SPEC: the user wants: {PROMPT}\n\n"
                    "COLLECT REAL vision-QA data for this task: question-"
                    "answer pairs grounded in images of scientific papers "
                    "and scientific posters. PREFERRED source: CONSTRUCT "
                    "from real documents — find real papers/posters "
                    "(web_search for arXiv links etc.), render pages with "
                    "fetch_pdf_pages, then write fine-grained questions "
                    "answerable strictly from what is VISIBLE on the pages "
                    "(table values, figure labels, axis numbers, section "
                    "facts), with the exact answer text present on the "
                    "page. Also acceptable: existing vision-QA datasets "
                    "(search_hf_datasets; peek schemas with "
                    "peek_hf_dataset; then bulk-fetch with "
                    "fetch_hf_rows_with_images which saves the images into "
                    "your workspace and returns their paths).\n"
                    "IF no existing dataset matches the task's DOCUMENT "
                    "CHANNEL (dense multi-page papers, poster-style single "
                    "pages), CONSTRUCT items from real documents instead: "
                    "fetch real papers/posters as rendered page images with "
                    "fetch_pdf_pages (e.g. arXiv PDF urls found via "
                    "web_search), then write questions answerable strictly "
                    "from what is VISIBLE on those pages (fine-grained: "
                    "table values, figure labels, section facts), with the "
                    "exact answer text present on the page. Prefer real "
                    "retrieved QA when it fits; construct when the channel "
                    "demands it.\n"
                    f"ANTI-REDUNDANCY: earlier sessions already harvested "
                    f"the early rows of the obvious datasets. When bulk-"
                    f"fetching, use skip={s * 60} or higher, or a DIFFERENT "
                    "dataset, or construction — if your delivered items get "
                    "rejected as duplicates, you are re-fetching known "
                    "regions; change region or source immediately.\n"
                    f"Deliver {n_target + 4} items via add_items as "
                    '{"id", "input": "<the question>", "reference_output": '
                    '"<the answer>", "files": [<the saved image paths for '
                    "this item>]}. The \"files\" list must contain the "
                    "EXACT paths returned by fetch_hf_rows_with_images "
                    "(image_paths) for that row — items without images are "
                    "rejected. Deliver incrementally as you go."
                    + (f"\n{feedback}" if feedback else ""))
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
                    print(f"[collect s{s}] session error: {e}", flush=True)
                try:
                    self.ledger.record(
                        "datagen_llm", f"dv-{s}", 0.0,
                        input_tokens=int(agent.monitor.total_input_token_count),
                        output_tokens=int(agent.monitor.total_output_token_count))
                except Exception:
                    pass
            self.state["session"] = s + 1
            self.save()
            # idempotent rescan of ALL sessions: stranded deliveries from
            # earlier reader bugs/crashes are recovered automatically
            for sess_ws in sorted(self.wd.glob("data-*")):
                self._absorb_session(sess_ws, new_items)
            print(f"[collect s{s}] total new this call: {len(new_items)}",
                  flush=True)
        return new_items

    def _absorb_session(self, ws: Path, new_items: list[dict]) -> None:
            jl = ws / "items.jsonl"
            if not jl.exists():
                return
            seen = {i["input"][:100] for i in
                    (self.state["train"] + self.state["frozen_val"]
                     + new_items)}
            for line in jl.read_text(encoding="utf-8").splitlines():
                try:
                    it = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = str(it.get("input", ""))
                if not q or q[:100] in seen:
                    continue
                if any(_norm(q)[-80:] in t or t[-80:] in _norm(q)
                       for t in self.test_norms if t):
                    continue
                imgs = []
                IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
                for f in it.get("files", []):
                    if not str(f).lower().endswith(IMG_EXT):
                        continue
                    for cand in (Path(str(f)), ws / str(f),
                                 ws / "files" / str(it["id"]) / str(f)):
                        if cand.exists():
                            imgs.append(str(cand))
                            break
                if not imgs:
                    continue
                seen.add(q[:100])
                new_items.append({"id": f"{ws.name}-{it['id']}", "input": q,
                                  "reference_output":
                                      str(it.get("reference_output", "")),
                                  "images": imgs})

    # ---------- solving ----------

    def solve(self, skill: str, it: dict) -> tuple[bool, str]:
        imgs = it["images"][:12]
        try:
            content_probe = [_img_b64(p, 64) for p in imgs[:1]]
        except Exception:
            return False, "[bad-image]"
        dim = 2000 if len(imgs) <= 2 else 1200
        content = [{"type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,"
                                  + _img_b64(p, dim)}} for p in imgs]
        content.append({"type": "text", "text": it["input"]})
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": content}],
                kind="rollout", temperature=0.0, max_tokens=400)
        except Exception as e:
            if "400" in str(e)[:40]:
                return False, "[error]"
            raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = (m[-1] if m else resp).strip()
        gold = it["reference_output"]
        if gold.strip().lower() == "unknown" or got.strip().lower() == "unknown":
            return gold.strip().lower() == got.strip().lower(), got
        return _anls(gold, got) >= 0.5, got

    def eval_on(self, skill: str, items: list[dict]) -> list[tuple[bool, str]]:
        with ThreadPoolExecutor(6) as ex:
            return list(ex.map(lambda it: self.solve(skill, it), items))

    # ---------- rounds ----------

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        if not st["frozen_val"]:
            items = self.collect(70, "")
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:30]
            st["train"] = items[30:]
            self.save()
        fb = ""
        if st["failures"]:
            shown = "\n".join(
                f"- Q: {f['input'][:150]} (correct: "
                f"{f['reference_output'][:40]!r}; model said "
                f"{f['got'][:40]!r})" for f in st["failures"][:8])
            fb = ("FAILURE FEEDBACK: the current skill fails items like:\n"
                  + shown + "\nCollect MORE real VQA items with a similar "
                  "profile (dense figures/tables, fine-grained reading).")
        st["train"].extend(self.collect(20, fb))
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
                f"- Q: {f['input'][:180]}\n  correct: "
                f"{f['reference_output'][:60]!r}; model said: "
                f"{f['got'][:60]!r}" for f in fails[:8])
            text = self.bridge.chat_text(
                [{"role": "user", "content": REFLECT.format(
                    task=PROMPT, skill=st["skill"], score=score,
                    failures=shown)}],
                kind="operator_llm", temperature=0.9,
                max_tokens=1500).strip()
            if len(text) > 40:
                cands.append(text)
        fresh = self.collect(16, fb)
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for k, c in enumerate(cands):
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            print(f"[dv r{rnd} cand{k}] +{w}/-{l} z={z:.2f}", flush=True)
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0]})
            st["skill"] = best
        st["train"].extend(fresh)
        st["history"].append({"round": rnd, "train": len(st["train"]),
                              "score": round(score, 3),
                              "accepted": accepted,
                              "margin": best_stat[0]})
        st["round"] = rnd + 1
        self.save()
        print(f"[dv r{rnd}] train={len(st['train'])} score={score:.3f} "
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
            print(f"[dv final-select] {name}: {scores[name]:.3f} on "
                  f"{len(st['frozen_val'])} frozen", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k == "seed"))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: docvqa closed-loop skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--solver-model", default="Qwen/Qwen2.5-VL-32B-Instruct")
    args = ap.parse_args()
    loop = VLoop(Path(args.workdir), args.solver_model)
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
