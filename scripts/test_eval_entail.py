"""Textual Entailment test eval — DS-Agent/AutoML-Agent's exact dataset.

Source: DS-Agent benchmark (arXiv 2402.17453) textual-entailment task
(Kaggle-derived 3-class NLI; text1/text2, labels 0=entailment 1=neutral
2=contradiction). Comparison: AutoML-Agent (arXiv 2410.02958) trained
model 0.803 accuracy; human models 0.664. We eval a seeded n=2000 subset
of their 4908-row test.csv.

Usage: test_eval_entail.py <out_dir> <label> [--skill <dir>]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

TEST = ROOT / "data/te-test.json"
CLASSES = {"entailment": 0, "neutral": 1, "contradiction": 2}
DEFAULT_SKILL = ("Given two sentences, decide whether the second follows "
                 "from the first (entailment), contradicts it "
                 "(contradiction), or neither (neutral). Reply with one "
                 "word inside <answer></answer> tags.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-32B")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skill = DEFAULT_SKILL
    if args.skill:
        from prompt2skill.operators.gepa_op import _split_frontmatter
        _, skill = _split_frontmatter(
            (Path(args.skill) / "SKILL.md").read_text(encoding="utf-8"))
    rows = json.loads(TEST.read_text())
    ledger = BudgetLedger(out / f"{args.label}-budget.jsonl")
    import os
    local = "127.0.0.1" in args.llm_base_url or "localhost" in args.llm_base_url
    key = "EMPTY" if local else (os.environ.get("P2S_AGENT_API_KEY")
                                 or os.environ.get("P2S_DATA_AGENT_API_KEY")
                                 or "EMPTY")
    bridge = LLMBridge(LLMConfig(base_url=args.llm_base_url,
                                 model=args.llm_model, api_key=key,
                                 vllm_extras=local, timeout_s=900), ledger)
    rec_path = out / f"{args.label}-records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.label}: {len(todo)} items ({len(done)} done)")
    import threading
    lock = threading.Lock()

    def one(r: dict) -> None:
        user = f"Sentence 1: {r['text1']}\n\nSentence 2: {r['text2']}"
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": user}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=1200)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        pred = (m[-1] if m else resp).strip().lower()
        got = next((v for k, v in (("entail", 0), ("neutral", 1),
                                   ("contradict", 2)) if k in pred), -1)
        ok = got == r["label"]
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "passed": ok,
                                    "pred": pred[:40],
                                    "gold": r["label"]}) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))
    seen = {}
    for line in rec_path.read_text().splitlines():
        rr = json.loads(line)
        seen.setdefault(rr["id"], bool(rr["passed"]))
    p, n = sum(seen.values()), len(seen)
    lo, hi = wilson_interval(p, n)
    summary = {"label": args.label, "test_pass_rate": round(p / n, 4),
               "n": n, "wilson90": [round(lo, 3), round(hi, 3)]}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
