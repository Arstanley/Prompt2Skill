"""LegalBench test eval with the official LegalBench metrics.

Mirrors test_eval_temporal.py: the skill is the system message, the item
input the user message, temperature 0, seed 0, and the last
<answer></answer> block (or the whole reply) is the prediction.
Metrics follow HazyResearch/legalbench evaluation.py:
  - definition_extraction: stemmed match against any comma-separated answer
  - classification tasks:  balanced accuracy of normalized exact match
Plain accuracy is reported as a secondary metric.

Usage: test_eval_legalbench.py <out_dir> <label> --task <task> [--skill <dir>]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

TASKS = ("definition_extraction", "function_of_decision_section",
         "canada_tax_court_outcomes")


def normalize(text: str, stem: bool) -> str:
    text = str(text).translate(str.maketrans("", "", string.punctuation))
    text = text.strip().lower()
    if stem:
        from nltk.stem import PorterStemmer
        text = PorterStemmer().stem(text)
    return text


def score(task: str, preds: list[str], golds: list[str]) -> dict:
    if task == "definition_extraction":
        ok = []
        for p, g in zip(preds, golds):
            answers = [normalize(a, True) for a in g.split(",")]
            ok.append(any(normalize(x, True) in answers for x in p.split(",")))
        acc = sum(ok) / len(ok)
        return {"metric": "stemmed_match_accuracy", "score": acc, "accuracy": acc}
    from sklearn.metrics import balanced_accuracy_score
    ng = [normalize(g, False) for g in golds]
    npred = [normalize(p, False) for p in preds]
    return {"metric": "balanced_accuracy",
            "score": float(balanced_accuracy_score(ng, npred)),
            "accuracy": sum(a == b for a, b in zip(ng, npred)) / len(ng)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from prompt2skill.operators.gepa_op import _split_frontmatter
    _, skill = _split_frontmatter((Path(args.skill) / "SKILL.md").read_text(encoding="utf-8"))
    rows = json.loads((ROOT / f"data/e3/legalbench-{args.task}-test.json").read_text())
    local = "127.0.0.1" in args.llm_base_url or "localhost" in args.llm_base_url
    key = "EMPTY" if local else (os.environ.get("P2S_AGENT_API_KEY")
                                 or os.environ.get("P2S_DATA_AGENT_API_KEY") or "EMPTY")
    bridge = LLMBridge(LLMConfig(base_url=args.llm_base_url, model=args.llm_model,
                                 api_key=key, vllm_extras=local, timeout_s=900),
                       BudgetLedger(out / f"{args.label}-budget.jsonl"))
    rec_path = out / f"{args.label}-records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.label}: {len(todo)} items ({len(done)} done)", flush=True)
    lock = threading.Lock()

    def one(r: dict) -> None:
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": r["input"]}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=1500)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        pred = (m[-1] if m else resp).strip()
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "pred": pred[:400], "gold": r["answer"],
                                    "raw_tail": resp[-300:]}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))
    recs = {}
    for line in rec_path.read_text().splitlines():
        rr = json.loads(line)
        recs.setdefault(rr["id"], rr)
    ordered = [recs[r["id"]] for r in rows if r["id"] in recs]
    summary = {"label": args.label, "task": args.task, "n": len(ordered),
               **score(args.task, [r["pred"] for r in ordered], [r["gold"] for r in ordered])}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
