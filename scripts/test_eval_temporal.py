"""Temporal expression normalization test eval — ScatterShot dataset.

Source: Wu et al. (IUI 2023) ScatterShot temporal.json (the "Temporal"
eval of Prompt2Model, arXiv 2308.12261: their finetuned model 55.2
ChrF++, gpt-3.5-turbo 30.7). Input = sentence (with [Posted: ...] date
context); output = "expr == normalized" pairs joined by " | ". Metric:
corpus ChrF++ + exact match, on a seeded 400-item held-out subset.

Usage: test_eval_temporal.py <out_dir> <label> [--skill <dir>]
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

TEST = ROOT / "data/temporal-test.json"
DEFAULT_SKILL = (
    "Extract every temporal expression from the sentence and normalize it, "
    "using the posted date as reference when given. Output pairs in the "
    'format "expression == normalized", joined by " | ", inside '
    "<answer></answer> tags.")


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
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": r["sentence"]}],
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
                f.write(json.dumps({"id": r["id"], "pred": pred[:400],
                                    "gold": r["target"]},
                                   ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))
    recs = {}
    for line in rec_path.read_text().splitlines():
        rr = json.loads(line)
        recs.setdefault(rr["id"], rr)
    ordered = [recs[r["id"]] for r in rows if r["id"] in recs]
    import sacrebleu
    chrf = sacrebleu.CHRF(word_order=2)
    score = chrf.corpus_score([r["pred"] for r in ordered],
                              [[r["gold"] for r in ordered]]).score
    def norm(s): return re.sub(r"\s+", " ", str(s)).strip().lower()
    em = sum(norm(r["pred"]) == norm(r["gold"]) for r in ordered)
    summary = {"label": args.label, "chrf_pp": round(score, 2),
               "em": round(em / len(ordered), 4), "n": len(ordered)}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
