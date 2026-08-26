"""Ecommerce Text classification test eval — accuracy over 4 categories.

Comparison target: AutoML-Agent (arXiv 2410.02958) — their trained model
0.971 accuracy (human models 0.935) on the Kaggle Ecommerce Text dataset
(4 classes). We evaluate on a seeded n=1000 sample of the HF mirror's
test split (Duyacquy/Ecommerce_text).

Usage: test_eval_ecom.py <out_dir> <label> [--skill <dir>] [--n 1000]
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

TEST_CACHE = ROOT / "data/ecom-test.json"
LABELS = ["Electronics", "Household", "Books", "Clothing & Accessories"]
DEFAULT_SKILL = ("Classify the product description into exactly one of: "
                 "Electronics, Household, Books, Clothing & Accessories. "
                 "Reply with the category inside <answer></answer> tags.")


def load_test(n: int) -> list[dict]:
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())[:n]
    import subprocess

    from prompt2skill.agents.tools import _worker_python
    worker = (
        "import json, random\n"
        "from datasets import load_dataset\n"
        "ds = load_dataset('Duyacquy/Ecommerce_text', split='test')\n"
        "rows = [{'id': f'ec-{i}', 'text': r['text'][:4000],"
        " 'label': r['label']} for i, r in enumerate(ds)"
        " if str(r.get('text', '')).strip()]\n"
        "random.Random(0).shuffle(rows)\n"
        f"open('{TEST_CACHE}', 'w').write("
        f"json.dumps(rows[:{n}], ensure_ascii=False))\n")
    r = subprocess.run([_worker_python(), "-c", worker.replace(
        "{TEST_CACHE}", str(TEST_CACHE)).replace("{n}", str(n))],
        capture_output=True, text=True, timeout=900)
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())[:n]
    raise RuntimeError("ecom load failed: " + r.stderr[-300:])


def match_label(gold: str, pred: str) -> bool:
    p = pred.strip().lower()
    g = gold.strip().lower()
    if g == p:
        return True
    # containment, but only if no OTHER label is also contained
    others = [l.lower() for l in LABELS if l.lower() != g]
    return g in p and not any(o in p for o in others)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--n", type=int, default=1000)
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
    rows = load_test(args.n)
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
                 {"role": "user", "content": r["text"]}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=1200)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        pred = (m[-1] if m else resp).strip()
        ok = match_label(r["label"], pred)
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "passed": ok,
                                    "pred": pred[:60], "gold": r["label"]},
                                   ensure_ascii=False) + "\n")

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
