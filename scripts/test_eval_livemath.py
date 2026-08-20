"""LiveBench-Math test eval — the CONFIRMATORY math test.

AIME motivated the difficulty-filter design (dev benchmark, disclosed);
LiveBench-Math was never used for any design decision, so it carries the
clean claim. Loads livebench/math, keeps rows with a non-empty exact
ground_truth, seeded sample. Match: normalized exact (numeric-aware).

Usage: test_eval_livemath.py <out_dir> <label> [--skill <dir>] [--n 250]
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

from test_eval_math import extract_answer  # noqa: E402

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

TEST_CACHE = ROOT / "data/livemath-test.json"
DEFAULT_SKILL = ("Solve the math problem. Reason step by step, then give "
                 "your final answer inside <answer></answer> tags.")


def load_test(n: int) -> list[dict]:
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())[:n]
    import subprocess

    from prompt2skill.agents.tools import _worker_python
    worker = (
        "import json, random\n"
        "from datasets import load_dataset\n"
        "ds = load_dataset('livebench/math', split='test')\n"
        "rows = []\n"
        "for i, r in enumerate(ds):\n"
        "    gt = str(r.get('ground_truth', '')).strip()\n"
        "    q = str(r.get('turns', [''])[0] if r.get('turns') else"
        " r.get('question', '')).strip()\n"
        "    if gt and q and len(gt) < 80:\n"
        "        rows.append({'id': f'lm-{i}', 'problem': q, 'answer': gt})\n"
        "random.Random(0).shuffle(rows)\n"
        f"print(json.dumps(rows[:{n}], ensure_ascii=False))\n")
    r = subprocess.run([_worker_python(), "-c", worker], capture_output=True,
                       text=True, timeout=900)
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("["):
            rows = json.loads(line)
            TEST_CACHE.parent.mkdir(exist_ok=True)
            TEST_CACHE.write_text(json.dumps(rows, ensure_ascii=False))
            return rows[:n]
    raise RuntimeError("test load failed: " + r.stderr[-300:])


def lm_match(gold: str, pred: str) -> bool:
    def norm(x: str) -> str:
        x = str(x).strip().strip("$ ")
        x = re.sub(r"\\(left|right|,|;|!)", "", x)
        x = re.sub(r"\s+", "", x)
        return x.lstrip("0") or "0" if x.replace(".", "").isdigit() else x
    g, p = norm(gold), norm(pred)
    if g == p:
        return True
    try:
        return abs(float(g) - float(p)) < 1e-6
    except ValueError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=7000)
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
    print(f"{args.label}: {len(todo)} problems ({len(done)} done)")
    import threading
    lock = threading.Lock()

    def one(r: dict) -> None:
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": r["problem"]}],
                kind="rollout", temperature=0.0, seed=0,
                max_tokens=args.max_tokens)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        pred = extract_answer(resp)
        passed = lm_match(r["answer"], pred)
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "passed": passed,
                                    "pred": pred[:60],
                                    "gold": r["answer"][:60]}) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))
    recs = [json.loads(l) for l in rec_path.read_text().splitlines()]
    seen: dict[str, bool] = {}
    for r in recs:
        seen.setdefault(r["id"], bool(r["passed"]))
    p, n = sum(seen.values()), len(seen)
    lo, hi = wilson_interval(p, n)
    summary = {"label": args.label, "test_pass_rate": round(p / n, 4), "n": n,
               "wilson90": [round(lo, 3), round(hi, 3)]}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
