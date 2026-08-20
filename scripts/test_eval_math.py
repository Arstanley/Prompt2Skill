"""AIME test eval: 120 held-out problems (AIMO-validation 90 + AIME-2025 30).

Skill = system prompt; the model reasons then answers in <answer></answer>
(or \\boxed{}). Scoring: integer-normalized exact match (AIME answers are
integers 0-999). Resume-safe.

Usage: test_eval_math.py <out_dir> <label> [--skill <dir>] [--concurrency 8]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

TEST_CACHE = ROOT / "data/aime-test.json"
DEFAULT_SKILL = ("Solve the math problem. Reason step by step, then give "
                 "your final answer inside <answer></answer> tags.")


def load_test() -> list[dict]:
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())
    import subprocess
    from prompt2skill.agents.tools import _worker_python
    worker = (
        "import json\n"
        "from datasets import load_dataset\n"
        "rows = []\n"
        "for i, r in enumerate(load_dataset('AI-MO/aimo-validation-aime',"
        " split='train')):\n"
        "    rows.append({'id': f'aimo-{i}', 'problem': r['problem'],"
        " 'answer': str(r['answer'])})\n"
        "for i, r in enumerate(load_dataset('math-ai/aime25',"
        " split='test')):\n"
        "    rows.append({'id': f'a25-{i}', 'problem': r['problem'],"
        " 'answer': str(r['answer'])})\n"
        "print(json.dumps(rows, ensure_ascii=False))\n")
    r = subprocess.run([_worker_python(), "-c", worker], capture_output=True,
                       text=True, timeout=600)
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("["):
            rows = json.loads(line)
            TEST_CACHE.parent.mkdir(exist_ok=True)
            TEST_CACHE.write_text(json.dumps(rows, ensure_ascii=False,
                                             indent=1))
            return rows
    raise RuntimeError("test load failed: " + r.stderr[-300:])


def extract_answer(resp: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
    if m:
        return m[-1].strip()
    b = re.findall(r"\\boxed\{([^{}]+)\}", resp)
    if b:
        return b[-1].strip()
    tail = resp.strip().splitlines()
    return tail[-1].strip() if tail else ""


def math_match(gold: str, pred: str) -> bool:
    def norm(x: str) -> str:
        x = re.sub(r"[\s$,]", "", str(x))
        x = x.lstrip("0") or "0"
        return x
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
    rows = load_test()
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
        passed = math_match(r["answer"], pred)
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "passed": passed,
                                    "pred": pred[:60],
                                    "gold": r["answer"]}) + "\n")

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
