"""Question-only SearchQA test eval (context stripped).

The revised framing: the user asked for a Jeopardy-question answerer, so the
skill is evaluated on the benchmark's questions ALONE — the retrieval context
is an artifact of SearchQA's construction, not of the user's task. EM against
the benchmark's gold answers (any of them, normalized containment).

Usage: test_eval_qa_qonly.py <out_dir> <label> [--skill <dir>] [--n 1400]
Resume-safe; omit --skill for the direct baseline.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.bench.skillopt_envs import SearchQAAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402


def _norm(s: str) -> str:
    import string
    s = str(s).lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-32B")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    skill_body = ("Answer the question. Reply with only the answer, inside "
                  "<answer></answer> tags.")
    if args.skill:
        from prompt2skill.operators.gepa_op import _split_frontmatter
        _, skill_body = _split_frontmatter(
            (Path(args.skill) / "SKILL.md").read_text(encoding="utf-8"))

    ad = SearchQAAdapter()
    test_ids = ad.split_ids()["test"][:args.n]
    tasks = {t.task_id: t for t in ad.discover() if t.task_id in set(test_ids)}
    ledger = BudgetLedger(out / f"{args.label}-budget.jsonl")
    import os
    local = "127.0.0.1" in args.llm_base_url or "localhost" in args.llm_base_url
    key = "EMPTY" if local else (os.environ.get("P2S_AGENT_API_KEY")
                                 or os.environ.get("P2S_DATA_AGENT_API_KEY")
                                 or "EMPTY")
    bridge = LLMBridge(LLMConfig(base_url=args.llm_base_url,
                                 model=args.llm_model, api_key=key,
                                 vllm_extras=local), ledger)

    rec_path = out / f"{args.label}-records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["task_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [tid for tid in test_ids if tid not in done]
    print(f"{args.label}: {len(todo)} questions to run ({len(done)} done)")

    import threading
    lock = threading.Lock()

    def one(tid: str) -> None:
        item = ad.item(tid)
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill_body},
                 {"role": "user", "content": str(item["question"])}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=300)
        except Exception as e:  # per-item hard errors (content filters etc.)
            if "content filter" in str(e).lower() or "400" in str(e)[:40]:
                resp = "[blocked]"
            else:
                raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = _norm(m[-1] if m else resp)
        golds = [g for g in map(_norm, item.get("answers", [])) if g]
        passed = any(g == got or g in got for g in golds)
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"task_id": tid, "passed": passed,
                                    "got": got[:120]}) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))

    rows = [json.loads(l) for l in rec_path.read_text().splitlines()]
    seen: dict[str, bool] = {}
    for r in rows:
        seen.setdefault(r["task_id"], bool(r["passed"]))
    p, n = sum(seen.values()), len(seen)
    lo, hi = wilson_interval(p, n)
    summary = {"label": args.label, "test_pass_rate": p / n if n else None,
               "n": n, "wilson90": [round(lo, 3), round(hi, 3)],
               "condition": "question-only"}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
