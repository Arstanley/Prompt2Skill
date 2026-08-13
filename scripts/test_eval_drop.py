"""DROP test eval: 1000-question sample of the validation split.

Discrete reasoning over paragraphs (spans, numbers, dates). Gold =
answers_spans.spans (multi-span golds joined and also matched
individually). Metrics: normalized EM against any gold form + token-F1.
Resume-safe. Simplification vs the official multi-span set-match is noted
in the report.

Usage: test_eval_drop.py <out_dir> <label> [--skill <dir>] [--n 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from test_eval_squad import extract_answer, squad_norm, token_f1  # noqa: E402

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

TEST_CACHE = ROOT / "data/drop-test.json"
DEFAULT_SKILL = ("Answer the question. Reply with only the answer, inside "
                 "<answer></answer> tags.")


def load_test(n: int) -> list[dict]:
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())[:n]
    import subprocess

    from prompt2skill.agents.tools import _worker_python
    worker = (
        "import json, random\n"
        "from datasets import load_dataset\n"
        "ds = load_dataset('ucinlp/drop', split='validation')\n"
        "idx = list(range(len(ds)))\n"
        "random.Random(0).shuffle(idx)\n"
        "rows = []\n"
        "for i in idx:\n"
        "    r = ds[i]\n"
        "    spans = [s for s in r['answers_spans']['spans'] if s.strip()]\n"
        "    if not spans: continue\n"
        "    golds = list(dict.fromkeys(spans + ([' '.join(spans)] if"
        " len(spans) > 1 else [])))\n"
        "    rows.append({'id': r['query_id'], 'passage': r['passage'],\n"
        "                 'question': r['question'], 'answers': golds})\n"
        f"    if len(rows) >= {n}: break\n"
        "print(json.dumps(rows, ensure_ascii=False))\n")
    r = subprocess.run([_worker_python(), "-c", worker], capture_output=True,
                       text=True, timeout=900)
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("["):
            rows = json.loads(line)
            TEST_CACHE.parent.mkdir(exist_ok=True)
            TEST_CACHE.write_text(json.dumps(rows, ensure_ascii=False))
            return rows[:n]
    raise RuntimeError("test load failed: " + r.stderr[-300:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=8)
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
                                 vllm_extras=local, timeout_s=600), ledger)
    rec_path = out / f"{args.label}-records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.label}: {len(todo)} questions ({len(done)} done)")
    import threading
    lock = threading.Lock()

    def one(r: dict) -> None:
        user = f"Passage:\n{r['passage']}\n\nQuestion: {r['question']}"
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": user}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=1500)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        pred = extract_answer(resp)
        em = any(squad_norm(g) == squad_norm(pred) for g in r["answers"])
        f1 = max(token_f1(g, pred) for g in r["answers"])
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "em": em,
                                    "f1": round(f1, 4), "pred": pred[:60],
                                    "gold": r["answers"][0][:60]}) + "\n")

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(one, todo))
    recs = [json.loads(l) for l in rec_path.read_text().splitlines()]
    seen: dict[str, dict] = {}
    for r in recs:
        seen.setdefault(r["id"], r)
    n = len(seen)
    em = sum(r["em"] for r in seen.values()) / n
    f1 = sum(r["f1"] for r in seen.values()) / n
    lo, hi = wilson_interval(sum(r["em"] for r in seen.values()), n)
    summary = {"label": args.label, "em": round(em, 4), "f1": round(f1, 4),
               "n": n, "em_wilson90": [round(lo, 3), round(hi, 3)]}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
