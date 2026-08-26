"""MCoNaLa (ja) test eval — Japanese NL -> Python snippet, ChrF++.

Comparison target: Prompt2Model (arXiv 2308.12261) Table 1 — their
finetuned model 13.1 ChrF++, gpt-3.5-turbo 37.3, on this same 210-item
ja test set. Metric: corpus ChrF++ (sacrebleu CHRF word_order=2), plus
snippet exact match as a secondary.

Usage: test_eval_mconala.py <out_dir> <label> [--skill <dir>]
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

TEST_CACHE = ROOT / "data/mconala-ja-test.json"
DEFAULT_SKILL = ("Write the single Python code snippet that does what the "
                 "Japanese instruction describes. Output only the snippet, "
                 "inside <answer></answer> tags.")


def load_test() -> list[dict]:
    if TEST_CACHE.exists():
        return json.loads(TEST_CACHE.read_text())
    import subprocess

    from prompt2skill.agents.tools import _worker_python
    worker = (
        "import json\n"
        "from huggingface_hub import hf_hub_download\n"
        "p = hf_hub_download('neulab/mconala', 'ja_test.json',"
        " repo_type='dataset')\n"
        "rows = json.load(open(p))\n"
        "out = [{'id': f\"mc-{r['question_id']}-{i}\","
        " 'intent': r.get('rewritten_intent') or r['intent'],"
        " 'snippet': r['snippet']} for i, r in enumerate(rows)]\n"
        "print(json.dumps(out, ensure_ascii=False))\n")
    r = subprocess.run([_worker_python(), "-c", worker], capture_output=True,
                       text=True, timeout=600)
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("["):
            rows = json.loads(line)
            TEST_CACHE.write_text(json.dumps(rows, ensure_ascii=False))
            return rows
    raise RuntimeError("mconala load failed: " + r.stderr[-300:])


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
    print(f"{args.label}: {len(todo)} items ({len(done)} done)")
    import threading
    lock = threading.Lock()

    def one(r: dict) -> None:
        try:
            resp = bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": r["intent"]}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=2000)
        except Exception as e:
            if "400" in str(e)[:40] or "content filter" in str(e).lower():
                resp = ""
            else:
                raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        pred = (m[-1] if m else resp).strip().strip("`")
        pred = re.sub(r"^python\n", "", pred)
        with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "pred": pred[:500],
                                    "gold": r["snippet"]},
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
    def norm(s): return re.sub(r"\s+", " ", s).strip()
    em = sum(norm(r["pred"]) == norm(r["gold"]) for r in ordered)
    lo, hi = wilson_interval(em, len(ordered))
    summary = {"label": args.label, "chrf_pp": round(score, 2),
               "em": round(em / len(ordered), 4), "n": len(ordered)}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
