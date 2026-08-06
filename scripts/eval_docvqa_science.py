"""Evaluate a skill on the DocVQA-2026 science subset (papers + posters).

Protocol: all document pages (resized) + question go to the VL solver in one
chat; answer extracted from <answer></answer> tags when present. Scoring is
ANLS (threshold 0.5) plus the benchmark's exact-'Unknown' rule. n=20 (the
entire public science subset), so intervals are wide — demonstration scale.

Usage: eval_docvqa_science.py <out_dir> <label> [--skill <dir>]
       [--llm-base-url http://127.0.0.1:8001/v1]
       [--llm-model Qwen/Qwen2.5-VL-32B-Instruct]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

QA = ROOT / "data/docvqa2026-science/qa.json"

DEFAULT_SKILL = ("Answer the question based on the document images. Only "
                 "provide answers found directly within the document. If the "
                 "question is unanswerable given the provided images, respond "
                 "exactly: Unknown. Reply with only the answer, inside "
                 "<answer></answer> tags.")


def _anls(gold: str, pred: str) -> float:
    """Standard ANLS: 1 - normalized Levenshtein, floored at 0 below 0.5."""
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


def _img_b64(path: str, max_dim: int = 840) -> str:
    from PIL import Image
    img = Image.open(path)
    if max(img.size) > max_dim:
        r = max_dim / max(img.size)
        img = img.resize((int(img.width * r), int(img.height * r)))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def solve(bridge, skill: str, question: str, pages: list[str],
          max_pages: int = 44) -> str:
    # adaptive resolution: spend the context budget on fewer pages
    n = min(len(pages), max_pages)
    dim = 2000 if n <= 2 else 1400 if n <= 8 else 1000 if n <= 20 else 720
    content = [{"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,"
                              + _img_b64(p, max_dim=dim)}}
               for p in pages[:max_pages]]
    content.append({"type": "text", "text": question})
    resp = bridge.chat_text(
        [{"role": "system", "content": skill},
         {"role": "user", "content": content}],
        kind="rollout", temperature=0.0, max_tokens=400)
    m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
    return (m[-1] if m else resp).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-VL-32B-Instruct")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skill = DEFAULT_SKILL
    if args.skill:
        from prompt2skill.operators.gepa_op import _split_frontmatter
        _, skill = _split_frontmatter(
            (Path(args.skill) / "SKILL.md").read_text(encoding="utf-8"))
    rows = json.loads(QA.read_text(encoding="utf-8"))
    ledger = BudgetLedger(out / f"{args.label}-budget.jsonl")
    bridge = LLMBridge(LLMConfig(base_url=args.llm_base_url,
                                 model=args.llm_model, api_key="EMPTY",
                                 vllm_extras=False, timeout_s=900), ledger)
    recs = []
    for r in rows:
        pred = solve(bridge, skill, r["question"], r["pages"])
        gold = r["answer"]
        if gold.strip().lower() == "unknown" or pred.strip().lower() == "unknown":
            score = 1.0 if gold.strip().lower() == pred.strip().lower() else 0.0
        else:
            score = _anls(gold, pred)
        recs.append({"question_id": r["question_id"], "category": r["category"],
                     "gold": gold, "pred": pred[:200], "anls": round(score, 3)})
        print(f"  {r['question_id']}: anls={score:.2f} "
              f"gold={gold[:40]!r} pred={pred[:40]!r}", flush=True)
    mean = sum(x["anls"] for x in recs) / len(recs)
    by_cat = {}
    for c in ("science_paper", "science_poster"):
        sub = [x["anls"] for x in recs if x["category"] == c]
        by_cat[c] = round(sum(sub) / len(sub), 4) if sub else None
    summary = {"label": args.label, "anls": round(mean, 4), "n": len(recs),
               "by_category": by_cat}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    (out / f"{args.label}-records.json").write_text(
        json.dumps(recs, ensure_ascii=False, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
