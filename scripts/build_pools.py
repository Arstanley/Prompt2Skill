"""Build the Stage C pools: {P, P+E} x seeds, each via the full router pipeline.

Usage: build_pools.py [seeds...]   (default 0 1 2)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.skillopt_envs import SearchQAAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.datagen.pipeline import build_pool  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

# The task prompt IS the experimental condition: the user's specification of
# the deployment interface (input format, output format, content). Detail here
# is how the synthetic pool's distribution gets matched to the real one —
# a real user knows what their inputs look like (AutoML-Agent style).
TASK_PROMPT_V1 = ("Create a model that can answer trivia and factual questions, "
                  "like questions about topics covered on Wikipedia.")

TASK_PROMPT = (
    "Create a model that answers quiz-show-style trivia clues from provided "
    "search results. Each input has (1) a context: roughly 10 short web-search "
    "result snippets (about 60 words each, ~650 words total) on "
    "encyclopedia-like topics (history, geography, science, sports, "
    "entertainment, arts) — most snippets are irrelevant to the clue; and "
    "(2) a trivia clue, usually phrased as a declarative hint or "
    "fill-in-the-blank statement describing the answer (like a crossword or "
    "quiz-show clue, often NOT a direct question), around 15 words. The "
    "correct answer is a short phrase — usually 1 to 3 words, a name, term, "
    "place, date, or title — that appears in the snippets. The model should "
    "interpret the clue, find the answer in the snippets, and output only "
    "that short answer phrase."
)


def user_examples(k: int = 4) -> list[dict]:
    """Simulated user-provided examples: k items from the benchmark TRAIN split
    (documented; never from val/test)."""
    ad = SearchQAAdapter()
    ids = ad.split_ids()["train"][:k]
    return [{"question": ad.item(i)["question"], "answer": ad.item(i)["answers"][0]}
            for i in ids]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--prompt-version", choices=["v1", "v2"], default="v2",
                    help="v1 = original one-liner; v2 = detailed interface spec")
    ap.add_argument("--tag", default=None,
                    help="pool dir tag; default: '' for v1 (legacy names), 'd' for v2")
    args = ap.parse_args()
    prompt = TASK_PROMPT_V1 if args.prompt_version == "v1" else TASK_PROMPT
    tag = args.tag if args.tag is not None else ("" if args.prompt_version == "v1" else "d")
    seeds = args.seeds or [0, 1, 2]
    ad = SearchQAAdapter()
    bench_texts = [ad.item(t)["question"] for t in
                   ad.split_ids()["val"] + ad.split_ids()["test"]]
    out_root = ROOT / "pools"
    for seed in seeds:
        for setting, examples in (("P", None), ("PE", user_examples())):
            dest = out_root / f"qa{tag}-{setting}-s{seed}"
            (dest / "task_prompt.txt").parent.mkdir(parents=True, exist_ok=True)
            (dest / "task_prompt.txt").write_text(prompt, encoding="utf-8")
            if (dest / "pool_manifest.json").exists():
                print(f"{dest.name}: exists, skip")
                continue
            ledger = BudgetLedger(dest / "datagen-budget.jsonl")
            bridge = LLMBridge(LLMConfig(), ledger)
            m = build_pool(bridge, prompt, dest, examples=examples,
                           n_items=200, seed=seed, benchmark_texts=bench_texts)
            print(f"{dest.name}: {m['counts']} audit={m['audit']} "
                  f"strategy={m['plan']['strategy']}")


if __name__ == "__main__":
    main()
