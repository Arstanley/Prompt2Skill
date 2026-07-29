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

TASK_PROMPT = ("Create a model that can answer trivia and factual questions, "
               "like questions about topics covered on Wikipedia.")


def user_examples(k: int = 4) -> list[dict]:
    """Simulated user-provided examples: k items from the benchmark TRAIN split
    (documented; never from val/test)."""
    ad = SearchQAAdapter()
    ids = ad.split_ids()["train"][:k]
    return [{"question": ad.item(i)["question"], "answer": ad.item(i)["answers"][0]}
            for i in ids]


def main() -> None:
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    ad = SearchQAAdapter()
    bench_texts = [ad.item(t)["question"] for t in
                   ad.split_ids()["val"] + ad.split_ids()["test"]]
    out_root = ROOT / "pools"
    for seed in seeds:
        for setting, examples in (("P", None), ("PE", user_examples())):
            dest = out_root / f"qa-{setting}-s{seed}"
            if (dest / "pool_manifest.json").exists():
                print(f"{dest.name}: exists, skip")
                continue
            ledger = BudgetLedger(dest / "datagen-budget.jsonl")
            bridge = LLMBridge(LLMConfig(), ledger)
            m = build_pool(bridge, TASK_PROMPT, dest, examples=examples,
                           n_items=200, seed=seed, benchmark_texts=bench_texts)
            print(f"{dest.name}: {m['counts']} audit={m['audit']} "
                  f"strategy={m['plan']['strategy']}")


if __name__ == "__main__":
    main()
