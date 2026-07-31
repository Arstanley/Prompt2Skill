"""Build synthetic SpreadsheetBench pools from the user's derived task prompt.

Prompt provenance: 2 train-split examples -> context-free LLM -> general task
summary (user protocol, 2026-07-31). Used verbatim.

Usage: build_xlsx_pools.py [seeds...] [--n-items 60]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.datagen.xlsx_generator import generate_xlsx_pool  # noqa: E402

TASK_PROMPT = (
    "Create a model that edits Excel files based on user requests (e.g. 'How "
    "can I create a macro to extract rows from sheet 'BZTB', where "
    "descriptions in column B start with 'COS Pass，COS Comm，COS W/S' and "
    "include the word 'Used'? The relevant data from columns A to D should be "
    "pasted into sheet 'Tema UV COS' in columns A to D, starting from row 1. "
    "Exclude '398726' from your results.'). You will get an xlsx file and a "
    "request. You need to make the changes with Python, and save the result."
)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--n-items", type=int, default=60)
    args = ap.parse_args()
    for seed in (args.seeds or [0]):
        dest = ROOT / "pools" / f"xlsx-P-s{seed}"
        if (dest / "pool_manifest.json").exists():
            print(f"{dest.name}: exists, skip")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "task_prompt.txt").write_text(TASK_PROMPT, encoding="utf-8")
        bridge = LLMBridge(LLMConfig(), BudgetLedger(dest / "datagen-budget.jsonl"))
        m = generate_xlsx_pool(bridge, TASK_PROMPT, dest,
                               n_items=args.n_items, seed=seed)
        print(f"{dest.name}: {m}")


if __name__ == "__main__":
    main()
