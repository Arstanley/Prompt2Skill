"""Compare SpreadsheetBench runs with vs without the stored-values scoring note.

For each solver and method: test pass rate on the scorable tasks (task 130-9
has an unparseable answer range and is excluded, as in the main table), the
old run (no note) next to the new run (note), pass rates on formula-request
vs other tasks, the failure taxonomy, and paired wins/losses vs direct with an
exact two-sided sign test.

Usage: python scripts/sb_stored_values_report.py [--md out.md]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sb_failure_analysis import (DATASET, EVAL, FORMULA_REQUEST, SPLIT,
                                 category)

ARMS = [("haiku", "direct", "sb-direct-haiku", "sb-sv-direct-haiku"),
        ("haiku", "seed = P2S", "sb-seed-haiku", "sb-sv-seed-haiku"),
        ("gpt55", "direct", "sb-direct-gpt55", "sb-sv-direct-gpt55"),
        ("gpt55", "seed", "sb-seed-gpt55", "sb-sv-seed-gpt55"),
        ("gpt55", "P2S", "sb-loop-gpt55", "sb-sv-loop-gpt55")]
UNSCORABLE = {"130-9"}


def load(label: str) -> dict[str, dict] | None:
    p = EVAL / f"{label}-records.jsonl"
    if not p.exists():
        return None
    return {r["task_id"]: r for r in map(json.loads, p.open())
            if r["task_id"] not in UNSCORABLE}


def sign_p(w: int, l: int) -> float:
    n = w + l
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def rate(rs: dict, ids) -> float:
    # unscored rollouts (passed is None: harness timeout/crash) are excluded,
    # matching test_eval_skill.py's test_pass_rate
    ids = [t for t in ids if t in rs and rs[t]["passed"] is not None]
    return sum(bool(rs[t]["passed"]) for t in ids) / max(1, len(ids))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    real = {str(x["id"]): x for x in json.loads(DATASET.read_text())}
    test = [t for t in map(str, json.loads(SPLIT.read_text())["test"])
            if t not in UNSCORABLE]
    formula = {t for t in test if FORMULA_REQUEST.search(real[t]["instruction"])}
    lines = ["| Solver | Method | old (no note) | new (note) | new: formula / other "
             "| new vs direct (W/L, sign p) | new failures: no output / empty / wrong | n |",
             "|---|---|---|---|---|---|---|---|"]
    for solver, method, old_label, new_label in ARMS:
        old, new = load(old_label), load(new_label)
        if not new:
            lines.append(f"| {solver} | {method} | {rate(old, test):.3f} | -- | -- | -- | -- | 0 |")
            continue
        done = [t for t in test if t in new and new[t]["passed"] is not None]
        direct = load(f"sb-sv-direct-{solver}")
        cmp = "--"
        if method != "direct" and direct:
            both = [t for t in done if t in direct and direct[t]["passed"] is not None]
            w = sum(bool(new[t]["passed"]) and not direct[t]["passed"] for t in both)
            l = sum(bool(direct[t]["passed"]) and not new[t]["passed"] for t in both)
            cmp = f"+{w}/-{l}, p={sign_p(w, l):.3f}"
        cats = [category(new[t]) for t in done]
        lines.append(
            f"| {solver} | {method} | {rate(old, test):.3f} | {rate(new, test):.3f} "
            f"| {rate(new, formula):.3f} / {rate(new, set(test) - formula):.3f} | {cmp} "
            f"| {cats.count('no_output')} / {cats.count('empty_cell')} / "
            f"{cats.count('wrong_value')} | {len(done)} |")
    text = "\n".join(lines)
    print(text)
    if args.md:
        args.md.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
