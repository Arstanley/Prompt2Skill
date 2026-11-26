"""Summarize tau2-bench test evaluations (direct / seed / Prompt2Skill).

Per solver and arm: pass^1 (mean reward over all task-trials), pass^k (task
solved in every trial), and a paired comparison against `direct` on the same
tasks and trial seeds (wins/losses, exact two-sided sign test). Unscored
simulations (infrastructure errors) are reported and excluded pairwise.

Usage: tau2_report.py runs/tau2-retail/test [--md out.md]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ARMS = ("direct", "seed", "p2s")
SOLVERS = ("claude-haiku-4.5", "gpt-5.5")


def load(path: Path) -> dict[tuple[str, int], float | None]:
    sims = json.loads(path.read_text())["simulations"]
    return {(s["task_id"], s["trial"]): s["reward"] for s in sims}


def sign_test(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(res: dict) -> dict:
    scored = {k: v for k, v in res.items() if v is not None}
    by_task = defaultdict(list)
    for (t, _), v in scored.items():
        by_task[t].append(v >= 1.0)
    trials = max((len(v) for v in by_task.values()), default=0)
    full = [v for v in by_task.values() if len(v) == trials]
    return {"pass1": sum(v >= 1.0 for v in scored.values()) / max(1, len(scored)),
            "passk": sum(all(v) for v in full) / max(1, len(full)),
            "k": trials, "n": len(scored), "unscored": len(res) - len(scored),
            "tasks": len(by_task)}


def paired(a: dict, b: dict) -> tuple[int, int, float]:
    keys = [k for k in a if a[k] is not None and b.get(k) is not None]
    w = sum(1 for k in keys if b[k] >= 1.0 and a[k] < 1.0)
    l = sum(1 for k in keys if a[k] >= 1.0 and b[k] < 1.0)
    return w, l, sign_test(w, l)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    lines = ["| Solver | Method | pass^1 | pass^k | vs direct (W/L, sign p) | n (unscored) |",
             "|---|---|---|---|---|---|"]
    for solver in SOLVERS:
        runs = {arm: args.test_dir / f"{arm}-{solver}.json" for arm in ARMS}
        loaded = {arm: load(p) for arm, p in runs.items() if p.exists()}
        for arm in ARMS:
            if arm not in loaded:
                lines.append(f"| {solver} | {arm} | -- | -- | -- | -- |")
                continue
            s = summarize(loaded[arm])
            cmp = "--"
            if arm != "direct" and "direct" in loaded:
                w, l, p = paired(loaded["direct"], loaded[arm])
                cmp = f"+{w}/-{l}, p={p:.3f}"
            lines.append(f"| {solver} | {arm} | {s['pass1']:.3f} | {s['passk']:.3f} "
                         f"(k={s['k']}) | {cmp} | {s['n']} ({s['unscored']}) |")
    text = "\n".join(lines)
    print(text)
    if args.md:
        args.md.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
