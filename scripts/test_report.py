"""Paired test-split comparison across arms (identical splits -> McNemar).

Usage: test_report.py <run_dir> [<run_dir> ...]   (reads test_eval/best-records.jsonl)
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt2skill.graph.values import wilson_interval  # noqa: E402


def load_arm(run_dir: Path) -> dict[str, bool]:
    """task_id -> passed (first valid replicate per task)."""
    out: dict[str, bool] = {}
    p = run_dir / "test_eval" / "best-records.jsonl"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("passed") is None:
            continue
        out.setdefault(d["task_id"], bool(d["passed"]))
    return out


def mcnemar_p(b: int, c: int) -> float:
    """Exact binomial McNemar on discordant pairs (b = A wins, c = B wins)."""
    n = b + c
    if n == 0:
        return 1.0
    # two-sided exact binomial test at p=0.5
    k = min(b, c)
    total = sum(math.comb(n, i) for i in range(0, k + 1)) * 2
    return min(1.0, total / (2 ** n))


def main() -> None:
    arms = {Path(d).name: load_arm(Path(d)) for d in sys.argv[1:]}
    print(f"{'arm':<18} {'pass':>6} {'n':>5}  wilson90")
    for name, res in arms.items():
        n = len(res)
        p = sum(res.values())
        lo, hi = wilson_interval(p, n) if n else (0, 1)
        rate = f"{p / n:.3f}" if n else "  -"
        print(f"{name:<18} {rate:>6} {n:>5}  [{lo:.3f}, {hi:.3f}]")
    print("\npairwise McNemar (on shared completed tasks):")
    for (a, ra), (b, rb) in combinations(arms.items(), 2):
        shared = set(ra) & set(rb)
        if not shared:
            continue
        aw = sum(1 for t in shared if ra[t] and not rb[t])
        bw = sum(1 for t in shared if rb[t] and not ra[t])
        p = mcnemar_p(aw, bw)
        print(f"  {a} vs {b}: shared={len(shared)}  {a} wins {aw}, {b} wins {bw}, p={p:.3f}")


if __name__ == "__main__":
    main()
