"""THE results table: datasets x methods, held-out TEST pass rates.

Presentation naming (run dirs keep their historical names):
  SpreadsheetBench  <- runs/dev3-*   (SkillOpt split 80/40/280)
  SearchQA          <- runs/dev4-searchqa-*  (SkillOpt split 400/200/1400)
dev1/dev2 were development rounds and are excluded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt2skill.graph.values import wilson_interval  # noqa: E402

METHODS = [("graph", "Prompt2Skill (ours)"), ("skillopt", "SkillOpt"),
           ("t2s", "Trace2Skill"), ("gepa", "GEPA")]

DATASETS = {
    "SpreadsheetBench": {m: f"runs/dev3-{m}" for m, _ in METHODS},
    "SearchQA": {m: f"runs/dev4-searchqa-{m}" for m, _ in METHODS},
}


def test_result(run_dir: Path) -> tuple[float, int] | None:
    p = run_dir / "test_eval" / "best-records.jsonl"
    if not p.exists():
        return None
    seen: dict[str, bool] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("passed") is not None:
            seen.setdefault(d["task_id"], bool(d["passed"]))
    if not seen:
        return None
    return sum(seen.values()) / len(seen), len(seen)


def main() -> None:
    header = ["dataset"] + [label for _, label in METHODS]
    rows = []
    for ds, arms in DATASETS.items():
        row = [ds]
        for m, _ in METHODS:
            r = test_result(Path(arms[m]))
            if r is None:
                row.append("pending")
            else:
                rate, n = r
                lo, hi = wilson_interval(round(rate * n), n)
                row.append(f"{rate:.3f} (n={n}, [{lo:.2f},{hi:.2f}])")
        rows.append(row)
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


if __name__ == "__main__":
    main()
