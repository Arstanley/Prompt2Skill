"""Evaluate an arbitrary skill dir on a run's held-out test split.

Usage: test_eval_skill.py <run_dir> <skill_dir> <label> [reps]
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.rollout.base import RolloutRequest  # noqa: E402
from prompt2skill.rollout.t2s_local import T2SLocalExecutor  # noqa: E402
from prompt2skill.ids import rollout_id as make_rollout_id  # noqa: E402

T2S = ROOT / "third_party" / "Trace2Skill"


async def main() -> None:
    run_dir, skill_dir, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    split = json.loads((run_dir / "split.json").read_text(encoding="utf-8"))
    adapter = SpreadsheetBenchAdapter(T2S)
    tasks = [t for t in adapter.discover() if t.task_id in split["test"]]
    out_dir = run_dir / "test_eval"
    ledger = BudgetLedger(out_dir / f"{label}-budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)
    ex = T2SLocalExecutor(ledger, bridge, t2s_repo=T2S, adapter=adapter,
                          max_concurrent=3, max_turns=40,
                          work_root=out_dir / "rollouts")
    reqs = [RolloutRequest(rollout_id=make_rollout_id(f"test-{label}", t.task_id, rep),
                           node_id=f"test-{label}", skill_dir=skill_dir, task=t,
                           replicate=rep, traces_dir=out_dir / "traces" / label)
            for t in tasks for rep in range(reps)]
    recs = await asyncio.gather(*(ex.run(r) for r in reqs))
    with open(out_dir / f"{label}-records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r.to_dict()) + "\n")
    valid = [r for r in recs if r.passed is not None]
    passes = sum(r.passed for r in valid)
    lo, hi = wilson_interval(passes, len(valid))
    out = {"label": label, "test_pass_rate": passes / len(valid) if valid else None,
           "n": len(valid), "wilson90": [round(lo, 3), round(hi, 3)],
           "errors": len(recs) - len(valid)}
    (out_dir / f"{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    asyncio.run(main())
