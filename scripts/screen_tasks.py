"""Skill-sensitivity screen: run a stub (no-guidance) skill over a task pool.

Tasks the stub already solves have no optimization headroom; tasks it never
touches at all may be too hard. The screen output feeds split construction for
the arms — a skill-independent criterion applied identically to every arm.

Usage: screen_tasks.py <out_dir> <n_tasks> <reps> [pool_seed]
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.rollout.base import RolloutRequest  # noqa: E402
from prompt2skill.rollout.t2s_local import T2SLocalExecutor  # noqa: E402
from prompt2skill.ids import rollout_id as make_rollout_id  # noqa: E402

T2S = ROOT / "third_party" / "Trace2Skill"

STUB = """---
name: xlsx
description: Spreadsheet manipulation
---
Use the available shell tools to complete the task. Save the result to the
required output file.
"""


async def main() -> None:
    out_dir = Path(sys.argv[1])
    n_tasks = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    pool_seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    skill_dir = out_dir / "stub_skill"
    skill_dir.mkdir(exist_ok=True)
    (skill_dir / "SKILL.md").write_text(STUB, encoding="utf-8")

    adapter = SpreadsheetBenchAdapter(T2S)
    tasks = adapter.discover()
    rng = random.Random(pool_seed)
    rng.shuffle(tasks)
    pool = sorted(tasks[:n_tasks], key=lambda t: t.task_id)
    ledger = BudgetLedger(out_dir / "budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)
    ex = T2SLocalExecutor(ledger, bridge, t2s_repo=T2S, adapter=adapter,
                          max_concurrent=3, max_turns=40,
                          work_root=out_dir / "rollouts")

    done = set()
    rec_path = out_dir / "records.jsonl"
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                if d.get("passed") is not None:
                    done.add((d["task_id"], d["replicate"]))
            except json.JSONDecodeError:
                continue

    reqs = [RolloutRequest(rollout_id=make_rollout_id("screen", t.task_id, rep),
                           node_id="screen", skill_dir=skill_dir, task=t,
                           replicate=rep, traces_dir=out_dir / "traces")
            for t in pool for rep in range(reps)
            if (t.task_id, rep) not in done]
    print(f"screening {len(reqs)} rollouts over {len(pool)} tasks")
    with open(rec_path, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed([ex.run(r) for r in reqs]):
            r = await coro
            f.write(json.dumps(r.to_dict()) + "\n")
            f.flush()

    # summarize
    from collections import defaultdict
    stats = defaultdict(lambda: [0, 0])
    for line in rec_path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("passed") is None:
            continue
        stats[d["task_id"]][1] += 1
        stats[d["task_id"]][0] += int(d["passed"])
    sensitive = sorted(t for t, (p, n) in stats.items() if n and p / n < 0.5)
    summary = {"n_screened": len(stats),
               "always_pass": sum(1 for p, n in stats.values() if n and p == n),
               "sensitive": sensitive, "n_sensitive": len(sensitive)}
    (out_dir / "screen_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "sensitive"}))


if __name__ == "__main__":
    asyncio.run(main())
