"""Gate: one real rollout of Trace2Skill's shipped xlsx skill on one task.

Usage: .venv/bin/python scripts/smoke_rollout.py [task_id] [--no-skill-baseline]
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.rollout.base import RolloutRequest  # noqa: E402
from prompt2skill.rollout.t2s_local import T2SLocalExecutor  # noqa: E402

T2S = ROOT / "third_party" / "Trace2Skill"
OUT = ROOT / "scratch" / "smoke"


async def main() -> None:
    task_id = sys.argv[1] if len(sys.argv) > 1 else None
    adapter = SpreadsheetBenchAdapter(T2S)
    tasks = adapter.discover()
    task = next((t for t in tasks if t.task_id == task_id), tasks[0])
    print(f"task {task.task_id}: {task.instructions[:160]}...")

    ledger = BudgetLedger(OUT / "budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)
    ex = T2SLocalExecutor(ledger, bridge, t2s_repo=T2S, adapter=adapter,
                          max_concurrent=1, max_turns=40,
                          work_root=OUT / "rollouts", keep_workdirs=True)
    skill = T2S / "spreadsheet_agent" / "skills" / "xlsx"
    req = RolloutRequest(rollout_id="smoke", node_id="smoke",
                         skill_dir=skill, task=task, replicate=0,
                         traces_dir=OUT / "traces")
    t0 = time.time()
    rec = await ex.run(req)
    print(f"\npassed={rec.passed}  error={rec.error}")
    print(f"tokens: in={rec.input_tokens:,} out={rec.output_tokens:,}  "
          f"duration={time.time() - t0:.0f}s")
    print(f"verifier: {rec.verifier_output_tail[:200]}")
    print(f"trace: {rec.trace_path}")
    v = ledger.view()
    print(f"ledger: {v.spent_tokens:,} tokens, {v.n_rollouts} rollouts")


if __name__ == "__main__":
    asyncio.run(main())
