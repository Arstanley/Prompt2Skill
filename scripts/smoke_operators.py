"""Gate: run a few real rollouts, then exercise each real operator on them.

Usage: .venv/bin/python scripts/smoke_operators.py [n_tasks]
"""
from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.store import GraphStore  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.operators.base import NodeView, OperatorContext  # noqa: E402
from prompt2skill.rollout.base import RolloutRequest  # noqa: E402
from prompt2skill.rollout.t2s_local import T2SLocalExecutor  # noqa: E402
from prompt2skill.ids import rollout_id as make_rollout_id  # noqa: E402

T2S = ROOT / "third_party" / "Trace2Skill"
OUT = ROOT / "scratch" / "smoke-ops"


def view(store: GraphStore, nid: str) -> NodeView:
    return NodeView(meta=store.node(nid), skill_dir=store.skill_dir(nid),
                    summary=store.summary(nid), records=store.eval_records(nid),
                    traces_dir=store.traces_dir(nid))


async def main() -> None:
    n_tasks = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    fresh = "--fresh" in sys.argv
    if fresh:
        shutil.rmtree(OUT, ignore_errors=True)
    adapter = SpreadsheetBenchAdapter(T2S)
    tasks = adapter.discover()[:n_tasks]
    ledger = BudgetLedger(OUT / "budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)
    store = GraphStore(OUT)

    existing = [m for m in store.nodes() if m.op == "draft"]
    if existing:
        meta = existing[0]
        print(f"reusing parent {meta.node_id} with {store.summary(meta.node_id).n} evals")
    else:
        # parent node = their shipped xlsx skill
        st = store.begin_node((), "draft", "b0")
        shutil.copytree(T2S / "spreadsheet_agent" / "skills" / "xlsx",
                        st.skill_dir, dirs_exist_ok=True)
        meta = store.commit_node(st, op_impl_version="shipped-xlsx")

    missing = [t for t in tasks
               if (t.task_id, 0) not in store.completed_cells(meta.node_id)]
    if missing:
        ex = T2SLocalExecutor(ledger, bridge, t2s_repo=T2S, adapter=adapter,
                              max_concurrent=4, max_turns=40,
                              work_root=OUT / "rollouts")
        reqs = [RolloutRequest(rollout_id=make_rollout_id(meta.node_id, t.task_id, 0),
                               node_id=meta.node_id, skill_dir=store.skill_dir(meta.node_id),
                               task=t, replicate=0, traces_dir=store.traces_dir(meta.node_id))
                for t in missing]
        recs = await asyncio.gather(*(ex.run(r) for r in reqs))
        for r in recs:
            store.append_eval(r)
            print(f"  rollout {r.task_id}: passed={r.passed} err={r.error} "
                  f"tok={r.input_tokens + r.output_tokens:,}")
    s = store.summary(meta.node_id)
    print(f"parent: {s.passes}/{s.n} pass\n")

    parent = view(store, meta.node_id)
    results = {}
    for op_name in ("skillopt", "gepa", "trace2skill"):
        print(f"=== op-test: {op_name} ===")
        staging = store.begin_node((meta.node_id,), op_name, "b0")
        try:
            if op_name == "skillopt":
                from prompt2skill.operators.skillopt_op import SkillOptOperator
                op = SkillOptOperator(max_edits=3, workers=2)
            elif op_name == "gepa":
                from prompt2skill.operators.gepa_op import GepaOperator
                op = GepaOperator()
            else:
                from prompt2skill.operators.trace2skill_op import Trace2SkillOperator
                op = Trace2SkillOperator(max_workers=2)
            ctx = OperatorContext(parents=[parent], staging_skill_dir=staging.skill_dir,
                                  bridge=bridge,
                                  capability_description=adapter.capability_description())
            child = await asyncio.to_thread(op.propose, ctx)
            cmeta = store.commit_node(staging, op_impl_version=op.impl_version,
                                      op_inputs=child.op_inputs)
            old = parent.skill_md().splitlines()
            new = (store.skill_dir(cmeta.node_id) / "SKILL.md").read_text().splitlines()
            print(f"  OK: {child.description}")
            print(f"  child {cmeta.node_id}; SKILL.md {len(old)} -> {len(new)} lines")
            results[op_name] = "OK"
        except Exception as e:  # noqa: BLE001
            store.fail_node(staging, str(e))
            print(f"  FAILED: {type(e).__name__}: {e}")
            results[op_name] = f"FAILED: {e}"
    v = ledger.view()
    print(f"\nledger: {v.spent_tokens:,} tokens, {v.n_rollouts} rollouts")
    print(results)


if __name__ == "__main__":
    asyncio.run(main())
