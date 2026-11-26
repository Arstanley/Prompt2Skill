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
    import os
    _base = os.environ.get("P2S_LLM_BASE_URL", LLMConfig.base_url)
    _local = "127.0.0.1" in _base or "localhost" in _base
    llm_cfg = LLMConfig(base_url=_base,
                        model=os.environ.get("P2S_LLM_MODEL",
                                             LLMConfig.model),
                        api_key="EMPTY" if _local else (
                            os.environ.get("P2S_AGENT_API_KEY")
                            or os.environ.get("P2S_DATA_AGENT_API_KEY")
                            or "EMPTY"),
                        vllm_extras=_local)
    concurrency = int(os.environ.get("P2S_EVAL_CONCURRENCY", "3"))
    bridge = LLMBridge(llm_cfg, ledger)
    if not _local:
        from proxy_rate import limited
        completions = bridge._client.chat.completions
        completions.create = limited(completions.create)
    # optional harness-level note appended to every task prompt (all skills)
    note_path = os.environ.get("P2S_SB_TASK_NOTE", "")
    task_note = Path(note_path).read_text(encoding="utf-8") if note_path else ""
    ex = T2SLocalExecutor(ledger, bridge, t2s_repo=T2S, adapter=adapter,
                          max_concurrent=concurrency, max_turns=40,
                          work_root=out_dir / "rollouts", task_note=task_note)
    records_path = out_dir / f"{label}-records.jsonl"
    # single-writer guard: two concurrent evals with the same label race on
    # per-rollout workdirs and corrupt each other's outputs (seen on dev3-graph)
    lock_path = out_dir / f"{label}.lock"
    out_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock_f = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another eval holds {lock_path}; refusing to double-run")
    lock_f.write(f"pid {__import__('os').getpid()}\n"); lock_f.flush()
    done_ids = set()
    if records_path.exists():                       # resume: skip completed cells
        for line in records_path.read_text(encoding="utf-8").splitlines():
            try:
                done_ids.add(json.loads(line)["rollout_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    reqs = [RolloutRequest(rollout_id=make_rollout_id(f"test-{label}", t.task_id, rep),
                           node_id=f"test-{label}", skill_dir=skill_dir, task=t,
                           replicate=rep, traces_dir=out_dir / "traces" / label)
            for t in tasks for rep in range(reps)]
    reqs = [r for r in reqs if r.rollout_id not in done_ids]
    print(f"{label}: {len(reqs)} cells to run ({len(done_ids)} already done)")
    lock = asyncio.Lock()

    async def run_one(req):
        rec = await ex.run(req)
        async with lock:
            with open(records_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict()) + "\n")
        return rec

    await asyncio.gather(*(run_one(r) for r in reqs))
    rows = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    valid = [r for r in rows if r.get("passed") is not None]
    passes = sum(bool(r["passed"]) for r in valid)
    lo, hi = wilson_interval(passes, len(valid))
    out = {"label": label, "test_pass_rate": passes / len(valid) if valid else None,
           "n": len(valid), "wilson90": [round(lo, 3), round(hi, 3)],
           "errors": len(rows) - len(valid)}
    if task_note:
        import hashlib
        out["task_note"] = {"path": note_path,
                            "sha256": hashlib.sha256(task_note.encode()).hexdigest()}
    (out_dir / f"{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    asyncio.run(main())
