"""Evaluate a skill dir (or no-skill baseline) on SearchQA's real test split.

Usage: test_eval_qa.py <out_dir> <label> [--skill <dir>] [--n 1400] [--reps 1]
Resume-safe: completed rollout ids are skipped on rerun.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                str(ROOT / "third_party" / "Trace2Skill" / "src")]

from prompt2skill.bench.skillopt_envs import SearchQAAdapter  # noqa: E402
from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.graph.values import wilson_interval  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.rollout.base import RolloutRequest  # noqa: E402
from prompt2skill.rollout.skillopt_env import SkillOptEnvExecutor  # noqa: E402
from prompt2skill.ids import rollout_id as make_rollout_id  # noqa: E402

EMPTY_SKILL = "---\nname: none\ndescription: no skill\n---\n"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("label")
    ap.add_argument("--skill", default=None, help="skill dir; omit = direct prompting")
    ap.add_argument("--n", type=int, default=1400)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--llm-base-url", default=None,
                    help="rollout model endpoint (default: local vLLM); pair "
                         "with --llm-model for commercial-model reference rows")
    ap.add_argument("--llm-model", default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skill_dir = Path(args.skill) if args.skill else out / f"{args.label}-emptyskill"
    if not args.skill:
        skill_dir.mkdir(exist_ok=True)
        (skill_dir / "SKILL.md").write_text(EMPTY_SKILL, encoding="utf-8")

    ad = SearchQAAdapter()
    test_ids = ad.split_ids()["test"][:args.n]
    tasks = {t.task_id: t for t in ad.discover()}
    ledger = BudgetLedger(out / f"{args.label}-budget.jsonl")
    if args.llm_base_url:
        import os
        cfg = LLMConfig(base_url=args.llm_base_url,
                        model=args.llm_model or "claude-sonnet-4.5",
                        api_key=os.environ.get("P2S_DATA_AGENT_API_KEY", "EMPTY"),
                        vllm_extras="127.0.0.1" in args.llm_base_url)
    else:
        cfg = LLMConfig()
    bridge = LLMBridge(cfg, ledger)
    ex = SkillOptEnvExecutor(ledger, bridge, adapter=ad,
                             max_concurrent=args.concurrency,
                             work_root=out / "ro" / args.label)
    rec_path = out / f"{args.label}-records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["rollout_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    reqs = [RolloutRequest(rollout_id=make_rollout_id(f"t-{args.label}", tid, rep),
                           node_id=f"t-{args.label}", skill_dir=skill_dir,
                           task=tasks[tid], replicate=rep,
                           traces_dir=out / "traces" / args.label)
            for tid in test_ids for rep in range(args.reps)]
    reqs = [r for r in reqs if r.rollout_id not in done]
    print(f"{args.label}: {len(reqs)} cells to run ({len(done)} done)")
    lock = asyncio.Lock()

    async def run_one(req):
        rec = await ex.run(req)
        async with lock:
            with open(rec_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict()) + "\n")

    await asyncio.gather(*(run_one(r) for r in reqs))
    rows = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines()]
    valid = [r for r in rows if r.get("passed") is not None]
    seen: dict[str, bool] = {}
    for r in valid:
        seen.setdefault(r["task_id"], bool(r["passed"]))
    p, n = sum(seen.values()), len(seen)
    lo, hi = wilson_interval(p, n)
    summary = {"label": args.label, "test_pass_rate": p / n if n else None, "n": n,
               "wilson90": [round(lo, 3), round(hi, 3)],
               "errors": len(rows) - len(valid)}
    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main())
