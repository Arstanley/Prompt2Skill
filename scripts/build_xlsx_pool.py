"""SpreadsheetBench-domain pool via the GENERAL data agent (GPU1 / port 8001).

Plain user prompt -> general agent (spec infers mode=files) -> generic
materialization (harness runs staged build.py) -> bench glue converts to the
SpreadsheetBench harness layout with real-comparator calibration -> probe
draft screened with the REAL T2S rollout harness -> difficulty/refill loop.

Usage: build_xlsx_pool.py <dest> [--quota 30] [--target 60] [--max-sessions 16]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.agents.data_agent1 import _load_items, build_package_agentic  # noqa: E402
from prompt2skill.bench.taskpkg_files import materialize_items, to_spreadsheetbench_pool  # noqa: E402
from prompt2skill.agents.frontier import frontier_config  # noqa: E402

LLM_URL = "http://127.0.0.1:8001/v1"

# what a real user would write — the entire task interface (product principle)
PROMPT = ("Develop a model that performs edits on Excel spreadsheets according "
          "to natural-language instructions. The input is an Excel file plus a "
          "user request (like a forum post) describing the desired change — "
          "filtering rows, matching data across sheets, computing aggregates, "
          "sorting, conditional edits, reformatting; the model edits the "
          "workbook and saves the result, which is checked against the "
          "correctly edited file.")

DIVERSITY = ["sales and inventory data", "HR and payroll records",
             "scientific measurements and lab data", "personal finance and budgets",
             "event scheduling and logistics", "survey responses and grades"]

REPS = 2


def merge(dest: Path, n_sessions: int) -> list[dict]:
    all_items, seen = [], set()
    for s in range(n_sessions):
        sess = dest / f"session-{s}"
        try:
            items = _load_items(sess)
        except Exception:
            continue
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("input"), str):
                continue
            key = str(it["input"])[:80]
            if key in seen:
                continue
            seen.add(key)
            iid = str(it["id"])
            nid = iid if iid.startswith(f"s{s}-") else f"s{s}-{iid}"
            src = sess / "files" / iid
            dst = dest / "files" / nid
            if src.is_dir() and not dst.is_dir():
                shutil.copytree(src, dst)
            all_items.append(dict(it, id=nid))
    return all_items


def screen(pool_dir: Path, probe_skill: Path, ledger, bridge,
           reps: int = REPS) -> dict[str, int]:
    """Probe rollouts through the REAL T2S harness; incremental like difficulty.py."""
    from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter
    from prompt2skill.rollout.t2s_local import T2SLocalExecutor
    from prompt2skill.rollout.base import RolloutRequest
    from prompt2skill.ids import rollout_id as make_rollout_id

    diff_p = pool_dir / "difficulty.json"
    scores = json.loads(diff_p.read_text()) if diff_p.exists() else {}
    adapter = SpreadsheetBenchAdapter(pool_dir)
    todo = [t for t in adapter.discover() if t.task_id not in scores]
    if not todo:
        return scores
    ex = T2SLocalExecutor(ledger, bridge, t2s_repo=ROOT / "third_party/Trace2Skill",
                          adapter=adapter, max_concurrent=6, max_turns=40,
                          work_root=pool_dir / "probe_scratch")

    async def go():
        reqs = [RolloutRequest(rollout_id=make_rollout_id("probe", t.task_id, r),
                               node_id="probe", skill_dir=probe_skill, task=t,
                               replicate=r, traces_dir=pool_dir / "probe_traces",
                               split="train")
                for t in todo for r in range(reps)]
        return await asyncio.gather(*(ex.run(r) for r in reqs))

    recs = asyncio.run(go())
    counts = {t.task_id: 0 for t in todo}
    for r in recs:
        if r.passed:
            counts[r.task_id] += 1
    scores.update(counts)
    diff_p.write_text(json.dumps(scores, indent=0, sort_keys=True))
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--quota", type=int, default=30)
    ap.add_argument("--target", type=int, default=60)
    ap.add_argument("--max-sessions", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-local", action="store_true",
                    help="run the data agent on the local model despite no "
                         "frontier model being configured")
    args = ap.parse_args()
    fc = frontier_config()
    if fc is None and not args.allow_local:
        sys.exit("no frontier data-agent model configured: export "
                 "P2S_DATA_AGENT_MODEL (+ ANTHROPIC_API_KEY or OPENAI_API_KEY),"
                 " or pass --allow-local")
    print(f"data-agent model: {fc.model if fc else 'local ' + LLM_URL}", flush=True)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(dest / "datagen-budget.jsonl")
    bridge = LLMBridge(LLMConfig(base_url=LLM_URL), ledger)

    feedback = ""
    s = 0
    while s < args.max_sessions:
        sess = dest / f"session-{s}"
        if not ((sess / "items.jsonl").exists() or (sess / "items.json").exists()):
            try:
                build_package_agentic(bridge, PROMPT, sess, n_items=8,
                                      seed=args.seed * 100 + s,
                                      diversity_hint=DIVERSITY[s % len(DIVERSITY)]
                                      + feedback, llm_base_url=LLM_URL)
            except Exception as e:
                print(f"session {s} failed: {e}", flush=True)
        items = merge(dest, s + 1)
        items, mat_dropped = materialize_items(dest, items)
        (dest / "items.json").write_text(json.dumps(items, ensure_ascii=False,
                                                    indent=1), encoding="utf-8")
        conv = to_spreadsheetbench_pool(dest, dest)
        # probe draft from first materialized batch
        probe = dest / "probe_skill"
        if not (probe / "SKILL.md").exists() and conv["kept"] >= 3:
            from prompt2skill.operators.base import OperatorContext
            from prompt2skill.operators.draft import DraftOperator
            probe.mkdir(parents=True, exist_ok=True)
            ds = json.loads((dest / "dataset.json").read_text())
            DraftOperator(example_instructions=[d["instruction"] for d in ds[:3]]
                          ).propose(OperatorContext(
                parents=[], staging_skill_dir=probe, bridge=bridge,
                capability_description=PROMPT))
        scores = {}
        if (probe / "SKILL.md").exists() and conv["kept"] > 0:
            scores = screen(dest, probe, ledger, bridge)
        front = [i for i, p in scores.items() if p < REPS]
        print(f"[round {s}] items={len(items)} sb-valid={conv['kept']} "
              f"(mat-dropped {len(mat_dropped)}, conv-dropped {len(conv['dropped'])}) "
              f"screened={len(scores)} frontier={len(front)} (quota {args.quota})",
              flush=True)
        s += 1
        if len(front) >= args.quota:
            break
        if scores:
            solved = [i for i in scores if i not in set(front)]
            feedback = (f"\nDIFFICULTY FEEDBACK: the reference solver already "
                        f"solves {len(solved)}/{len(scores)} items every time. "
                        "Make instructions harder: multi-step edits, cross-sheet "
                        "dependencies, messy data requiring cleaning first, "
                        "precise formatting constraints — but keep them "
                        "unambiguous and mechanically checkable.\n")

    ds = json.loads((dest / "dataset.json").read_text())
    ids = [d["id"] for d in ds]
    import random
    random.Random(args.seed).shuffle(ids)
    n_val = int(len(ids) * 0.6)
    (dest / "split.json").write_text(json.dumps(
        {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]), "test": []},
        indent=1), encoding="utf-8")
    front = {i for i, p in (json.loads((dest / "difficulty.json").read_text())
                            if (dest / "difficulty.json").exists() else {}).items()
             if p < REPS}
    manifest = {"mode": "files", "analysis": "agentic spreadsheet pool",
                "counts": {"total": len(ids), "val": n_val,
                           "train": len(ids) - n_val},
                "difficulty": {"frontier_in_pool": sum(1 for i in ids if i in front)},
                "sessions": s}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("FINAL:", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
