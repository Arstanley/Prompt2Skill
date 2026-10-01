"""Harness tool registry.

Everything expensive or authoritative happens here, in deterministic code:
retrieval, workspace ops, package calibration, and optimizer runs (rollouts
on the TARGET model via the existing engine). Agents decide WHAT to run;
tools decide HOW. Agent .md frontmatter names the tools an agent gets.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from smolagents import tool

from ..agents.tools import (add_items, get_wikipedia_page, list_workspace,
                            peek_hf_dataset, read_file, search_hf_datasets,
                            search_wikipedia, web_search, write_file)
from .loader import list_skills, load_skill_doc

ROOT = Path(__file__).resolve().parents[2]

# optimizer name -> engine (policy, operators, extra operator keys)
OPTIMIZERS = {
    "gepa": {"policy": {"name": "gepa_loop", "params": {}},
             "operators": {"enabled": []}},
    "xgepa": {"policy": {"name": "xgepa", "params": {}},
              "operators": {"enabled": ["draft", "gepa", "aggregate"]}},
    "skillopt": {"policy": {"name": "skillopt_greedy",
                            "params": {"max_edit_steps": 8}},
                 "operators": {"enabled": ["draft", "skillopt"],
                               "skillopt_max_edits": 4}},
    "trace2skill": {"policy": {"name": "trace2skill_scripted",
                               "params": {"n_consolidations": 2}},
                    "operators": {"enabled": ["draft", "trace2skill"]}},
}

_ROLLOUT_BY_ADAPTER = {
    "taskpkg": {"max_turns": 1, "timeout_s": 300, "max_concurrent": 8},
    "synthetic_xlsx": {"max_turns": 40, "timeout_s": 1800, "max_concurrent": 6},
}


@tool
def read_skill_doc(name: str) -> str:
    """Read the documentation for a skill (an optimizer paradigm or a data
    format) available in this harness. Call list_optimizer_skills first.

    Args:
        name: skill name, e.g. 'gepa', 'xgepa', 'skillopt', 'trace2skill',
            'taskpackage'
    """
    return load_skill_doc(name)


@tool
def list_optimizer_skills() -> str:
    """List the skills (optimizer paradigms and format docs) this harness
    provides, one per line."""
    return "\n".join(list_skills())


@tool
def calibrate_package(workspace: str) -> str:
    """Check a TaskPackage workspace: items.json schema, verify.py calibration
    (reference outputs accepted, corrupted outputs rejected), grounding and
    text-sanity filters. Returns a JSON report — fix problems and re-run until
    calibration passes before optimizing on the package.

    Args:
        workspace: path to the package directory (items.json + verify.py)
    """
    from ..taskpkg import TaskPackage, materialize_items
    ws = Path(workspace)
    report: dict = {"ok": False}
    try:
        items = json.loads((ws / "items.json").read_text(encoding="utf-8"),
                           strict=False)
        report["n_items"] = len(items)
        bad = [i.get("id") for i in items
               if not (isinstance(i, dict) and isinstance(i.get("input"), str)
                       and isinstance(i.get("reference_output"), str)
                       and i.get("id"))]
        if bad:
            report["schema_violations"] = bad[:10]
            return json.dumps(report)
        kept, dropped = materialize_items(ws, items)
        if dropped:
            report["materialization_failures"] = dropped
            return json.dumps(report)
        if not (ws / "manifest.json").exists():
            mode = "files" if any(i.get("files") for i in items) else "text"
            (ws / "manifest.json").write_text(json.dumps(
                {"mode": mode, "counts": {"total": len(items)}}))
        ok, cal = TaskPackage(ws).calibrate()
        report["calibration"] = cal
        report["ok"] = bool(ok)
        if ok and not (ws / "split.json").exists():
            # the taskpackage doc promises a default split when absent
            import random
            ids = [str(i["id"]) for i in items]
            random.Random(0).shuffle(ids)
            n_val = int(len(ids) * 0.6)
            (ws / "split.json").write_text(json.dumps(
                {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]),
                 "test": []}, indent=1), encoding="utf-8")
            report["split_created"] = {"val": n_val, "train": len(ids) - n_val}
    except Exception as e:
        report["error"] = f"{type(e).__name__}: {e}"
    return json.dumps(report)


@tool
def run_optimizer(optimizer: str, pool_dir: str, run_name: str,
                  adapter: str = "taskpkg", max_rollouts: int = 120,
                  max_steps: int = 40, seed: int = 0,
                  timeout_s: int = 14400) -> str:
    """Run a skill-optimization paradigm on a calibrated TaskPackage pool.
    Rollouts execute on the TARGET model (the model being optimized) and are
    billed to the shared budget. BLOCKS until done (can take hours at large
    max_rollouts — start small, inspect with best_nodes, scale up). Returns a
    JSON summary with the run directory.

    Args:
        optimizer: one of 'gepa', 'xgepa', 'skillopt', 'trace2skill'
            (read_skill_doc explains each)
        pool_dir: path to the pool/package directory (must pass
            calibrate_package first)
        run_name: unique name for this run; results in runs/<run_name>
        adapter: 'taskpkg' for text tasks, 'synthetic_xlsx' for spreadsheet
            pools with dataset.json
        max_rollouts: rollout budget (the scarce resource)
        max_steps: optimization steps
        seed: random seed
        timeout_s: give up after this many seconds (state is resumable)
    """
    import yaml
    if optimizer not in OPTIMIZERS:
        return json.dumps({"error": f"unknown optimizer {optimizer!r}; "
                           f"choose from {sorted(OPTIMIZERS)}"})
    if adapter not in _ROLLOUT_BY_ADAPTER:
        return json.dumps({"error": f"unknown adapter {adapter!r}"})
    pool = Path(pool_dir).resolve()
    if not pool.exists():
        return json.dumps({"error": f"pool_dir {pool_dir} does not exist"})
    run_dir = ROOT / "runs" / run_name
    cfg = {
        "run": {"name": run_name, "seed": seed, "budget_usd": None,
                "max_rollouts": int(max_rollouts)},
        "benchmark": {"adapter": adapter, "root": str(pool),
                      "domains": ["taskpkg" if adapter == "taskpkg"
                                  else "spreadsheetbench"],
                      "split": {"val_tasks": 0, "test_tasks": 0, "seed": seed}},
        "rollout": {"model": os.environ.get("P2S_TARGET_MODEL", "Qwen/Qwen3-32B"),
                    "train_batch": 0, **_ROLLOUT_BY_ADAPTER[adapter]},
        "operator_llm": {"model": os.environ.get("P2S_TARGET_MODEL",
                                                 "Qwen/Qwen3-32B")},
        "operators": OPTIMIZERS[optimizer]["operators"],
        "policy": OPTIMIZERS[optimizer]["policy"],
        "allocator": {"name": "halving", "rung0_tasks": 12,
                      "rungs": [{"tasks": "subset", "reps": 1},
                                {"tasks": "full", "reps": 2}]},
    }
    cfg_path = ROOT / "runs" / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    target_url = os.environ.get("P2S_TARGET_LLM_BASE_URL",
                                "http://127.0.0.1:8000/v1")
    cmd = [sys.executable, "-m", "prompt2skill.research_cli",
           "--llm-base-url", target_url,
           "run", "-c", str(cfg_path), "--run-dir", str(run_dir),
           "--max-steps", str(int(max_steps))]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=int(timeout_s))
        status = "finished" if r.returncode == 0 else "failed"
        tail = (r.stdout + r.stderr)[-800:]
    except subprocess.TimeoutExpired:
        status, tail = "timeout (state is resumable)", ""
    out = {"status": status, "run_dir": str(run_dir), "log_tail": tail}
    out["top_nodes"] = json.loads(best_nodes(str(run_dir), 3))
    return json.dumps(out)


@tool
def best_nodes(run_dir: str, k: int = 5) -> str:
    """Rank an optimization run's candidate skills by validation score.
    Returns JSON rows {node_id, op, val_mean, n_val_cells, skill_dir}.

    Args:
        run_dir: the run directory returned by run_optimizer
        k: how many top candidates to return
    """
    from ..graph.store import GraphStore
    rd = Path(run_dir)
    if not (rd / "graph" / "nodes").exists():
        return json.dumps([])
    store = GraphStore(rd)
    rows = []
    for meta in store.nodes():
        recs = [r for r in store.eval_records(meta.node_id)
                if r.split == "val" and r.passed is not None]
        latest: dict = {}
        for r in recs:
            latest[(r.task_id, r.replicate)] = bool(r.passed)
        if not latest:
            continue
        rows.append({"node_id": meta.node_id, "op": meta.op,
                     "val_mean": round(sum(latest.values()) / len(latest), 4),
                     "n_val_cells": len(latest),
                     "skill_dir": str(store.skill_dir(meta.node_id))})
    rows.sort(key=lambda r: (-r["val_mean"], -r["n_val_cells"]))
    return json.dumps(rows[:max(1, int(k))])


TOOL_REGISTRY = {
    t.name: t for t in [
        search_wikipedia, get_wikipedia_page, search_hf_datasets,
        peek_hf_dataset, web_search, write_file, read_file, list_workspace,
        add_items, read_skill_doc, list_optimizer_skills, calibrate_package,
        run_optimizer, best_nodes,
    ]
}
