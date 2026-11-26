"""Refresh the paper table while the recorded baseline jobs run."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import (  # noqa: E402
    BENCHMARKS, CONDITIONS, RUNS, SOLVERS, completed_score, result_path, write_json,
)
from scripts.make_main_table import render, table_rows  # noqa: E402
from scripts.domain_skill_baselines import finalize_spreadsheet_result  # noqa: E402


def active_process(record: dict) -> bool:
    """Check process identity as well as PID, so PID reuse cannot extend a watch."""
    try:
        raw = (Path("/proc") / str(record["pid"]) / "cmdline").read_bytes()
    except FileNotFoundError:
        return False
    return raw.rstrip(b"\0").decode().split("\0") == record["command"]


def refresh_tables(runs: Path) -> None:
    rows = table_rows(baseline_runs=runs)
    for suffix in ("tex", "md"):
        path = ROOT / "paper" / ("main_table." + suffix)
        text = render(rows, markdown=suffix == "md")
        if path.exists() and path.read_text() == text:
            continue
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as handle:
            handle.write(text)
            tmp = Path(handle.name)
        tmp.replace(path)


def snapshot(runs: Path) -> dict:
    jobs = []
    for path in sorted(runs.glob("*-process.json")):
        record = json.loads(path.read_text())
        if "scripts/domain_skill_baselines.py" not in record["command"]:
            continue
        paused = False
        if active_process(record):
            try:
                status = (Path('/proc') / str(record['pid']) / 'status').read_text()
                paused = any(line.startswith('State:') and line.split()[1] in {'T', 't'}
                             for line in status.splitlines())
            except FileNotFoundError:
                pass
        jobs.append({"record": str(path), "pid": record["pid"],
                     "active": active_process(record), "paused": paused})
    cells = []
    for solver in SOLVERS:
        for benchmark in BENCHMARKS:
            for condition in CONDITIONS:
                for rep in (1, 2, 3):
                    path = result_path(benchmark, solver, condition, rep, runs)
                    if (benchmark == "spreadsheet" and not path.with_suffix(".complete.json").exists()
                            and path.with_suffix(".config.json").exists()
                            and (path.parent / "agentic/test_eval" / path.name).exists()):
                        # Old live workers retain their old validator until they
                        # exit. Reconcile only finished cells under their lock,
                        # without interrupting workers or rerunning model calls.
                        try:
                            with path.with_suffix(".runner.lock").open("w") as lock:
                                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                finalize_spreadsheet_result(path)
                        except (OSError, ValueError):
                            pass  # Incomplete/infrastructure cases remain absent.
                    score = completed_score(path)
                    cells.append({"solver": solver, "benchmark": benchmark,
                                  "condition": condition, "replicate": rep,
                                  "complete": score is not None, "score": score})
    return {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed": sum(cell["complete"] for cell in cells), "expected": len(cells),
            "active_jobs": sum(job["active"] and not job["paused"] for job in jobs),
            "paused_jobs": sum(job["active"] and job["paused"] for job in jobs),
            "jobs": jobs, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        state = snapshot(args.runs)
        refresh_tables(args.runs)
        write_json(args.runs / "progress.json", state)
        counts = state["completed"], state["active_jobs"], state["paused_jobs"]
        if counts != previous:
            print(json.dumps({key: state[key] for key in
                              ("updated_at", "completed", "expected", "active_jobs", "paused_jobs")}), flush=True)
            previous = counts
        if args.once:
            return
        if not state["active_jobs"] and not state['paused_jobs']:
            raise SystemExit(0 if state["completed"] == state["expected"] else 1)
        time.sleep(60)


if __name__ == "__main__":
    main()
