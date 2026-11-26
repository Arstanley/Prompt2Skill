"""Matched-budget P2S loops from the usual vs frozen off-the-shelf seed.

Runs frozen campaigns with a separately recorded scheduling limit. Local and
proxy solvers share the existing total proxy budget ceiling.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import (  # noqa: E402
    BENCHMARKS, RUNS, bind_config, completed_score, digest, prepare_skill, result_path, write_json,
)
from scripts.domain_skill_baselines import finalize_spreadsheet_result, preflight  # noqa: E402
from scripts.make_main_table import format_cell  # noqa: E402
from scripts.model_extension import BudgetPause, Campaign, ensure_experiments_enabled, freeze_skill, prerequisites, wait_for_gpu  # noqa: E402
from scripts.monitor_domain_baselines import active_process  # noqa: E402

CONFIG = ROOT / "configs/seed_initialization.json"
OUT = ROOT / "runs/seed-initialization"


def arm_config(cfg: dict, arm: str, out: Path = OUT) -> dict:
    result = copy.deepcopy(cfg)
    result["initialization_arm"] = arm
    if arm == "off-the-shelf-seed":
        for benchmark, spec in result["p2s"].items():
            domain = BENCHMARKS[benchmark]["domain"]
            frozen = freeze_skill(prepare_skill("off-the-shelf", domain), out / "seeds" / domain)
            spec["initial_seed"] = str(frozen)
            spec["initial_seed_sha256"] = digest((frozen / "SKILL.md").read_bytes())
    elif arm != "usual-seed":
        raise ValueError(f"Unknown initialization arm: {arm}")
    return result


def repetitions(cfg: dict, out: Path) -> int:
    schedule = out / "schedule.json"
    if not schedule.exists() and out.resolve() == OUT:
        schedule = ROOT / "configs/seed_initialization_schedule.json"
    limit = json.loads(schedule.read_text()).get("max_replicate", cfg["repeats"]) if schedule.exists() else cfg["repeats"]
    if type(limit) is not int or not 1 <= limit <= cfg["repeats"]:
        raise ValueError("Scheduling limit must reduce, never increase, the frozen repetition count")
    return limit


def table_rows(cfg: dict, out: Path) -> tuple[list[str], int]:
    completed = 0
    lines = []
    for model in cfg["models"]:
        for arm in cfg["arms"]:
            cells = []
            for benchmark in BENCHMARKS:
                if benchmark not in cfg["benchmarks"]:
                    cells.append("Not scheduled")
                    continue
                scores = [completed_score(result_path(benchmark, model["solver"], "p2s", rep, out / arm))
                          for rep in range(1, repetitions(cfg, out) + 1)]
                scores = [s for s in scores if s is not None]
                completed += len(scores)
                cells.append(format_cell(scores, markdown=True))
            lines.append("| " + " | ".join([model["name"], arm, *cells]) + " |")
    return lines, completed


def refresh(cfg: dict, out: Path = OUT) -> dict:
    _, completed = table_rows(cfg, out)
    expected = len(cfg["models"]) * len(cfg["arms"]) * len(cfg["benchmarks"]) * repetitions(cfg, out)
    progress = {"completed": completed, "expected": expected}
    write_json(out / "progress.json", progress)
    with (ROOT / "paper/.seed_initialization_table.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ["| Solver | Initialization | SearchQA | SQuAD | AIME | Spreadsheet |",
                 "|---|---|---:|---:|---:|---:|"]
        for source in (OUT, ROOT / "runs/seed-initialization-qwen8b", ROOT / "runs/seed-initialization-gpt55"):
            path = source / "campaign.json"
            if path.exists():
                lines.extend(table_rows(json.loads(path.read_text()), source)[0])
        missing = ("Missing cells were stopped at the user's request" if (ROOT / "runs/EXPERIMENTS_STOPPED.json").exists()
                   else "Missing cells are pending")
        lines += ["", "Single optimization-and-test runs (r=1); no across-run standard deviation is estimated.",
                  missing + "; Qwen3-8B and GPT-5.5 omit SpreadsheetBench to save cost.",
                  "Both Qwen3-32B spreadsheet arms run the optimization loop; compare their frozen-skill baseline separately.", ""]
        (ROOT / "paper/seed_initialization_table.md").write_text("\n".join(lines))
    return progress


def drain_evaluation(out: Path, arm: str, record: dict, coordinator: Campaign) -> bool:
    """Adopt only the explicitly recorded, unbilled final spreadsheet evaluation."""
    schedule = out / "schedule.json"
    drain = json.loads(schedule.read_text()).get("drain", {}) if schedule.exists() else {}
    if drain.get("arm") != arm or drain.get("record") != record or record.get("billed") is not False:
        return False
    result = result_path("spreadsheet", "qwen32b", "p2s", 1, out / arm)
    if drain.get("result") != str(result):
        raise ValueError("Drain result does not match the authorized final evaluation")
    coordinator.status("finishing_current_evaluation", arm=arm, pid=record["pid"])
    while active_process(record):
        time.sleep(10)
    with result.with_suffix(".runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finalize_spreadsheet_result(result)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.watch:
        ensure_experiments_enabled()
    cfg, out = json.loads(args.config.read_text()), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_config(out / "campaign.json", cfg)
        campaigns = {}
        for arm in cfg["arms"]:
            derived = arm_config(cfg, arm, out)
            bind_config(out / arm / "campaign.json", derived)
            campaigns[arm] = Campaign(derived, out / arm)
        coordinator = Campaign(cfg, out)
        progress = refresh(cfg, out)
        if not args.watch:
            coordinator.status("prepared", expected_optimization_runs=progress["expected"])
            return
        for arm in cfg["arms"]:
            path = out / arm / "current-child.json"
            if path.exists():
                record = json.loads(path.read_text())
                if drain_evaluation(out, arm, record, coordinator):
                    continue
                if active_process(record):
                    coordinator.status("blocked", reason=f"{arm} has a previous live/paused child; resolve it before restarting")
                    return
        previous = None
        while True:
            progress = json.loads((RUNS / "progress.json").read_text())
            records = [json.loads(p.read_text()) for p in RUNS.glob("*-process.json")]
            records = [r for r in records if "scripts/domain_skill_baselines.py" in r.get("command", [])]
            ready, reason = prerequisites(progress, records)
            if ready:
                break
            if previous != reason:
                coordinator.status("waiting_for_current_round", reason=reason)
                previous = reason
            time.sleep(30)
        if cfg.get("start_after_campaign"):
            prior = ROOT / cfg["start_after_campaign"]
            coordinator.status("waiting_for_campaign", campaign=str(prior))
            while True:
                state_path = prior / "status.json"
                state = json.loads(state_path.read_text()) if state_path.exists() else {}
                if state.get("status") == "complete":
                    break
                if state.get("status") in {"incomplete", "paused_for_budget"}:
                    coordinator.status("blocked", reason="prerequisite campaign did not complete")
                    return
                time.sleep(15)
        failures = []
        try:
            for model in cfg["models"]:
                if not cfg.get("reuse_existing_server", True):
                    retire = json.loads((out / "prior-server.json").read_text())
                    wait_for_gpu(coordinator, retire)
                    coordinator.status("starting_model", model=model["model"])
                    coordinator.start_server(model)
                preflight(coordinator.base, model["model"])
                for rep in range(1, repetitions(cfg, out) + 1):
                    # Alternate arm order across repetitions; keep both arms at
                    # each benchmark before spending on the next benchmark.
                    order = cfg["arms"] if rep % 2 else list(reversed(cfg["arms"]))
                    for benchmark in cfg["benchmarks"]:
                        for arm in order:
                            coordinator.status("running", model=model["model"], benchmark=benchmark, arm=arm, replicate=rep)
                            try:
                                campaigns[arm].evaluate(model, benchmark, "p2s", rep)
                            except BudgetPause:
                                raise
                            except (OSError, ValueError, RuntimeError) as exc:
                                failures.append({"solver": model["solver"], "benchmark": benchmark, "arm": arm,
                                                 "replicate": rep, "reason": str(exc)})
                                write_json(out / "failures.json", failures)
                            refresh(cfg, out)
                coordinator.stop_server()
        except BudgetPause as exc:
            coordinator.status("paused_for_budget", reason=str(exc))
            return
        except Exception as exc:
            coordinator.status("blocked", reason=type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            # A paused optimizer still needs its solver when resumed.
            coordinator.paused = any(c.paused for c in campaigns.values())
            coordinator.stop_server()
        progress = refresh(cfg, out)
        coordinator.status("complete" if progress["completed"] == progress["expected"] else "incomplete", **progress)


if __name__ == "__main__":
    main()
