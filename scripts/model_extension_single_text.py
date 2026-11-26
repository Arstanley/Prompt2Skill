"""Fill previously empty main-table text cells once, on two independent GPUs."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import bind_config, completed_score, json_digest, result_path, write_json
from scripts.model_extension import (BudgetPause, Campaign, CONFIG, OUT as RESULTS,
    check_budget, ensure_experiments_enabled, gpu_memory_used, server_command)
from scripts.monitor_domain_baselines import active_process
from scripts.proxy_budget_guard import proxy_reader

OUT = ROOT / "runs/model-extension-single-text"
SCOPE = "model-extension-single-text-v1"
TEXT = ("searchqa", "squad", "aime")
ASSIGNMENTS = {0: ("gemma4e4b", "gemma412b"), 1: ("gemma431b", "llama3b")}


def has_result(cfg, solver, benchmark, condition, results=RESULTS):
    return any(completed_score(result_path(benchmark, solver, condition, rep, results)) is not None
               for rep in range(1, cfg["repeats"] + 1))


def make_plan(cfg, results=RESULTS):
    cells = []
    for gpu, solvers in ASSIGNMENTS.items():
        for solver in solvers:
            for condition in cfg["conditions"]:
                for benchmark in TEXT:
                    if not has_result(cfg, solver, benchmark, condition, results):
                        cells.append(dict(gpu=gpu, solver=solver, benchmark=benchmark,
                                          condition=condition, replicate=1))
    return {"scope": SCOPE, "original_campaign_sha256": json_digest(cfg), "cells": cells,
            "reason": "User authorized one run per empty text cell; no spreadsheets or extra repetitions."}


def validate_plan(plan, cfg):
    if plan["scope"] != SCOPE or plan["original_campaign_sha256"] != json_digest(cfg):
        raise ValueError("Single-run plan does not match frozen campaign")
    seen = set()
    for cell in plan["cells"]:
        identity = (cell["solver"], cell["benchmark"], cell["condition"])
        if (cell["solver"] not in ASSIGNMENTS.get(cell["gpu"], ())
                or cell["benchmark"] not in TEXT or cell["condition"] not in cfg["conditions"]
                or cell["replicate"] != 1 or identity in seen):
            raise ValueError("Single-run plan contains an unauthorized or duplicate cell")
        seen.add(identity)


def prepare(cfg):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if not path.exists():
        bind_config(path, make_plan(cfg))
    plan = json.loads(path.read_text())
    validate_plan(plan, cfg)
    return plan


def refresh(cfg, plan):
    # Both workers publish into the existing table; serialize complete rewrites.
    with (OUT / ".table.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        Campaign(cfg, RESULTS).update_table()
        done = sum(has_result(cfg, c["solver"], c["benchmark"], c["condition"])
                   for c in plan["cells"])
        write_json(OUT / "progress.json", {"completed": done, "expected": len(plan["cells"]),
            "replicates": 1, "benchmarks": list(TEXT)})
    return done


class RecordedProcess:
    """Monitor an orphaned, exactly identified campaign process without relaunching it."""

    def __init__(self, record):
        self.record, self.pid = record, record["pid"]

    def poll(self):
        # An adopted process cannot be waitpid'ed. The caller must validate the
        # final skill/result artifact before recording successful completion.
        return None if active_process(self.record) else 0

    def wait(self, timeout=None):
        start = time.monotonic()
        while self.poll() is None:
            if timeout is not None and time.monotonic() - start >= timeout:
                raise subprocess.TimeoutExpired(self.record["command"], timeout)
            time.sleep(1)
        return 0


class SingleTextCampaign(Campaign):
    def __init__(self, cfg, out, cells):
        super().__init__(cfg, out, result_out=RESULTS, execution_scope=SCOPE)
        self.cells = {(c["solver"], c["benchmark"], c["condition"], c["replicate"]) for c in cells}

    def adopt_server(self, model):
        path = self.out / "server-process.json"
        if not path.exists():
            return False
        record = json.loads(path.read_text())
        if not active_process(record):
            return False
        command = record["command"]
        source = Path(command[command.index("--model") + 1])
        if command != server_command(model, source, self.cfg):
            raise RuntimeError("Live recorded server does not match the pending model/configuration")
        self.server = RecordedProcess(record)
        return True

    def budget_ready(self, child=None):
        """Pause on unavailable budget data; retry lookup while retaining supervision."""
        if self.read_spend is None:
            self.read_spend = proxy_reader()
        previous = None
        while True:
            ensure_experiments_enabled(SCOPE)
            try:
                spend = check_budget(self.read_spend, self.cfg["proxy_ceiling_usd"])
                write_json(self.out / "proxy-budget.json", {"spend_usd": spend,
                    "ceiling_usd": self.cfg["proxy_ceiling_usd"],
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                if self.paused:
                    if child is not None and child.poll() is None:
                        os.killpg(child.pid, signal.SIGCONT)
                    self.paused = False
                    self.status("running", reason="Budget verified; resumed existing worker", spend_usd=spend)
                return
            except BudgetPause as exc:
                if child is not None and child.poll() is None and not self.paused:
                    os.killpg(child.pid, signal.SIGSTOP)
                self.paused = True
                if str(exc) != previous:
                    self.status("paused_for_budget", reason=str(exc), retry_seconds=15)
                    previous = str(exc)
                time.sleep(15)

    def run_command(self, command, label, env=None, billed=False):
        ensure_experiments_enabled(SCOPE)
        path = self.out / "current-child.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        child = None
        if record and active_process(record):
            if record["command"] != command or bool(record.get("billed")) != billed:
                raise RuntimeError("Live child differs from the authorized command; refusing duplicate work")
            if os.getpgid(record["pid"]) != record["pid"]:
                raise RuntimeError("Recorded child does not own its process group")
            child = RecordedProcess(record)
            state = (Path('/proc') / str(child.pid) / 'status').read_text()
            self.paused = any(line.startswith('State:') and line.split()[1] in ('T', 't')
                              for line in state.splitlines())
        if billed:
            self.budget_ready(child)
        if child is None:
            logs = self.out / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / f"{label}.log").open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            write_json(path, {"pid": child.pid, "command": command, "billed": billed})
        while child.poll() is None:
            time.sleep(5)
            if billed and child.poll() is None:
                self.budget_ready(child)
        if child.poll():
            raise RuntimeError(f"{label} exited {child.poll()}; see its log")

    def evaluate(self, model, benchmark, condition, rep):
        if (model["solver"], benchmark, condition, rep) not in self.cells:
            raise ValueError("Cell is outside the authorized single-run plan")
        if has_result(self.cfg, model["solver"], benchmark, condition):
            return
        super().evaluate(model, benchmark, condition, rep)


def worker(original, plan, gpu):
    out = OUT / f"gpu{gpu}"
    out.mkdir(exist_ok=True)
    cfg = copy.deepcopy(original)
    cfg["serving"].update(gpu=gpu, port=8006 + gpu)
    cells = [c for c in plan["cells"] if c["gpu"] == gpu]
    campaign = SingleTextCampaign(cfg, out, cells)
    with (out / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_config(out / "campaign.json", cfg)
        errors = []
        try:
            for solver in ASSIGNMENTS[gpu]:
                pending = [c for c in cells if c["solver"] == solver and not
                           has_result(original, solver, c["benchmark"], c["condition"])]
                if not pending:
                    continue
                ensure_experiments_enabled(SCOPE)
                model = next(m for m in cfg["models"] if m["solver"] == solver)
                try:
                    if campaign.adopt_server(model):
                        campaign.status("resuming_model", model=model["model"], gpu=gpu)
                    else:
                        campaign.status("waiting_for_gpu", gpu=gpu, solver=solver)
                        while gpu_memory_used(gpu) > 1500:
                            time.sleep(15)
                            ensure_experiments_enabled(SCOPE)
                        campaign.status("starting_model", model=model["model"], gpu=gpu)
                        campaign.start_server(model)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append({"solver": solver, "phase": "model_start", "detail": str(exc)})
                    write_json(out / "failures.json", errors)
                    campaign.stop_server()
                    continue
                for cell in pending:
                    ensure_experiments_enabled(SCOPE)
                    campaign.status("optimizing" if cell["condition"] == "p2s" else "running",
                                    **cell, model=model["model"])
                    try:
                        campaign.evaluate(model, cell["benchmark"], cell["condition"], 1)
                    except BudgetPause:
                        raise
                    except (OSError, ValueError, RuntimeError) as exc:
                        errors.append({**cell, "phase": "evaluation", "detail": str(exc)})
                        write_json(out / "failures.json", errors)
                    refresh(original, plan)
                campaign.stop_server()
        except BudgetPause as exc:
            campaign.status("paused_for_budget", reason=str(exc))
            return
        finally:
            campaign.stop_server()
        done = sum(has_result(original, c["solver"], c["benchmark"], c["condition"]) for c in cells)
        campaign.status("complete" if done == len(cells) else "incomplete",
                        completed=done, expected=len(cells), failed=len(errors))


def supervise(cfg, plan):
    ensure_experiments_enabled(SCOPE)
    with (OUT / ".supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workers = {}
        for gpu in ASSIGNMENTS:
            out = OUT / f"gpu{gpu}"
            out.mkdir(exist_ok=True)
            record = out / "queue-process.json"
            if record.exists() and active_process(json.loads(record.read_text())):
                raise RuntimeError("A single-text worker is already running")
            command = [sys.executable, "-u", "scripts/model_extension_single_text.py", "--worker-gpu", str(gpu)]
            with (out / "queue.log").open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            write_json(record, {"pid": child.pid, "command": command})
            workers[gpu] = child
        while True:
            live = {gpu: p.poll() is None for gpu, p in workers.items()}
            states = {}
            for gpu in workers:
                p = OUT / f"gpu{gpu}/status.json"
                states[str(gpu)] = json.loads(p.read_text()) if p.exists() else {"status": "starting"}
            done = refresh(cfg, plan)
            write_json(OUT / "status.json", {"status": "running" if any(live.values()) else
                       ("complete" if done == len(plan["cells"]) else "incomplete"),
                       "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "completed": done, "expected": len(plan["cells"]), "workers": states})
            if not any(live.values()):
                return
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--worker-gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    plan = prepare(cfg)
    if args.worker_gpu is not None:
        ensure_experiments_enabled(SCOPE)
        worker(cfg, plan, args.worker_gpu)
    elif args.watch:
        supervise(cfg, plan)
    else:
        print(json.dumps({"planned_cells": len(plan["cells"]), "completed": refresh(cfg, plan)}))


if __name__ == "__main__":
    main()
