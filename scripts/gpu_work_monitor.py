"""Monitor GPU activity and recover stopped supervisors for approved campaigns.

Keeps real queued experiments moving. Does not create synthetic GPU load, change
experiment budgets, resume budget-paused work, or signal unrelated GPU processes.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import write_json  # noqa: E402
from scripts.monitor_domain_baselines import active_process  # noqa: E402

OUT = ROOT / "runs/gpu-work"
QUEUES = (
    ("model-extension", "scripts/model_extension.py", 1),
    ("model-extension-gpu0", "scripts/model_extension_gpu0.py", 0),
    ("seed-initialization", "scripts/seed_initialization_ablation.py", 0),
    ("seed-initialization-qwen8b", ["scripts/seed_initialization_ablation.py",
      "--config", "configs/seed_initialization_qwen8b.json", "--out", "runs/seed-initialization-qwen8b"], 0),
    ("seed-initialization-gpt55", ["scripts/seed_initialization_ablation.py",
      "--config", "configs/seed_initialization_gpt55.json", "--out", "runs/seed-initialization-gpt55"], None),
    ("optional-examples", "scripts/optional_examples_ablation.py", 0),
)


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def restart_decision(status: dict, queue_live: bool, dependents_live: bool,
                     recent_restarts: int) -> str:
    if queue_live:
        return "running"
    phase = status.get("status", "")
    if phase in {"complete", "incomplete", "paused_for_budget", "stopped_by_user"}:
        return phase
    if dependents_live:
        return "needs_attention_live_child_without_supervisor"
    if recent_restarts >= 3:
        return "needs_attention_repeated_failure"
    if phase in {"blocked", "running", "starting_model", "waiting_for_current_round", "waiting_for_gpu",
                 "waiting_for_campaign", "finishing_current_evaluation"}:
        return "restart"
    return "not_scheduled"


def sample_gpus() -> list[dict]:
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    result = []
    for line in raw.splitlines():
        index, utilization, memory = map(int, line.split(","))
        result.append({"gpu": index, "utilization_percent": utilization, "memory_used_mib": memory})
    return result


def check_queue(directory: str, script: str | list[str], gpu: int | None, history: list[dict]) -> dict:
    root = ROOT / "runs" / directory
    status = load(root / "status.json")
    record = load(root / "queue-process.json")
    live = bool(record) and active_process(record)
    dependents = [root / "current-child.json", root / "server-process.json"]
    dependents += list(root.glob("*/current-child.json"))
    children_live = any((r := load(p)) and active_process(r) for p in dependents)
    recent = sum(e["queue"] == directory and e["time"] > time.time() - 3600 for e in history)
    action = restart_decision(status, live, children_live, recent)
    if action == "restart":
        command = [sys.executable, "-u", *([script] if isinstance(script, str) else script), "--watch"]
        with (root / "queue.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(root / "queue-process.json", {"pid": child.pid, "command": command})
        event = {"queue": directory, "time": time.time(), "pid": child.pid}
        history.append(event)
        write_json(OUT / "restarts.json", history)
        print(json.dumps({"action": "restarted_supervisor", **event}), flush=True)
    return {"queue": directory, "gpu": gpu, "action": action, "experiment_status": status.get("status")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=20.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("interval must be at least five seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history_path = OUT / "restarts.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        samples = []
        low_counts = {}
        previous = None
        while True:
            if (ROOT / "runs/EXPERIMENTS_STOPPED.json").exists():
                print("Experiments stopped by user; monitoring/restarts disabled.", flush=True)
                return
            gpu_error = None
            try:
                gpus = sample_gpus()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                gpus = []
                gpu_error = type(exc).__name__
            now = time.time()
            samples.append((now, gpus))
            samples = [s for s in samples if s[0] >= now - 6 * 3600]
            queues = []
            for q in QUEUES:
                try:
                    queues.append(check_queue(*q, history))
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    queues.append({"queue": q[0], "gpu": q[2], "action": "needs_attention",
                                   "error": type(exc).__name__})
            for gpu in gpus:
                index = gpu["gpu"]
                low_counts[index] = low_counts.get(index, 0) + 1 if gpu["utilization_percent"] < args.threshold else 0
                gpu["consecutive_low_samples"] = low_counts[index]
                values = [item["utilization_percent"] for _, group in samples for item in group if item["gpu"] == index]
                gpu["observed_window_mean_percent"] = sum(values) / len(values)
            snapshot = {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "threshold_percent": args.threshold, "window_coverage_seconds": now - samples[0][0],
                        "gpus": gpus, "queues": queues}
            if gpu_error:
                snapshot["gpu_sample_error"] = gpu_error
            write_json(OUT / "status.json", snapshot)
            with (OUT / "samples.jsonl").open("a") as handle:
                handle.write(json.dumps(snapshot) + "\n")
            state = [(g["gpu"], g["consecutive_low_samples"] >= 3) for g in gpus], [(q["queue"], q["action"]) for q in queues]
            if state != previous:
                print(json.dumps(snapshot), flush=True)
                previous = state
            if args.once:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
