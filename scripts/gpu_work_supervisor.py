"""Restart the recorded GPU queue monitor without signaling experiment workers."""
from __future__ import annotations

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

from prompt2skill.baselines.domain_skills import write_json
from scripts.monitor_domain_baselines import active_process

OUT = ROOT / "runs/gpu-work"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_path = OUT / "monitor-process.json"
        starts = []
        launched_at = time.time()
        while True:
            if (ROOT / "runs/EXPERIMENTS_STOPPED.json").exists():
                print("Experiments stopped by user; supervisor restart disabled.", flush=True)
                return
            record = json.loads(record_path.read_text()) if record_path.exists() else {}
            live = bool(record) and active_process(record)
            heartbeat = OUT / "status.json"
            stale = heartbeat.exists() and time.time() - heartbeat.stat().st_mtime > 180
            if live and stale and time.time() - launched_at > 180:
                # Exact monitor identity only; children have independent sessions.
                os_pid = record["pid"]
                if active_process(record):
                    os.kill(os_pid, signal.SIGTERM)
                    print(json.dumps({"action": "restart_stale_monitor", "pid": os_pid}), flush=True)
                time.sleep(5)
                live = active_process(record)
            if not live:
                starts = [t for t in starts if t > time.time() - 3600]
                if len(starts) >= 6:
                    write_json(OUT / "supervisor-status.json", {"status": "needs_attention", "reason": "monitor repeatedly failed"})
                    time.sleep(30)
                    continue
                command = [sys.executable, "-u", "scripts/gpu_work_monitor.py", "--interval", "30", "--threshold", "20"]
                with (OUT / "monitor.log").open("a") as log:
                    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write_json(record_path, {"pid": child.pid, "command": command})
                launched_at = time.time()
                starts.append(launched_at)
                print(json.dumps({"action": "started_monitor", "pid": child.pid}), flush=True)
            write_json(OUT / "supervisor-status.json", {"status": "watching", "updated_at": time.time()})
            time.sleep(30)


if __name__ == "__main__":
    main()
