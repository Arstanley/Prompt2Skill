"""Supervise only the authorized reviewer pilot, with bounded retries and time."""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "runs/reviewer-comparisons"
sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from scripts import reviewer_comparisons as exp


def main():
    with (OUT / ".supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = exp.read(OUT / "config.json")
        path = OUT / "deadline.json"
        if not path.exists():
            exp.freeze(path, {"started_at": time.time(), "deadline": time.time() + 3600 * cfg["max_hours"]})
        # Verify the immutable implementation, not credentials or unrelated files.
        for name, expected in exp.read(OUT / "source-manifest.json").items():
            if hashlib.sha256((OUT / "source" / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError("Frozen implementation hash mismatch: " + name)
        child = None
        try:
            for attempt in range(3):
                exp.enabled()
                command = [sys.executable, "-u", str(OUT / "source/scripts/reviewer_comparisons.py"), "run"]
                with (OUT / "worker.log").open("ab") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ), stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                exp.write(OUT / "worker-process.json", {"pid": child.pid, "command": command, "attempt": attempt, "at": time.time()})
                while child.poll() is None:
                    exp.enabled()
                    exp.write(OUT / "supervisor-status.json", {"phase": "running", "child_pid": child.pid, "attempt": attempt, "at": time.time()})
                    time.sleep(15)
                phase = exp.read(OUT / "status.json").get("phase")
                if child.returncode == 0 or phase == "paused_budget":
                    break
                if attempt < 2:
                    time.sleep(30)
            exp.write(OUT / "supervisor-status.json", {"phase": phase, "exit_code": child.returncode, "at": time.time()})
        except BaseException as exc:
            exp.status("stopped", error=str(exc))
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        finally:
            exp.report(cfg)
            # Release only this pilot's owned server after the bounded queue ends.
            server = exp.read(OUT / "server-process.json")
            try:
                actual = Path(f"/proc/{server['pid']}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
                if actual == server["command"] and os.getpgid(server["pid"]) == server["pid"]:
                    os.killpg(server["pid"], signal.SIGTERM)
            except (FileNotFoundError, ProcessLookupError):
                pass


if __name__ == "__main__":
    main()
