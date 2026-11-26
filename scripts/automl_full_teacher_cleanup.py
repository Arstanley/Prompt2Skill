"""Release this campaign's local teacher after successful completion."""
import json
import os
from pathlib import Path
import signal
import time

OUT = Path(__file__).resolve().parents[1] / "runs/automl-full-prompt2model"

while True:
    status = OUT / "status.json"
    if status.exists() and json.loads(status.read_text()).get("phase") == "complete":
        record = json.loads((OUT / "teacher-process.json").read_text())
        process = Path("/proc") / str(record["pid"]) / "cmdline"
        if process.exists():
            command = process.read_bytes().decode().rstrip("\0").split("\0")
            if command != record["command"]:
                raise RuntimeError("Teacher process identity changed; refusing to stop it")
            os.killpg(record["pid"], signal.SIGTERM)
        (OUT / "teacher-released.json").write_text(json.dumps({"at": time.time(), "pid": record["pid"]}) + "\n")
        break
    time.sleep(30)
