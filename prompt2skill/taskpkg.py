"""Task package: the contract between the data agent and the training agent.

A package dir contains:
  manifest.json   {"mode": "text" | "files", "counts": {...}, "analysis": "..."}
  items.json      [{"id", "input", "reference_output", "files": {name: relpath}?}]
  files/<id>/     staged input files for files-mode items
  verify.py       def verify(item: dict, response: str, workdir: str) -> (bool, str)
  split.json      {"train": [...], "val": [...], "test": []}

The verifier runs OUT OF PROCESS (sandbox) — agent-authored code never runs in
the engine process. Calibration: verify must accept each item's
reference_output and reject a corrupted version, or the package is invalid.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

VERIFY_DRIVER = """import json, sys
sys.path.insert(0, {pkg!r})
from verify import verify
item = json.loads(sys.argv[1])
response = sys.stdin.read()
workdir = sys.argv[2]
try:
    ok, msg = verify(item, response, workdir)
except Exception as e:
    ok, msg = False, f"verifier error: {{type(e).__name__}}: {{e}}"
print(json.dumps({{"ok": bool(ok), "msg": str(msg)[:500]}}))
"""


class TaskPackage:
    def __init__(self, pkg_dir: str | Path):
        self.dir = Path(pkg_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.items = {str(i["id"]): i for i in
                      json.loads((self.dir / "items.json").read_text(encoding="utf-8"), strict=False)}
        self.mode = self.manifest.get("mode", "text")
        if not (self.dir / "verify.py").exists():
            raise FileNotFoundError(f"{self.dir}/verify.py missing")

    def split_ids(self) -> dict:
        s = json.loads((self.dir / "split.json").read_text(encoding="utf-8"))
        s.setdefault("test", [])
        s["source"] = "taskpkg"
        return s

    def verify(self, item_id: str, response: str, workdir: str | Path = "",
               timeout: int = 60) -> tuple[bool, str]:
        """Run the package verifier in a subprocess."""
        item = self.items[item_id]
        driver = VERIFY_DRIVER.format(pkg=str(self.dir.resolve()))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(driver)
            driver_path = f.name
        try:
            r = subprocess.run(
                [sys.executable, driver_path, json.dumps(item), str(workdir)],
                input=response, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "verifier timeout"
        finally:
            Path(driver_path).unlink(missing_ok=True)
        try:
            out = json.loads(r.stdout.strip().splitlines()[-1])
            return bool(out["ok"]), str(out.get("msg", ""))
        except Exception:
            return False, f"verifier crashed: {r.stderr[-300:]}"

    def calibrate(self, sample: int = 10) -> tuple[bool, dict]:
        """Verifier must accept reference outputs and reject corrupted ones."""
        ids = list(self.items)[:sample]
        accept = reject = 0
        for iid in ids:
            ref = str(self.items[iid].get("reference_output", ""))
            ok, _ = self.verify(iid, ref)
            accept += bool(ok)
            bad, _ = self.verify(iid, ref[::-1] + " CORRUPTED")
            reject += (not bad)
        report = {"n": len(ids), "ref_accepted": accept, "corrupt_rejected": reject}
        passed = accept >= max(1, int(0.8 * len(ids))) and \
            reject >= max(1, int(0.8 * len(ids)))
        return passed, report
