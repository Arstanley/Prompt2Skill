"""Task package: the contract between the data agent and the training agent.

A package dir contains:
  manifest.json   {"mode": "text" | "files", "counts": {...}, "analysis": "..."}
  items.json      [{"id", "input", "reference_output", "files": {name: relpath}?}]
  files/<id>/     staged input files for files-mode items
  verify.py       def verify(item: dict, response: str, workdir: str) -> (bool, str)
  split.json      {"train": [...], "val": [...], "test": []}

The verifier runs in a subprocess, with the same host permissions as the
framework. Process separation is not a security sandbox. Calibration: verify must accept each item's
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


def _run_build_script(script_dir: Path, timeout: int = 60) -> str | None:
    try:
        r = subprocess.run([sys.executable, "build.py"], cwd=script_dir,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    if r.returncode != 0:
        return f"script failed: {r.stderr[-400:]}"
    return None


def materialize_items(pkg_dir: Path, items: list[dict]) -> tuple[list[dict], dict]:
    """Execute agent-staged files/<id>/build.py for files-mode items; keep only
    fully materialized ones. The agent authors content; only harness-executed
    code creates binaries — constructive validity for arbitrary artifact tasks.
    """
    kept, dropped = [], {}
    for it in items:
        files = it.get("files")
        if not files:
            kept.append(it)
            continue
        d = Path(pkg_dir) / "files" / str(it["id"])
        needed = [d / f for f in list(files) + list(it.get("reference_files", []))]
        if not all(p.exists() for p in needed):
            if not (d / "build.py").exists():
                dropped[it["id"]] = "no build.py staged"
                continue
            err = _run_build_script(d)
            if err:
                dropped[it["id"]] = err
                continue
        missing = [p.name for p in needed if not p.exists()]
        if missing:
            dropped[it["id"]] = f"build.py did not create: {missing}"
            continue
        kept.append(it)
    return kept, dropped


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

    def _calibrate_files_item(self, iid: str) -> tuple[bool, bool]:
        """Accept-check: workdir where the model 'produced' the expected files.
        Reject-check: workdir left in the unedited starting state.

        Convention: files/<id>/ holds materialized starting files and
        "expected_"-prefixed reference files; a reference file corresponds to
        the starting file named without the prefix.
        """
        import shutil
        item = self.items[iid]
        src = self.dir / "files" / iid
        ref = str(item.get("reference_output", ""))
        starts = [str(f) for f in item.get("files", [])]
        refs = [str(f) for f in item.get("reference_files", [])]

        def _workdir(correct: bool) -> str:
            wd = Path(tempfile.mkdtemp(prefix=f"cal-{iid}-"))
            for f in starts:
                shutil.copy(src / f, wd / f)
            for rf in refs:
                shutil.copy(src / rf, wd / rf)
                target = rf[len("expected_"):] if rf.startswith("expected_") else None
                if correct and target:
                    shutil.copy(src / rf, wd / target)
            return str(wd)

        ok_accept, _ = self.verify(iid, ref, _workdir(correct=True))
        ok_reject, _ = self.verify(iid, ref, _workdir(correct=False))
        return bool(ok_accept), not ok_reject

    def calibrate(self, sample: int = 10) -> tuple[bool, dict]:
        """Verifier must accept reference outputs and reject corrupted ones.

        Text items: reference_output is the response. Files items: the
        response is the state of the workdir — accept = expected files in
        place, reject = starting files untouched.
        """
        ids = list(self.items)[:sample]
        accept = reject = 0
        for iid in ids:
            if self.items[iid].get("files"):
                a, r = self._calibrate_files_item(iid)
                accept += a
                reject += r
                continue
            ref = str(self.items[iid].get("reference_output", ""))
            ok, _ = self.verify(iid, ref)
            accept += bool(ok)
            bad, _ = self.verify(iid, ref[::-1] + " CORRUPTED")
            reject += (not bad)
        report = {"n": len(ids), "ref_accepted": accept, "corrupt_rejected": reject}
        passed = accept >= max(1, int(0.8 * len(ids))) and \
            reject >= max(1, int(0.8 * len(ids)))
        return passed, report
