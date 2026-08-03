"""Files-mode TaskPackage support.

Generic half (any artifact task): materialize_items() executes each item's
agent-staged files/<id>/build.py in isolation and confirms the declared
files/reference_files exist. The agent authors content; only harness-executed
code creates binaries — constructive validity for arbitrary artifact tasks.

Benchmark half (evaluation glue, allowed to be task-aware per the product
principle): to_spreadsheetbench_pool() maps a materialized xlsx package onto
the SpreadsheetBench harness layout (dataset.json + spreadsheet/<id>/...) with
mechanically derived answer_position, calibrated with the REAL comparator.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def _run_script(script_dir: Path, timeout: int = 60) -> str | None:
    try:
        r = subprocess.run([sys.executable, "build.py"], cwd=script_dir,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    if r.returncode != 0:
        return f"script failed: {r.stderr[-400:]}"
    return None


def materialize_items(pkg_dir: Path, items: list[dict]) -> tuple[list[dict], dict]:
    """Execute build.py for files-mode items; keep only fully materialized ones."""
    kept, dropped = [], {}
    for it in items:
        files = it.get("files")
        if not files:
            kept.append(it)
            continue
        d = Path(pkg_dir) / "files" / str(it["id"])
        needed = [d / f for f in files + it.get("reference_files", [])]
        if not all(p.exists() for p in needed):
            if not (d / "build.py").exists():
                dropped[it["id"]] = "no build.py staged"
                continue
            err = _run_script(d)
            if err:
                dropped[it["id"]] = err
                continue
        missing = [p.name for p in needed if not p.exists()]
        if missing:
            dropped[it["id"]] = f"build.py did not create: {missing}"
            continue
        kept.append(it)
    return kept, dropped


# ---------- SpreadsheetBench evaluation glue (xlsx-aware, bench-side only) ----

def _answer_position(init: Path, golden: Path) -> str:
    import openpyxl
    from openpyxl.utils import get_column_letter
    wi = openpyxl.load_workbook(init)
    wg = openpyxl.load_workbook(golden)
    parts = []
    for name in wg.sheetnames:
        sg = wg[name]
        si = wi[name] if name in wi.sheetnames else None
        rows = cols = None
        for row in sg.iter_rows():
            for c in row:
                v_init = (si.cell(row=c.row, column=c.column).value
                          if si is not None else None)
                if c.value != v_init:
                    rows = ((c.row, c.row) if rows is None
                            else (min(rows[0], c.row), max(rows[1], c.row)))
                    cols = ((c.column, c.column) if cols is None
                            else (min(cols[0], c.column), max(cols[1], c.column)))
        if rows is not None:
            parts.append(f"{name}!{get_column_letter(cols[0])}{rows[0]}:"
                         f"{get_column_letter(cols[1])}{rows[1]}")
    return ",".join(parts)


def _comparator_ok(golden: Path, other: Path, answer_position: str) -> bool:
    t2s = Path(__file__).resolve().parents[2] / "third_party" / "Trace2Skill"
    for p in (str(t2s), str(t2s / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spreadsheetbench_support as sb
    ok, _ = sb.compare_workbooks(str(golden), str(other), answer_position)
    return bool(ok)


def to_spreadsheetbench_pool(pkg_dir: Path, out_dir: Path) -> dict:
    """Materialized files-mode package -> SpreadsheetBench-format pool dir.

    Expects each item to have exactly one .xlsx in files (the starting
    workbook) and one in reference_files (the expected result). Items whose
    changed-region the real comparator can't validate are dropped.
    """
    pkg_dir, out_dir = Path(pkg_dir), Path(out_dir)
    items = json.loads((pkg_dir / "items.json").read_text(encoding="utf-8"))
    dataset, dropped = [], {}
    for it in items:
        iid = str(it["id"])
        d = pkg_dir / "files" / iid
        try:
            init = d / next(f for f in it["files"] if f.endswith(".xlsx"))
            golden = d / next(f for f in it.get("reference_files", [])
                              if f.endswith(".xlsx"))
        except (StopIteration, KeyError):
            dropped[iid] = "no xlsx in files/reference_files"
            continue
        ap = _answer_position(init, golden)
        if not ap:
            dropped[iid] = "no changed cells"
            continue
        if not _comparator_ok(golden, golden, ap) or _comparator_ok(golden, init, ap):
            dropped[iid] = "comparator calibration failed"
            continue
        tdir = out_dir / "spreadsheet" / iid
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(init, tdir / f"1_{iid}_init.xlsx")
        shutil.copy(golden, tdir / f"1_{iid}_golden.xlsx")
        (tdir / "prompt.txt").write_text(it["input"], encoding="utf-8")
        dataset.append({"id": iid, "instruction": it["input"],
                        "instruction_type": "synthetic",
                        "answer_position": ap,
                        "spreadsheet_path": f"spreadsheet/{iid}"})
    (out_dir / "dataset.json").write_text(
        json.dumps(dataset, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"kept": len(dataset), "dropped": dropped}
