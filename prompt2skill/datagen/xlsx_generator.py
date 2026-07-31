"""Synthetic SpreadsheetBench-style items: (init.xlsx, instruction, golden.xlsx).

Each item is produced by an LLM-written, deterministic openpyxl script that
builds BOTH workbooks — golden = init with the instruction applied — executed
in a scratch dir with a timeout. Verification of candidate skills stays the
benchmark's own compare_workbooks, so item validity is programmatic (R2-immune:
knowing facts doesn't help; the script IS the ground truth).

Pool layout mimics the real dataset so SpreadsheetBenchAdapter reads it as-is:
  <pool>/dataset.json + <pool>/spreadsheet/<id>/{1_<id>_init.xlsx,
  1_<id>_golden.xlsx, prompt.txt} + <pool>/split.json (train/val, test empty)
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ITEM_SYSTEM = (
    "You create synthetic evaluation items for a spreadsheet-editing model. "
    "Each item = a realistic small Excel workbook, a user request (written like "
    "a spreadsheet help-forum post), and the expected result workbook. Reply "
    "with STRICT JSON only:\n"
    '{"instruction": "<the forum-style user request>",\n'
    ' "build_script": "<self-contained Python using openpyxl that creates '
    "init.xlsx (the input workbook) and golden.xlsx (init with the request "
    'applied) in the current directory>"}\n'
    "Rules for build_script: deterministic (no randomness, no dates from the "
    "clock); realistic messy data (10-80 rows, plausible names/amounts/dates, "
    "some noise rows the request must filter or skip); the golden must differ "
    "from init exactly and only as the request demands; write plain VALUES, "
    "never Excel formulas (compute results in Python); write both files; "
    "no imports beyond openpyxl/standard library."
)

ITEM_TMPL = """Task the model is being built for:
{task_prompt}

Create item #{idx}. Vary the scenario (domain of the data, sheet names, operation
type: filtering, cross-sheet matching, aggregation, sorting, conditional edits,
formatting-preserving moves). {style}Reply with the JSON only."""


def _run_build_script(script: str, dest: Path, timeout: int = 45) -> str | None:
    """Execute in a temp dir; move init/golden into dest. Returns error or None."""
    with tempfile.TemporaryDirectory(prefix="xlsxgen-") as td:
        tdp = Path(td)
        (tdp / "build.py").write_text(script, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "build.py"], cwd=td,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout"
        if r.returncode != 0:
            return f"script failed: {r.stderr[-400:]}"
        init, golden = tdp / "init.xlsx", tdp / "golden.xlsx"
        if not init.exists() or not golden.exists():
            return "missing init.xlsx or golden.xlsx"
        if init.read_bytes() == golden.read_bytes():
            return "init identical to golden"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(init), dest / "init.xlsx")
        shutil.move(str(golden), dest / "golden.xlsx")
    return None


def _answer_position(init: Path, golden: Path) -> str:
    """Bounding box of changed cells per sheet, in Sheet!A1:B9 comparator format."""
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
                    rows = (c.row if rows is None else min(rows[0], c.row),
                            c.row if rows is None else max(rows[1], c.row))
                    cols = (c.column if cols is None else min(cols[0], c.column),
                            c.column if cols is None else max(cols[1], c.column))
        if rows is not None:
            parts.append(f"{name}!{get_column_letter(cols[0])}{rows[0]}:"
                         f"{get_column_letter(cols[1])}{rows[1]}")
    return ",".join(parts)


def _verify_item(item_dir: Path, answer_position: str) -> str | None:
    """Their comparator must accept golden-vs-golden and reject init-vs-golden."""
    t2s = Path(__file__).resolve().parents[2] / "third_party" / "Trace2Skill"
    if str(t2s) not in sys.path:
        sys.path.insert(0, str(t2s))
    import spreadsheetbench_support as sb
    if not answer_position:
        return "no changed cells found (empty answer_position)"
    g, i = item_dir / "golden.xlsx", item_dir / "init.xlsx"
    ok, _ = sb.compare_workbooks(str(g), str(g), answer_position)
    if not ok:
        return "comparator rejects golden-vs-golden"
    ok, _ = sb.compare_workbooks(str(g), str(i), answer_position)
    if ok:
        return "comparator passes init-vs-golden (no-op item)"
    return None


def generate_xlsx_pool(bridge, task_prompt: str, out_dir: Path, *,
                       n_items: int = 60, seed: int = 0,
                       style_examples: list[str] | None = None,
                       val_fraction: float = 0.6,
                       max_attempts_factor: int = 3) -> dict:
    from .router import _parse_json
    out_dir = Path(out_dir)
    sheet_root = out_dir / "spreadsheet"
    style = ""
    if style_examples:
        style = ("Match the tone of these real user requests:\n"
                 + "\n".join(f"- {e[:300]}" for e in style_examples[:3]) + "\n")
    dataset, dropped = [], {"parse": 0, "script": 0, "verify": 0, "dup": 0}
    seen = set()
    attempts = 0
    while len(dataset) < n_items and attempts < n_items * max_attempts_factor:
        attempts += 1
        text = bridge.chat_text(
            [{"role": "system", "content": ITEM_SYSTEM},
             {"role": "user", "content": ITEM_TMPL.format(
                 task_prompt=task_prompt, idx=attempts, style=style)}],
            kind="datagen_llm", temperature=0.9, max_tokens=4000)
        obj = _parse_json(text)
        instr = str(obj.get("instruction", "")).strip()
        script = str(obj.get("build_script", ""))
        if not instr or "openpyxl" not in script:
            dropped["parse"] += 1
            continue
        key = frozenset(instr.lower().split())
        if any(len(key & s) / max(1, len(key | s)) > 0.7 for s in seen):
            dropped["dup"] += 1
            continue
        iid = f"syn-{hashlib.sha1(instr.encode()).hexdigest()[:10]}"
        item_dir = sheet_root / iid
        err = _run_build_script(script, item_dir)
        ap = ""
        if err is None:
            try:
                ap = _answer_position(item_dir / "init.xlsx", item_dir / "golden.xlsx")
            except Exception as e:  # unreadable workbook etc.
                err = f"diff failed: {e}"
            if err is None:
                err = _verify_item(item_dir, ap)
            kind = "verify"
        else:
            kind = "script"
        if err is not None:
            dropped[kind] += 1
            shutil.rmtree(item_dir, ignore_errors=True)
            continue
        seen.add(key)
        # benchmark file naming so SpreadsheetBenchAdapter + executor work as-is
        (item_dir / f"1_{iid}_init.xlsx").write_bytes((item_dir / "init.xlsx").read_bytes())
        (item_dir / f"1_{iid}_golden.xlsx").write_bytes((item_dir / "golden.xlsx").read_bytes())
        (item_dir / "prompt.txt").write_text(instr, encoding="utf-8")
        (item_dir / "build.py.txt").write_text(script, encoding="utf-8")
        dataset.append({"id": iid, "instruction": instr,
                        "instruction_type": "synthetic",
                        "answer_position": ap, "spreadsheet_path": f"spreadsheet/{iid}"})
    (out_dir / "dataset.json").write_text(json.dumps(dataset, indent=1), encoding="utf-8")
    ids = [d["id"] for d in dataset]
    random.Random(seed).shuffle(ids)
    n_val = int(len(ids) * val_fraction)
    split = {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]),
             "test": [], "source": "synthetic_xlsx"}
    (out_dir / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    manifest = {"counts": {k: len(v) for k, v in split.items() if isinstance(v, list)},
                "attempts": attempts, "dropped": dropped}
    (out_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=1),
                                                encoding="utf-8")
    return manifest
