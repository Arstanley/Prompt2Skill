"""SpreadsheetBench (verified-400) adapter over the Trace2Skill submodule data.

Dataset lives entirely in-repo: dataset.json (400 tasks) + per-task
spreadsheet/<id>/{1_<id>_init.xlsx, 1_<id>_golden.xlsx}. Scoring is the
deterministic openpyxl comparator from spreadsheetbench_support.
"""
from __future__ import annotations

import json
from pathlib import Path

from .adapter import Task

DOMAIN = "spreadsheetbench"


class SpreadsheetBenchAdapter:
    def __init__(self, root: str | Path):
        """root = the Trace2Skill repo; data expected under data/spreadsheetbench_verified."""
        self.repo = Path(root)
        if (self.repo / "dataset.json").exists():   # synthetic pool dir
            self.data_dir = self.repo
        else:
            self.data_dir = self.repo / "data" / "spreadsheetbench_verified" / "spreadsheetbench_verified_400"
        self.dataset_json = self.data_dir / "dataset.json"
        if not self.dataset_json.exists():
            raise FileNotFoundError(f"dataset.json not found at {self.dataset_json}")

    def discover(self, domains: list[str] | None = None) -> list[Task]:
        if domains and DOMAIN not in domains:
            return []
        out: list[Task] = []
        for d in json.loads(self.dataset_json.read_text(encoding="utf-8")):
            tid = str(d["id"])
            out.append(Task(
                task_id=tid, domain=DOMAIN, task_dir=self.data_dir / "spreadsheet" / tid,
                instructions=d["instruction"],
                meta={
                    "instruction_type": d.get("instruction_type", ""),
                    "answer_position": d.get("answer_position", ""),
                    "spreadsheet_path": d.get("spreadsheet_path", f"spreadsheet/{tid}"),
                },
            ))
        return out

    def golden_file(self, task: Task) -> Path:
        return task.task_dir / f"1_{task.task_id}_golden.xlsx"

    def init_file(self, task: Task) -> Path:
        return task.task_dir / f"1_{task.task_id}_init.xlsx"

    def capability_description(self, domain: str = DOMAIN) -> str:
        tasks = self.discover()
        types = sorted({t.meta["instruction_type"] for t in tasks})
        return (
            f"Domain: professional spreadsheet manipulation (SpreadsheetBench). The agent "
            f"receives an input .xlsx file and a natural-language instruction, and must "
            f"produce an output .xlsx via shell commands (python/openpyxl available). "
            f"{len(tasks)} tasks spanning: {', '.join(types)}. Answers are verified "
            f"cell-by-cell against a hidden reference at specified ranges, so exact "
            f"values, formats, and cached formula results matter."
        )
