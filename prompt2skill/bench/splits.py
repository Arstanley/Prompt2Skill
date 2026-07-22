"""Deterministic task splits, frozen to split.json at run start."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .adapter import Task
from ..graph.store import write_json_atomic


def make_split(tasks: list[Task], seed: int, val_tasks: int, test_tasks: int) -> dict:
    ids = sorted(t.task_id for t in tasks)
    if val_tasks + test_tasks > len(ids):
        raise ValueError(f"split wants {val_tasks}+{test_tasks} tasks, only {len(ids)} available")
    rng = random.Random(seed)
    rng.shuffle(ids)
    return {"val": sorted(ids[:val_tasks]),
            "test": sorted(ids[val_tasks:val_tasks + test_tasks]),
            "seed": seed}


def freeze_split(run_dir: Path, tasks: list[Task], seed: int,
                 val_tasks: int, test_tasks: int) -> dict:
    """Create split.json once; on resume, return the existing one untouched."""
    path = Path(run_dir) / "split.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    split = make_split(tasks, seed, val_tasks, test_tasks)
    write_json_atomic(path, split)
    return split
