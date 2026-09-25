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


SKILLOPT_SPLIT_DIR = (Path(__file__).resolve().parents[2] / "third_party"
                      / "skillopt_splits" / "spreadsheetbench")


def load_skillopt_split(tasks: list[Task]) -> dict:
    """SkillOpt's published train 80 / val 40 / test 280 split of Verified-400.

    Train supplies operator trace evidence, val is the gate/score set, test is
    evaluated once — mirroring their trainer's data hygiene exactly.
    """
    known = {t.task_id for t in tasks}
    out = {"source": "skillopt_id_split"}
    for name in ("train", "val", "test"):
        ids = [str(d["id"]) for d in json.loads(
            (SKILLOPT_SPLIT_DIR / f"{name}.json").read_text(encoding="utf-8"))]
        missing = [i for i in ids if i not in known]
        if missing:
            raise ValueError(f"skillopt split {name}: {len(missing)} ids not in dataset "
                             f"(e.g. {missing[:3]})")
        out[name] = sorted(ids)
    return out


def freeze_split(run_dir: Path, tasks: list[Task], seed: int,
                 val_tasks: int, test_tasks: int, *,
                 source: str = "random", preset: dict | None = None) -> dict:
    """Create split.json once; on resume, return the existing one untouched.

    preset: an adapter-supplied published split (e.g. SearchQA's 400/200/1400)
    used verbatim instead of sampling.
    """
    path = Path(run_dir) / "split.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if preset is not None:
        split = dict(preset)
    elif source == "skillopt":
        split = load_skillopt_split(tasks)
    else:
        split = make_split(tasks, seed, val_tasks, test_tasks)
    write_json_atomic(path, split)
    return split
