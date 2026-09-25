"""Evaluation allocators: decide which (task, replicate) cells to run for a node.

Rungs are cumulative grids over the FIXED val split; every node is evaluated on
the same cells (paired comparison / common random numbers). Completed cells are
derived from evals.jsonl, so resume naturally tops up only what's missing.
"""
from __future__ import annotations

import asyncio
import random
from pathlib import Path

from ..bench.adapter import Task
from ..graph.store import GraphStore
from ..rollout.base import RolloutRequest
from ..ids import rollout_id as make_rollout_id


class Allocator:
    """rungs: list of {"tasks": "subset"|"full", "reps": int} — cumulative."""

    def __init__(self, store: GraphStore, executor, val_tasks: list[Task], *,
                 rungs: list[dict], rung0_tasks: int, subset_seed: int = 0,
                 priority_ids: set[str] | None = None):
        self.store = store
        self.executor = executor
        self.val_tasks = sorted(val_tasks, key=lambda t: t.task_id)
        self.rungs = rungs
        rng = random.Random(subset_seed)
        ids = [t.task_id for t in self.val_tasks]
        rng.shuffle(ids)
        # difficulty-aware screening: known-discriminating items (e.g. the
        # pool's probe-failed frontier) go into the rung-0 subset first — a
        # random subset of a mostly-easy pool separates nothing (all
        # candidates tie at ~the subset's easy-item ceiling)
        if priority_ids:
            ids.sort(key=lambda i: 0 if i in priority_ids else 1)
        self._subset_ids = set(sorted(ids[:min(rung0_tasks, len(ids))]))
        self._by_id = {t.task_id: t for t in self.val_tasks}

    def n_rungs(self) -> int:
        return len(self.rungs)

    def cells_for_rung(self, rung: int) -> set[tuple[str, int]]:
        cells: set[tuple[str, int]] = set()
        for r in self.rungs[:rung + 1]:
            ids = (self._subset_ids if r["tasks"] == "subset"
                   else {t.task_id for t in self.val_tasks})
            for tid in ids:
                for rep in range(int(r["reps"])):
                    cells.add((tid, rep))
        return cells

    def missing_cells(self, node_id: str, rung: int) -> list[tuple[str, int]]:
        done = self.store.completed_cells(node_id)
        return sorted(self.cells_for_rung(rung) - done)

    async def evaluate(self, node_id: str, rung: int):
        """Run all missing cells for the rung; returns the refreshed summary."""
        missing = self.missing_cells(node_id, rung)
        if missing:
            skill_dir = self.store.skill_dir(node_id)
            traces_dir = self.store.traces_dir(node_id)
            reqs = [RolloutRequest(
                rollout_id=make_rollout_id(node_id, tid, rep),
                node_id=node_id, skill_dir=skill_dir,
                task=self._by_id[tid], replicate=rep, traces_dir=traces_dir)
                for tid, rep in missing]
            recs = await asyncio.gather(*(self.executor.run(r) for r in reqs))
            for rec in recs:
                self.store.append_eval(rec)
        return self.store.summary(node_id)
