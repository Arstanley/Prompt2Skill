"""Rollout executor protocol."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..bench.adapter import Task
from ..graph.model import EvalRecord


@dataclass(frozen=True)
class RolloutRequest:
    rollout_id: str
    node_id: str
    skill_dir: Path          # the candidate skill directory to inject
    task: Task
    replicate: int
    traces_dir: Path         # where to persist the trajectory for operators
    split: str = "val"       # val = scoring; train = operator evidence


class RolloutExecutor(Protocol):
    async def run(self, req: RolloutRequest) -> EvalRecord: ...
