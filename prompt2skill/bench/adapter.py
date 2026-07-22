"""Benchmark adapter protocol and Task model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Task:
    task_id: str            # directory name, e.g. "sales-pivot-analysis"
    domain: str             # taxonomy category, e.g. "finance-economics"
    task_dir: Path          # absolute path to the task package
    instructions: str       # prompt body of task.md (what the agent sees)
    difficulty: str = ""
    meta: dict = field(default_factory=dict)


class BenchmarkAdapter(Protocol):
    def discover(self, domains: list[str] | None = None) -> list[Task]: ...
    def capability_description(self, domain: str) -> str: ...
