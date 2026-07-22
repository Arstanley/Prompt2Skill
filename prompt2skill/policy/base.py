"""Search policy protocol and action types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..graph.model import EvalSummary


@dataclass(frozen=True)
class ExpandAction:
    parent_ids: tuple[str, ...]    # () => draft a new root
    op: str


@dataclass(frozen=True)
class EvaluateAction:
    node_id: str
    rung: int


@dataclass(frozen=True)
class StopAction:
    reason: str


Action = ExpandAction | EvaluateAction | StopAction


@dataclass
class PolicyObservation:
    node_id: str
    parent_ids: tuple[str, ...]
    op: str
    summary: EvalSummary | None    # None => expansion failed
    branch_id: str = ""
    aliased: bool = False


class SearchPolicy(Protocol):
    name: str

    def decide(self, step: int) -> Action: ...
    def observe(self, obs: PolicyObservation) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, d: dict) -> None: ...
