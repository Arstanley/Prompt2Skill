"""Core graph data model: nodes, edges, eval records, summaries."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

from .values import wilson_interval


class NodeStatus(str, Enum):
    PENDING = "pending"          # operator running; staging dir only
    ARTIFACT_READY = "ready"     # skill committed, no/partial evals
    SCORED = "scored"            # at least one allocator rung completed
    FAILED = "failed"            # operator error or invalid artifact


@dataclass(frozen=True)
class NodeMeta:
    node_id: str
    parents: tuple[str, ...]     # () for roots; >1 for aggregate
    op: str                      # draft | skillopt | trace2skill | gepa | aggregate
    op_impl_version: str         # pip version / submodule sha of the wrapped optimizer
    branch_id: str
    content_hash: str
    status: str                  # NodeStatus value
    created_at: str              # ISO timestamp
    op_inputs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["parents"] = list(self.parents)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "NodeMeta":
        d = dict(d)
        d["parents"] = tuple(d.get("parents", ()))
        return cls(**d)


@dataclass(frozen=True)
class EvalRecord:
    rollout_id: str
    node_id: str
    task_id: str
    replicate: int
    passed: bool | None          # None => infra error, excluded from pass rates
    verifier_exit: int | None = None
    verifier_output_tail: str = ""
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    duration_s: float = 0.0
    skill_loaded: bool | None = None
    trace_path: str | None = None
    error: str | None = None     # timeout | api_error | verifier_error | ...
    split: str = "val"           # val = scoring/gate; train = operator evidence only

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EvalRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class EvalSummary:
    """Derived from EvalRecords; never persisted as ground truth."""
    node_id: str
    n: int = 0                   # valid rollouts (passed is not None)
    passes: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    by_task: dict[str, tuple[int, int]] = field(default_factory=dict)  # task -> (passes, n)

    @property
    def mean(self) -> float:
        return self.passes / self.n if self.n else 0.0

    @property
    def bounds(self) -> tuple[float, float]:
        return wilson_interval(self.passes, self.n)

    @property
    def lower(self) -> float:
        return self.bounds[0]

    @property
    def upper(self) -> float:
        return self.bounds[1]

def summarize(node_id: str, records: list[EvalRecord]) -> tuple[EvalSummary, set[tuple[str, int]]]:
    """Build a summary plus the set of completed (task, replicate) cells.

    Only split=="val" records count toward the pass rate and cells — train
    rollouts are operator evidence, never score. A cell counts as completed if
    any attempt for it produced a valid (non-error) result; later attempts for
    an already-valid cell are ignored to keep pass rates unbiased under retries.
    """
    s = EvalSummary(node_id=node_id)
    seen: set[tuple[str, int]] = set()
    for r in records:
        s.cost_usd += r.cost_usd
        if getattr(r, "split", "val") != "val":
            continue
        if r.passed is None:
            s.errors += 1
            continue
        cell = (r.task_id, r.replicate)
        if cell in seen:
            continue
        seen.add(cell)
        s.n += 1
        s.passes += int(r.passed)
        p, n = s.by_task.get(r.task_id, (0, 0))
        s.by_task[r.task_id] = (p + int(r.passed), n + 1)
    return s, seen
