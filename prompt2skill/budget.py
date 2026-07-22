"""Append-only cost ledger. Single source of truth for matched-budget comparisons.

Every rollout AND every operator/analyst LLM call must append an event here.
Thread-safe: Trace2Skill's evolver fans out LLM calls from a ThreadPoolExecutor.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from .graph.store import append_jsonl, now_iso, read_jsonl


@dataclass(frozen=True)
class BudgetView:
    spent_usd: float
    spent_tokens: int            # input + output tokens (cache reads excluded)
    n_rollouts: int
    budget_usd: float | None
    budget_tokens: int | None
    max_rollouts: int | None

    @property
    def remaining_usd(self) -> float:
        return float("inf") if self.budget_usd is None else max(0.0, self.budget_usd - self.spent_usd)

    @property
    def exhausted(self) -> bool:
        if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
            return True
        if self.budget_tokens is not None and self.spent_tokens >= self.budget_tokens:
            return True
        if self.max_rollouts is not None and self.n_rollouts >= self.max_rollouts:
            return True
        return False


class BudgetLedger:
    def __init__(self, path: Path, budget_usd: float | None = None,
                 budget_tokens: int | None = None, max_rollouts: int | None = None):
        self.path = Path(path)
        self.budget_usd = budget_usd
        self.budget_tokens = budget_tokens
        self.max_rollouts = max_rollouts
        self._lock = threading.Lock()
        self._spent = 0.0
        self._tokens = 0
        self._rollouts = 0
        self._seen_refs: set[str] = set()
        for ev in read_jsonl(self.path):
            self._absorb(ev)

    def _absorb(self, ev: dict) -> None:
        ref = ev.get("ref")
        if ref is not None and ref in self._seen_refs:
            return  # double-billing guard (resume replays, retries with same ref)
        if ref is not None:
            self._seen_refs.add(ref)
        self._spent += float(ev.get("usd", 0.0))
        self._tokens += int(ev.get("in_tok", 0)) + int(ev.get("out_tok", 0))
        if ev.get("kind") == "rollout":
            self._rollouts += 1

    def record(self, kind: str, ref: str, usd: float, *, input_tokens: int = 0,
               output_tokens: int = 0, cache_read_tokens: int = 0,
               detail: str = "") -> None:
        """kind: 'rollout' | 'operator_llm' | 'analyst_llm' | 'verifier' ..."""
        ev = {"ts": now_iso(), "kind": kind, "ref": ref, "usd": round(usd, 6),
              "in_tok": input_tokens, "out_tok": output_tokens,
              "cache_read_tok": cache_read_tokens}
        if detail:
            ev["detail"] = detail
        with self._lock:
            if ref in self._seen_refs:
                return
            append_jsonl(self.path, ev)
            self._absorb(ev)

    def view(self) -> BudgetView:
        with self._lock:
            return BudgetView(self._spent, self._tokens, self._rollouts,
                              self.budget_usd, self.budget_tokens, self.max_rollouts)

    @property
    def exhausted(self) -> bool:
        return self.view().exhausted
