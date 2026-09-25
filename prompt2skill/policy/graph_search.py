"""The unbundled graph-search policy (the research contribution).

Per step: UCT-select a parent among scored nodes (decaying exploration),
pick an operator via per-operator improvement stats under preconditions,
detect branch/global stagnation to trigger consolidation/aggregation, and
optionally buy evaluation rungs when the top two candidates are statistically
indistinguishable.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ..graph.model import EvalSummary
from ..graph.values import beta_mean
from .base import Action, EvaluateAction, ExpandAction, PolicyObservation, StopAction


@dataclass
class NodeStat:
    node_id: str
    branch_id: str
    mean: float = 0.0
    n: int = 0
    lower: float = 0.0
    upper: float = 1.0
    passes: int = 0


@dataclass
class BranchStat:
    best: float = -1.0
    consecutive_fails: int = 0
    n_failure_traces: int = 0      # accumulated failed rollouts along the branch


class GraphSearchPolicy:
    name = "graph_search"

    def __init__(self, *, enabled_ops: list[str], n_roots: int = 2,
                 uct_c0: float = 0.5, stagnation_k: int = 3,
                 global_stagnation_k: int = 6, aggregate_top_k: int = 3,
                 t2s_min_failures: int = 6, max_rung: int = 2,
                 rung_cell_counts: list[int] | None = None,
                 budget_fraction=None, seed: int = 0):
        self.enabled_ops = enabled_ops
        self.n_roots = n_roots
        self.uct_c0 = uct_c0
        self.stagnation_k = stagnation_k
        self.global_stagnation_k = global_stagnation_k
        self.aggregate_top_k = aggregate_top_k
        self.t2s_min_failures = t2s_min_failures
        self.max_rung = max_rung
        # cumulative valid-cell count per rung, from the allocator's actual
        # geometry; the old hardcoded thresholds silently blocked promotion on
        # other rung shapes (dev4-searchqa: rung0=24 read as "already top rung")
        self.rung_cell_counts = rung_cell_counts or []
        # callable returning fraction of budget spent in [0,1]; drives the schedule
        self.budget_fraction = budget_fraction or (lambda: 0.0)
        self.rng = random.Random(seed)

        self.nodes: dict[str, NodeStat] = {}
        self.branches: dict[str, BranchStat] = {}
        self.node_rung: dict[str, int] = {}
        self.op_stats: dict[str, list[float]] = {op: [] for op in enabled_ops}
        self.global_best = -1.0
        self.steps_since_global_improve = 0
        self.roots_drafted = 0
        self.last_aggregate_step = -10**9

    # ---------- decide ----------

    def decide(self, step: int) -> Action:
        if self.roots_drafted < self.n_roots and "draft" in self.enabled_ops:
            return ExpandAction((), "draft")
        scored = [s for s in self.nodes.values() if s.n > 0]
        if not scored:
            return StopAction("no scored nodes and no drafts left")

        # global stagnation -> aggregate across branch bests
        if ("aggregate" in self.enabled_ops
                and self.steps_since_global_improve >= self.global_stagnation_k
                and step - self.last_aggregate_step > self.global_stagnation_k):
            bests = self._branch_bests()
            if len(bests) >= 2:
                self.last_aggregate_step = step
                # one aggregation per stagnation episode, not one per k steps
                self.steps_since_global_improve = 0
                return ExpandAction(tuple(bests[:self.aggregate_top_k]), "aggregate")

        # buy information when top-2 overlap and rungs remain
        top = sorted(scored, key=lambda s: s.mean, reverse=True)
        if len(top) >= 2:
            a, b = top[0], top[1]
            if a.lower < b.upper and self.node_rung.get(a.node_id, 0) < self.max_rung:
                explore_late = self.budget_fraction() > 0.5
                if explore_late:
                    rung = self.node_rung.get(a.node_id, 0) + 1
                    # record on issue: allocator rungs don't map back cleanly
                    # from n, so a no-op promote would otherwise loop forever
                    self.node_rung[a.node_id] = rung
                    return EvaluateAction(a.node_id, rung)

        parent = self._select_parent(scored)
        op = self._select_op(parent)
        return ExpandAction((parent.node_id,), op)

    def _select_parent(self, scored: list[NodeStat]) -> NodeStat:
        total_n = sum(s.n for s in scored) or 1
        c = self.uct_c0 * (1.0 - 0.8 * min(1.0, self.budget_fraction()))

        def uct(s: NodeStat) -> float:
            return beta_mean(s.passes, s.n) + c * math.sqrt(math.log(total_n + 1) / s.n)

        return max(scored, key=uct)

    def _select_op(self, parent: NodeStat) -> str:
        bstat = self.branches.get(parent.branch_id, BranchStat())
        candidates = [op for op in self.enabled_ops if op in ("skillopt", "gepa")]
        if ("trace2skill" in self.enabled_ops
                and bstat.n_failure_traces >= self.t2s_min_failures):
            candidates.append("trace2skill")
            if bstat.consecutive_fails >= self.stagnation_k:
                # stagnant branch: strongly prefer consolidation
                return "trace2skill"
        if not candidates:
            return "skillopt"
        # optimistic mean improvement per op, with exploration prior
        def score(op: str) -> float:
            hist = self.op_stats.get(op, [])
            prior = 0.02
            m = (sum(hist) + prior) / (len(hist) + 1)
            bonus = math.sqrt(1.0 / (len(hist) + 1))
            return m + 0.05 * bonus + self.rng.random() * 1e-6
        return max(candidates, key=score)

    def _branch_bests(self) -> list[str]:
        best_per_branch: dict[str, NodeStat] = {}
        for s in self.nodes.values():
            if s.n == 0:
                continue
            cur = best_per_branch.get(s.branch_id)
            if cur is None or s.mean > cur.mean:
                best_per_branch[s.branch_id] = s
        ranked = sorted(best_per_branch.values(), key=lambda s: s.mean, reverse=True)
        return [s.node_id for s in ranked]

    # ---------- observe ----------

    def observe(self, obs: PolicyObservation) -> None:
        if obs.op == "draft":
            self.roots_drafted += 1
        if obs.summary is None:      # failed expansion: mild penalty on the op
            self.op_stats.setdefault(obs.op, []).append(-0.01)
            return
        s = obs.summary
        lo, hi = s.bounds
        stat = NodeStat(node_id=obs.node_id, branch_id=obs.branch_id,
                        mean=s.mean, n=s.n, lower=lo, upper=hi, passes=s.passes)
        self.nodes[obs.node_id] = stat
        self.node_rung[obs.node_id] = max(self.node_rung.get(obs.node_id, 0),
                                          self._rung_guess(s.n))

        b = self.branches.setdefault(obs.branch_id, BranchStat())
        b.n_failure_traces += s.n - s.passes
        parent_mean = None
        if obs.parent_ids:
            p = self.nodes.get(obs.parent_ids[0])
            parent_mean = p.mean if p else None
        if obs.op in self.op_stats and parent_mean is not None:
            self.op_stats[obs.op].append(s.mean - parent_mean)
        if s.mean > b.best + 1e-9:
            b.best = s.mean
            b.consecutive_fails = 0
        else:
            b.consecutive_fails += 1
        if s.mean > self.global_best + 1e-9:
            self.global_best = s.mean
            self.steps_since_global_improve = 0
        else:
            self.steps_since_global_improve += 1

    def _rung_guess(self, n: int) -> int:
        """Highest rung whose full cell count this node has reached."""
        if not self.rung_cell_counts:
            return 0  # unknown geometry: never block promotion
        rung = 0
        for i, cells in enumerate(self.rung_cell_counts):
            if n >= cells:
                rung = i
        return rung

    # ---------- persistence ----------

    def state_dict(self) -> dict:
        return {
            "nodes": {k: vars(v) for k, v in self.nodes.items()},
            "branches": {k: vars(v) for k, v in self.branches.items()},
            "node_rung": self.node_rung,
            "op_stats": self.op_stats,
            "global_best": self.global_best,
            "steps_since_global_improve": self.steps_since_global_improve,
            "roots_drafted": self.roots_drafted,
            "last_aggregate_step": self.last_aggregate_step,
        }

    def load_state_dict(self, d: dict) -> None:
        self.nodes = {k: NodeStat(**v) for k, v in d.get("nodes", {}).items()}
        self.branches = {k: BranchStat(**v) for k, v in d.get("branches", {}).items()}
        self.node_rung = {k: int(v) for k, v in d.get("node_rung", {}).items()}
        self.op_stats = {k: list(v) for k, v in d.get("op_stats", {}).items()}
        self.global_best = d.get("global_best", -1.0)
        self.steps_since_global_improve = d.get("steps_since_global_improve", 0)
        self.roots_drafted = d.get("roots_drafted", 0)
        self.last_aggregate_step = d.get("last_aggregate_step", -10**9)
