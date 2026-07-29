"""X-GEPA: GEPA re-derived for the skill regime (see plan v3).

Pressures -> mechanisms:
  P1 rollouts scarce   -> shared experience pool + lineage context in reflections
  P2 val noisy/biased  -> paired-delta decisions + reliability-weighted Pareto
  P3 skills are docs   -> localized edits (custom reflection template in the
                          gepa operator) + coverage-triggered sectional merge

Candidate selection reuses GEPA's own pure functions over a reliability-
weighted item matrix. Pairing is structural: the allocator evaluates every
node on the same (task, replicate) grid, so parent/child deltas are computed
on shared items (between-item variance, the dominant noise term, cancels).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from ..graph.model import EvalSummary
from .base import Action, EvaluateAction, ExpandAction, PolicyObservation, StopAction


# ---------- P2: reliability weights (item discrimination) ----------

def item_discrimination(score_rows: dict[str, dict[str, float]]) -> dict[str, float]:
    """Point-biserial-style discrimination per item.

    score_rows: candidate -> {item -> item score in [0,1]}. Returns item ->
    correlation between the item column and candidates' overall means.
    Items that don't separate good candidates from bad ones (or anti-correlate,
    where mislabeled synthetic items land) get low/negative values.
    """
    cands = list(score_rows)
    if len(cands) < 4:
        return {}
    overall = {c: (sum(v.values()) / len(v)) if score_rows[c] else 0.0
               for c, v in score_rows.items()}
    items = {i for v in score_rows.values() for i in v}
    out: dict[str, float] = {}
    for it in items:
        pairs = [(score_rows[c][it], overall[c]) for c in cands if it in score_rows[c]]
        if len(pairs) < 4:
            continue
        xs, ys = zip(*pairs)
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        if vx < 1e-12 or vy < 1e-12:
            out[it] = 0.0  # non-discriminating (always pass / always fail)
            continue
        cov = sum((x - mx) * (y - my) for x, y in pairs)
        out[it] = cov / math.sqrt(vx * vy)
    return out


def reliability_weights(disc: dict[str, float], *, floor: float = 0.05) -> dict[str, float]:
    return {i: max(floor, d) for i, d in disc.items()}


# ---------- policy ----------

@dataclass
class CandStat:
    node_id: str
    by_task: dict[str, float] = field(default_factory=dict)  # item -> pass rate
    n: int = 0
    parent: str | None = None


class XGepaPolicy:
    name = "xgepa"

    def __init__(self, *, max_rung: int = 1, merge_coverage_gain: int = 2,
                 max_frontier_merge_pairs: int = 1, stop_after_steps: int = 10**6,
                 promote_top_k: int = 2, budget_fraction=None, seed: int = 0):
        self.max_rung = max_rung
        self.merge_coverage_gain = merge_coverage_gain
        self.stop_after_steps = stop_after_steps
        self.promote_top_k = promote_top_k
        self.budget_fraction = budget_fraction or (lambda: 0.0)
        self.rng = random.Random(seed)
        self.cands: dict[str, CandStat] = {}
        self.node_rung: dict[str, int] = {}
        self.merged_pairs: set[frozenset] = set()
        self.drafted = False
        self.steps = 0

    # ----- weighted Pareto over GEPA's pure functions -----

    def _matrices(self):
        rows = {c: dict(s.by_task) for c, s in self.cands.items() if s.n > 0}
        disc = item_discrimination(rows)
        w = reliability_weights(disc) if disc else {}
        return rows, w

    def _frontier(self) -> list[str]:
        from gepa.gepa_utils import remove_dominated_programs
        rows, w = self._matrices()
        if not rows:
            return []
        cands = list(rows)
        items = sorted({i for v in rows.values() for i in v})
        use_items = [i for i in items if w.get(i, 1.0) > 0.1] or items
        front: dict[str, set[int]] = {}
        for it in use_items:
            best = max(rows[c].get(it, 0.0) for c in cands)
            front[it] = {k for k, c in enumerate(cands) if rows[c].get(it, 0.0) >= best - 1e-9}
        agg = [sum(rows[c].get(i, 0.0) * w.get(i, 1.0) for i in use_items)
               / max(1e-9, sum(w.get(i, 1.0) for i in use_items)) for c in cands]
        try:
            # returns the PRUNED frontier mapping {item: {surviving indices}}
            pruned = remove_dominated_programs(front, agg)
            survivors = sorted({k for s in pruned.values() for k in s})
        except Exception:
            survivors = list(range(len(cands)))
        kept_ids = [cands[k] for k in survivors] or cands
        kept_ids.sort(key=lambda c: -sum(rows[c].values()))
        return kept_ids

    def _select_parent(self) -> str:
        from gepa.gepa_utils import select_program_candidate_from_pareto_front
        rows, w = self._matrices()
        cands = list(rows)
        items = sorted({i for v in rows.values() for i in v})
        use_items = [i for i in items if w.get(i, 1.0) > 0.1] or items
        front = {}
        for it in use_items:
            best = max(rows[c].get(it, 0.0) for c in cands)
            front[it] = {k for k, c in enumerate(cands) if rows[c].get(it, 0.0) >= best - 1e-9}
        agg = [sum(rows[c].get(i, 0.0) * w.get(i, 1.0) for i in use_items)
               / max(1e-9, sum(w.get(i, 1.0) for i in use_items)) for c in cands]
        try:
            idx = select_program_candidate_from_pareto_front(front, agg, self.rng)
            return cands[idx]
        except Exception:
            return max(cands, key=lambda c: sum(rows[c].values()))

    # ----- P3: coverage-triggered merge -----

    def _merge_pair(self) -> tuple[str, str] | None:
        front = self._frontier()[:6]
        rows, _ = self._matrices()
        best_gain, best_pair = 0, None
        for i in range(len(front)):
            for j in range(i + 1, len(front)):
                a, b = front[i], front[j]
                if frozenset((a, b)) in self.merged_pairs:
                    continue
                ca = {t for t, v in rows[a].items() if v >= 0.5}
                cb = {t for t, v in rows[b].items() if v >= 0.5}
                gain = len(ca | cb) - max(len(ca), len(cb))
                if gain >= self.merge_coverage_gain and gain > best_gain:
                    best_gain, best_pair = gain, (a, b)
        return best_pair

    # ----- decide / observe -----

    def decide(self, step: int) -> Action:
        self.steps = step
        if step >= self.stop_after_steps:
            return StopAction("step cap")
        if not self.drafted:
            return ExpandAction((), "draft")
        scored = {c: s for c, s in self.cands.items() if s.n > 0}
        if not scored:
            return StopAction("no scored candidates")

        pair = self._merge_pair()
        if pair is not None:
            self.merged_pairs.add(frozenset(pair))
            return ExpandAction(pair, "aggregate")

        # late-budget: promote frontier heads to the top rung before budget dies
        if self.budget_fraction() > 0.7:
            for nid in self._frontier()[:self.promote_top_k]:
                if self.node_rung.get(nid, 0) < self.max_rung:
                    self.node_rung[nid] = self.node_rung.get(nid, 0) + 1
                    return EvaluateAction(nid, self.node_rung[nid])

        return ExpandAction((self._select_parent(),), "gepa")

    def observe(self, obs: PolicyObservation) -> None:
        if obs.op == "draft":
            self.drafted = True
        if obs.summary is None or not obs.node_id:
            return
        s: EvalSummary = obs.summary
        by = {t: (p / n if n else 0.0) for t, (p, n) in s.by_task.items()}
        self.cands[obs.node_id] = CandStat(
            node_id=obs.node_id, by_task=by, n=s.n,
            parent=obs.parent_ids[0] if obs.parent_ids else None)

    # ----- paired delta (used by the engine hook for lesson distillation) -----

    def paired_delta(self, child: str, parent: str) -> tuple[float, int]:
        a, b = self.cands.get(child), self.cands.get(parent)
        if not a or not b:
            return 0.0, 0
        shared = set(a.by_task) & set(b.by_task)
        if not shared:
            return 0.0, 0
        d = sum(a.by_task[t] - b.by_task[t] for t in shared) / len(shared)
        return d, len(shared)

    # ----- persistence -----

    def state_dict(self) -> dict:
        return {"cands": {c: {"by_task": s.by_task, "n": s.n, "parent": s.parent}
                          for c, s in self.cands.items()},
                "node_rung": self.node_rung,
                "merged_pairs": [sorted(p) for p in self.merged_pairs],
                "drafted": self.drafted}

    def load_state_dict(self, d: dict) -> None:
        self.cands = {c: CandStat(node_id=c, by_task=v.get("by_task", {}),
                                  n=v.get("n", 0), parent=v.get("parent"))
                      for c, v in d.get("cands", {}).items()}
        self.node_rung = {k: int(v) for k, v in d.get("node_rung", {}).items()}
        self.merged_pairs = {frozenset(p) for p in d.get("merged_pairs", [])}
        self.drafted = d.get("drafted", False)


# ---------- P1: experience pool ----------

class ExperiencePool:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lessons: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self.lessons.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def add(self, lesson: dict) -> None:
        self.lessons.append(lesson)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(lesson, ensure_ascii=False) + "\n")

    def select(self, k: int = 6) -> list[dict]:
        """Recent + biggest-effect lessons (both signs — failures teach too)."""
        recent = self.lessons[-3:]
        by_effect = sorted(self.lessons[:-3], key=lambda l: -abs(l.get("delta", 0)))
        out, seen = [], set()
        for l in recent + by_effect:
            key = l.get("edit_summary", "")[:80]
            if key in seen:
                continue
            seen.add(key)
            out.append(l)
            if len(out) >= k:
                break
        return out

    def as_reflective_records(self, k: int = 6) -> list[dict]:
        recs = []
        for l in self.select(k):
            sign = "IMPROVED" if l.get("delta", 0) > 0 else "HURT or did nothing"
            recs.append({
                "Inputs": "(lesson from a previous candidate in this run)",
                "Generated Outputs": l.get("edit_summary", ""),
                "Feedback": f"That edit {sign} weighted validation score by "
                            f"{l.get('delta', 0):+.3f} over {l.get('n_shared', 0)} "
                            f"shared items. {l.get('why', '')}",
            })
        return recs
