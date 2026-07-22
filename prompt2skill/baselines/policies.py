"""Baseline policies: the real systems' outer-loop semantics in our engine.

- skillopt_greedy: single lineage, skillopt operator only, acceptance via
  skillopt's own evaluate_gate (their pure comparator, their semantics).
- trace2skill_scripted: their documented pipeline — draft, pool rollouts,
  consolidate, (optionally) consolidate again, stop.

The GEPA baseline runs gepa.optimize() end-to-end (baselines/gepa_loop.py),
not through this policy interface.
"""
from __future__ import annotations

from ..policy.base import Action, EvaluateAction, ExpandAction, PolicyObservation, StopAction


class SkillOptGreedyPolicy:
    name = "skillopt_greedy"

    def __init__(self, max_rung: int = 1, max_consecutive_failures: int = 6,
                 max_edit_steps: int | None = None):
        self.head: str | None = None
        self.head_mean = -1.0
        self.best_mean = -1.0
        self.best_step = 0
        self.step_count = 0
        self.max_rung = max_rung
        self.max_consecutive_failures = max_consecutive_failures
        self.consecutive_failures = 0
        self.max_edit_steps = max_edit_steps   # SkillOpt paper: 4 epochs x 2 = 8
        self.edit_steps = 0
        self.drafted = False
        self.pending_eval: str | None = None

    def decide(self, step: int) -> Action:
        if not self.drafted:
            return ExpandAction((), "draft")
        if self.pending_eval is not None:
            nid, self.pending_eval = self.pending_eval, None
            return EvaluateAction(nid, self.max_rung)
        if self.head is None:
            return StopAction("draft failed")
        if self.consecutive_failures >= self.max_consecutive_failures:
            return StopAction("operator kept rejecting steps")
        if self.max_edit_steps is not None and self.edit_steps >= self.max_edit_steps:
            return StopAction(f"completed {self.max_edit_steps} edit steps (paper budget)")
        self.edit_steps += 1
        return ExpandAction((self.head,), "skillopt")

    def observe(self, obs: PolicyObservation) -> None:
        self.step_count += 1
        if obs.summary is None:
            self.consecutive_failures += 1
        else:
            self.consecutive_failures = 0
        if obs.op == "draft":
            self.drafted = True
            if obs.summary is not None:
                self.head, self.head_mean = obs.node_id, obs.summary.mean
                self.best_mean = obs.summary.mean
                self.pending_eval = obs.node_id  # evaluate head at full rung once
            return
        if obs.summary is None:
            return
        if obs.op == "evaluate":
            if obs.node_id == self.head:
                self.head_mean = obs.summary.mean
                self.best_mean = max(self.best_mean, self.head_mean)
            return
        accepted = self._gate(obs.summary.mean)
        if accepted:
            self.head, self.head_mean = obs.node_id, obs.summary.mean
            self.best_mean = max(self.best_mean, obs.summary.mean)
            self.best_step = self.step_count
            self.pending_eval = obs.node_id

    def _gate(self, cand_mean: float) -> bool:
        """skillopt's own gate where importable; strict improvement fallback."""
        try:
            from skillopt.evaluation.gate import evaluate_gate
            res = evaluate_gate(
                candidate_skill="c", cand_hard=cand_mean,
                current_skill="h", current_score=self.head_mean,
                best_skill="b", best_score=self.best_mean,
                best_step=self.best_step, global_step=self.step_count)
            decision = getattr(res, "decision", res)
            return "accept" in str(decision)
        except Exception:
            return cand_mean > self.head_mean

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in
                ("head", "head_mean", "best_mean", "best_step", "step_count",
                 "drafted", "pending_eval", "consecutive_failures", "edit_steps")}

    def load_state_dict(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)


class Trace2SkillScriptedPolicy:
    name = "trace2skill_scripted"

    def __init__(self, n_consolidations: int = 2, max_rung: int = 1):
        self.n_consolidations = n_consolidations
        self.max_rung = max_rung
        self.phase = 0                 # 0 draft, 1.. consolidations, done -> stop
        self.current: str | None = None
        self.pending_eval: str | None = None

    def decide(self, step: int) -> Action:
        if self.pending_eval is not None:
            nid, self.pending_eval = self.pending_eval, None
            return EvaluateAction(nid, self.max_rung)
        if self.phase == 0:
            return ExpandAction((), "draft")
        if self.current is None:
            return StopAction("previous phase failed")
        if self.phase <= self.n_consolidations:
            return ExpandAction((self.current,), "trace2skill")
        return StopAction("scripted pipeline complete")

    def observe(self, obs: PolicyObservation) -> None:
        if obs.op == "evaluate":
            return
        self.phase += 1
        if obs.summary is not None:
            self.current = obs.node_id
            self.pending_eval = obs.node_id  # full-pool evaluation before next phase

    def state_dict(self) -> dict:
        return {"phase": self.phase, "current": self.current,
                "pending_eval": self.pending_eval}

    def load_state_dict(self, d: dict) -> None:
        self.phase = d.get("phase", 0)
        self.current = d.get("current")
        self.pending_eval = d.get("pending_eval")


def make_baseline_policy(cfg, budget_fraction):
    name = cfg.policy.name
    max_rung = len(cfg.allocator.rungs) - 1
    if name == "skillopt_greedy":
        return SkillOptGreedyPolicy(
            max_rung=max_rung,
            max_edit_steps=cfg.policy.params.get("max_edit_steps"))
    if name == "trace2skill_scripted":
        return Trace2SkillScriptedPolicy(
            n_consolidations=cfg.policy.params.get("n_consolidations", 2),
            max_rung=max_rung)
    raise ValueError(f"unknown policy {name!r}")
