"""GEPA baseline: the REAL gepa.optimize() loop over our rollout executor.

Their loop, their Pareto selection, their reflective proposer; our executor
supplies scores (pass/fail per task) and traces feed make_reflective_dataset.
Budget comparability: every rollout is billed to the shared ledger; their
max_metric_calls is set to the same rollout cap the other arms get.
"""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

from ..bench.adapter import Task
from ..graph.store import write_json_atomic
from ..operators.base import ensure_frontmatter
from ..rollout.base import RolloutRequest
from ..ids import rollout_id as make_rollout_id


class P2SGepaAdapter:
    """GEPAAdapter over the local executor (modeled on their TerminusAdapter)."""

    # optional GEPAAdapter protocol member; their engine getattr-probes it
    propose_new_texts = None

    def __init__(self, executor, store_dir: Path, replicate_base: int = 0):
        self.executor = executor
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._eval_count = 0
        # one persistent loop: the executor's semaphore binds to the loop that
        # first acquires it, so per-call asyncio.run() would break on call 2
        self._loop = asyncio.new_event_loop()

    def _run_batch(self, batch: list[Task], skill_dir: Path, tag: str):
        async def go():
            # replicate = batch index: GEPA minibatches can repeat a task, and
            # duplicate rollout ids race on the staging dir (dev3 crash)
            reqs = [RolloutRequest(
                rollout_id=make_rollout_id(tag, t.task_id, i),
                node_id=tag, skill_dir=skill_dir, task=t, replicate=i,
                traces_dir=self.store_dir / "traces" / tag)
                for i, t in enumerate(batch)]
            return await asyncio.gather(*(self.executor.run(r) for r in reqs))
        return self._loop.run_until_complete(go())

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch
        self._eval_count += 1
        tag = f"gepa{self._eval_count:04d}"
        with tempfile.TemporaryDirectory(prefix="gepa-cand-") as tmp:
            skill_dir = Path(tmp) / "skill"
            skill_dir.mkdir()
            text = ensure_frontmatter(candidate["SKILL.md"], "xlsx",
                                      "Spreadsheet manipulation procedures")
            (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
            recs = self._run_batch(list(batch), skill_dir, tag)
        scores = [1.0 if r.passed else 0.0 for r in recs]
        outputs = [{"task_id": r.task_id, "passed": r.passed, "error": r.error}
                   for r in recs]
        trajectories = None
        if capture_traces:
            trajectories = []
            for r, t in zip(recs, batch):
                trajectories.append({
                    "task": t.task_id, "instruction": t.instructions,
                    "passed": bool(r.passed),
                    "verifier": r.verifier_output_tail[:800],
                    "trace_path": r.trace_path,
                })
        return EvaluationBatch(outputs=outputs, scores=scores,
                               trajectories=trajectories)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        import gzip, json
        out = {}
        for comp in components_to_update:
            records = []
            for traj, score in zip(eval_batch.trajectories or [],
                                   eval_batch.scores):
                transcript = ""
                tp = traj.get("trace_path")
                if tp and Path(tp).exists():
                    msgs = []
                    with gzip.open(tp, "rt", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            try:
                                o = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(o, dict) and o.get("role") not in (None, "system"):
                                msgs.append(f"[{o['role']}] {str(o.get('content'))[:1200]}")
                    transcript = "\n".join(msgs)[-8000:]
                records.append({
                    "Inputs": traj.get("instruction", "")[:2000],
                    "Generated Outputs": transcript,
                    "Feedback": ("PASSED." if score >= 1.0 else
                                 f"FAILED. Verifier: {traj.get('verifier') or 'wrong output'}"),
                })
            out[comp] = records
        return out


def run_gepa_baseline(cfg, run_dir: Path, engine) -> dict:
    """engine supplies executor/bridge/val split; gepa.optimize drives the search."""
    import gepa

    run_dir = Path(run_dir)
    adapter = P2SGepaAdapter(engine.executor, run_dir / "gepa_artifacts")
    # seed parity with the other arms: a cold-start draft, not a human skill
    seed_path = run_dir / "seed_skill" / "SKILL.md"
    if not seed_path.exists():
        from ..operators.base import OperatorContext
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        engine.operators["draft"].propose(OperatorContext(
            parents=[], staging_skill_dir=seed_path.parent,
            bridge=engine.bridge,
            capability_description=engine.adapter.capability_description()))
    seed_text = seed_path.read_text(encoding="utf-8")
    trainset = engine.train_tasks or engine.val_tasks
    result = gepa.optimize(
        seed_candidate={"SKILL.md": seed_text},
        trainset=trainset,                       # reflection minibatches (train 80)
        valset=engine.val_tasks if engine.train_tasks else None,  # Pareto/gate (val 40)
        adapter=adapter,
        reflection_lm=engine.bridge.gepa_lm(),
        max_metric_calls=cfg.run.max_rollouts,
        reflection_minibatch_size=min(6, len(trainset)),
        run_dir=str(run_dir / "gepa_state"),
        display_progress_bar=False,
    )
    best = result.best_candidate
    best_dir = run_dir / "best_skill"
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / "SKILL.md").write_text(
        ensure_frontmatter(best["SKILL.md"], "xlsx", "GEPA-optimized skill"),
        encoding="utf-8")
    summary = {"best_val_score": getattr(result, "val_aggregate_scores", None),
               "n_candidates": len(getattr(result, "candidates", []) or [])}
    write_json_atomic(run_dir / "gepa_summary.json", summary)
    return summary
