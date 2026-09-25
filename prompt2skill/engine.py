"""Engine: orchestrates policy -> operator -> store -> allocator until budget exhaustion.

All state durable under run_dir; `run()` is resume-safe (re-invoke on the same
run_dir and it continues: ledger, graph, evals, and policy state all reload).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import traceback
from pathlib import Path

from .alloc.allocators import Allocator
from .bench.spreadsheetbench import SpreadsheetBenchAdapter
from .bench.splits import freeze_split
from .budget import BudgetLedger
from .config import Config
from .graph.store import GraphStore, append_jsonl, now_iso, write_json_atomic
from .llm_bridge import LLMBridge, LLMConfig
from .operators.base import NodeView, OperatorContext, validate_artifact
from .policy.base import EvaluateAction, ExpandAction, PolicyObservation, StopAction
from .policy.graph_search import GraphSearchPolicy
from .rollout.t2s_local import T2SLocalExecutor, bootstrap_t2s

T2S_REPO = Path(__file__).resolve().parents[1] / "third_party" / "Trace2Skill"


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent).stdout.strip()[:12]
    except Exception:
        return "unknown"


class Engine:
    def __init__(self, cfg: Config, run_dir: Path, *, llm: LLMConfig | None = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # single-writer guard: a second engine on the same run dir corrupts the
        # append-only stores (learned twice: dev3 test evals, dev4 duplicate launch)
        import fcntl
        self._lock_f = open(self.run_dir / ".engine.lock", "w")
        try:
            fcntl.flock(self._lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"another engine already holds {self.run_dir}/.engine.lock — "
                "refusing to double-write this run dir") from None
        self._lock_f.write(f"{os.getpid()}\n")
        self._lock_f.flush()
        bootstrap_t2s(T2S_REPO)

        self.ledger = BudgetLedger(self.run_dir / "budget.jsonl",
                                   budget_usd=cfg.run.budget_usd,
                                   budget_tokens=getattr(cfg.run, "budget_tokens", None),
                                   max_rollouts=cfg.run.max_rollouts)
        self.store = GraphStore(self.run_dir)
        self.llm_cfg = llm or LLMConfig()
        self.bridge = LLMBridge(self.llm_cfg, self.ledger)

        preset_split = None
        _SKILLOPT_ENVS = ("searchqa", "livemath", "synthetic_qa")
        if cfg.benchmark.adapter in _SKILLOPT_ENVS:
            from .bench.skillopt_envs import (LiveMathAdapter, SearchQAAdapter,
                                              SyntheticQAAdapter)
            if cfg.benchmark.adapter == "synthetic_qa":
                # cfg.benchmark.root = datagen pool dir (required)
                self.adapter = SyntheticQAAdapter(cfg.benchmark.root)
            else:
                cls = {"searchqa": SearchQAAdapter,
                       "livemath": LiveMathAdapter}[cfg.benchmark.adapter]
                self.adapter = cls(cfg.benchmark.root or None)
            preset_split = self.adapter.split_ids()
        elif cfg.benchmark.adapter == "taskpkg":
            # cfg.benchmark.root = data-agent task package dir
            from .rollout.generic import TaskPkgAdapter
            self.adapter = TaskPkgAdapter(cfg.benchmark.root)
            preset_split = self.adapter.split_ids()
        elif cfg.benchmark.adapter == "synthetic_xlsx":
            # cfg.benchmark.root = xlsx pool dir (dataset.json + split.json)
            self.adapter = SpreadsheetBenchAdapter(cfg.benchmark.root)
            preset_split = json.loads(
                (Path(cfg.benchmark.root) / "split.json").read_text(encoding="utf-8"))
        else:
            self.adapter = SpreadsheetBenchAdapter(cfg.benchmark.root or T2S_REPO)
        tasks = self.adapter.discover()
        split = freeze_split(self.run_dir, tasks, cfg.benchmark.split.seed,
                             cfg.benchmark.split.val_tasks, cfg.benchmark.split.test_tasks,
                             source=cfg.benchmark.split.source, preset=preset_split)
        by_id = {t.task_id: t for t in tasks}
        self.val_tasks = [by_id[t] for t in split["val"]]
        self.test_tasks = [by_id[t] for t in split["test"]]
        self.train_tasks = [by_id[t] for t in split.get("train", [])]

        if cfg.benchmark.adapter == "taskpkg":
            from .rollout.generic import TaskPkgExecutor
            self.executor = TaskPkgExecutor(
                self.ledger, self.bridge, package=self.adapter.pkg,
                max_concurrent=cfg.rollout.max_concurrent,
                rollout_timeout_s=cfg.rollout.timeout_s)
        elif cfg.benchmark.adapter in _SKILLOPT_ENVS:
            from .rollout.skillopt_env import SkillOptEnvExecutor
            self.executor = SkillOptEnvExecutor(
                self.ledger, self.bridge, adapter=self.adapter,
                max_concurrent=cfg.rollout.max_concurrent,
                rollout_timeout_s=cfg.rollout.timeout_s,
                work_root=self.run_dir / "scratch")
        else:
            self.executor = T2SLocalExecutor(
                self.ledger, self.bridge, t2s_repo=T2S_REPO, adapter=self.adapter,
                max_concurrent=cfg.rollout.max_concurrent,
                max_turns=cfg.rollout.max_turns,
                rollout_timeout_s=cfg.rollout.timeout_s,
                work_root=self.run_dir / "scratch")
        priority_ids: set[str] | None = None
        if cfg.benchmark.root:   # pool ships probe difficulty scores?
            diff_p = Path(cfg.benchmark.root) / "difficulty.json"
            if diff_p.exists():
                try:
                    scores = json.loads(diff_p.read_text(encoding="utf-8"))
                    priority_ids = {i for i, p in scores.items() if p < 2}
                except (json.JSONDecodeError, OSError):
                    priority_ids = None
        self.allocator = Allocator(
            self.store, self.executor, self.val_tasks,
            rungs=cfg.allocator.rungs, rung0_tasks=cfg.allocator.rung0_tasks,
            subset_seed=cfg.benchmark.split.seed, priority_ids=priority_ids)

        self.operators = self._build_operators()
        self.policy = self._build_policy()
        self._load_policy_state()
        self._write_manifest()

    # ---------- construction ----------

    def _build_operators(self) -> dict:
        from .operators.aggregate import AggregateOperator
        from .operators.draft import DraftOperator

        oc = self.cfg.operators
        example_pool = self.train_tasks or self.val_tasks
        examples = [t.instructions for t in example_pool[:3]]
        if oc.seed_source == "human":
            from .operators.draft import SeedImportOperator
            root = Path(__file__).resolve().parents[1]
            draft_op = SeedImportOperator(root / oc.seed_path)
        else:
            draft_op = DraftOperator(example_instructions=examples)
        operators = {
            "draft": draft_op,
            "aggregate": AggregateOperator(),
        }
        if "skillopt" in oc.enabled:
            from .operators.skillopt_op import SkillOptOperator
            operators["skillopt"] = SkillOptOperator(max_edits=oc.skillopt_max_edits)
        if "trace2skill" in oc.enabled:
            from .operators.trace2skill_op import Trace2SkillOperator
            operators["trace2skill"] = Trace2SkillOperator()
        if "gepa" in oc.enabled:
            from .operators.gepa_op import GepaOperator
            operators["gepa"] = GepaOperator(components=oc.gepa_components)
        return operators

    def _build_policy(self):
        p = self.cfg.policy.params
        def budget_fraction() -> float:
            v = self.ledger.view()
            fracs = []
            if v.budget_tokens:
                fracs.append(v.spent_tokens / v.budget_tokens)
            if v.max_rollouts:
                fracs.append(v.n_rollouts / v.max_rollouts)
            return min(1.0, max(fracs, default=0.0))
        if self.cfg.policy.name == "graph_search":
            return GraphSearchPolicy(
                enabled_ops=self.cfg.operators.enabled,
                n_roots=p.get("n_roots", 2),
                uct_c0=p.get("uct_c0", 0.5),
                stagnation_k=p.get("stagnation_k", 3),
                global_stagnation_k=p.get("global_stagnation_k", 6),
                aggregate_top_k=self.cfg.operators.aggregate_top_k,
                t2s_min_failures=self.cfg.operators.trace2skill_min_traces,
                max_rung=len(self.cfg.allocator.rungs) - 1,
                rung_cell_counts=[len(self.allocator.cells_for_rung(r))
                                  for r in range(self.allocator.n_rungs())],
                budget_fraction=budget_fraction,
                seed=self.cfg.run.seed)
        if self.cfg.policy.name == "xgepa":
            from .policy.xgepa import ExperiencePool, XGepaPolicy
            self.experience_pool = ExperiencePool(self.run_dir / "experience_pool.jsonl")
            return XGepaPolicy(
                max_rung=len(self.cfg.allocator.rungs) - 1,
                merge_coverage_gain=p.get("merge_coverage_gain", 2),
                promote_top_k=p.get("promote_top_k", 2),
                budget_fraction=budget_fraction,
                seed=self.cfg.run.seed)
        if self.cfg.policy.name == "gepa_loop":
            from .policy.base import StopAction

            class _NoopPolicy:  # gepa_loop drives its own optimize(); engine loop unused
                name = "gepa_loop"
                def decide(self, step): return StopAction("gepa_loop external")
                def observe(self, obs): pass
                def state_dict(self): return {}
                def load_state_dict(self, d): pass
            return _NoopPolicy()
        from .baselines.policies import make_baseline_policy
        return make_baseline_policy(self.cfg, budget_fraction)

    def _write_manifest(self) -> None:
        path = self.run_dir / "manifest.json"
        if path.exists():
            return
        write_json_atomic(path, {
            "config": self.cfg.to_dict(), "code_sha": _git_sha(),
            "llm": vars(self.llm_cfg), "created_at": now_iso(),
            "n_val": len(self.val_tasks), "n_test": len(self.test_tasks)})

    def _load_policy_state(self) -> None:
        p = self.run_dir / "policy_state.json"
        if p.exists():
            self.policy.load_state_dict(json.loads(p.read_text(encoding="utf-8")))

    def _checkpoint(self) -> None:
        write_json_atomic(self.run_dir / "policy_state.json", self.policy.state_dict())

    def _event(self, **kw) -> None:
        append_jsonl(self.run_dir / "events.jsonl", {"ts": now_iso(), **kw})

    # ---------- node views ----------

    def node_view(self, node_id: str) -> NodeView:
        return NodeView(
            meta=self.store.node(node_id), skill_dir=self.store.skill_dir(node_id),
            summary=self.store.summary(node_id),
            records=self.store.eval_records(node_id),
            traces_dir=self.store.traces_dir(node_id))

    # ---------- main loop ----------

    async def run(self, max_steps: int = 10**6) -> dict:
        step = 0
        while step < max_steps:
            if self.ledger.exhausted:
                self._event(event="stop", reason="budget_exhausted", step=step)
                break
            action = self.policy.decide(step)
            self._event(event="decide", step=step, action=repr(action))
            if isinstance(action, StopAction):
                break
            try:
                if isinstance(action, ExpandAction):
                    await self._do_expand(action, step)
                elif isinstance(action, EvaluateAction):
                    await self._do_evaluate(action)
            except Exception as e:  # noqa: BLE001 — log and continue searching
                self._event(event="step_error", step=step,
                            error=f"{type(e).__name__}: {e}",
                            tb=traceback.format_exc()[-2000:])
            self._checkpoint()
            step += 1
        return self.report()

    async def _ensure_train_evidence(self, node_id: str) -> None:
        """SkillOpt-style hygiene: operators reflect over TRAIN rollouts, never
        the gate set. First expansion of a node rolls out a seeded train batch;
        later expansions of the same parent reuse the same evidence."""
        if not self.train_tasks:
            return  # legacy random-split configs: operators fall back to val traces
        want = min(self.cfg.rollout.train_batch, len(self.train_tasks))
        have = self.store.train_cells(node_id)
        if len(have) >= want:
            return
        import random as _random
        rng = _random.Random(f"{self.cfg.run.seed}:{node_id}")
        batch = rng.sample(self.train_tasks, want)
        from .ids import rollout_id as make_rollout_id
        from .rollout.base import RolloutRequest
        skill_dir = self.store.skill_dir(node_id)
        traces_dir = self.store.traces_dir(node_id)
        reqs = [RolloutRequest(
            rollout_id=make_rollout_id(node_id, t.task_id, 0),
            node_id=node_id, skill_dir=skill_dir, task=t, replicate=0,
            traces_dir=traces_dir, split="train")
            for t in batch if (t.task_id, 0) not in have]
        recs = await asyncio.gather(*(self.executor.run(r) for r in reqs))
        for rec in recs:
            self.store.append_eval(rec)
        self._event(event="train_evidence", node=node_id, n=len(recs))

    async def _do_expand(self, action: ExpandAction, step: int) -> None:
        op = self.operators[action.op]
        if action.op not in ("draft", "aggregate"):
            for pid in action.parent_ids:
                await self._ensure_train_evidence(pid)
        parents = [self.node_view(pid) for pid in action.parent_ids]
        if action.op in ("draft", "aggregate") or not parents:
            branch_id = f"b{step:04d}"
        else:
            branch_id = parents[0].meta.branch_id
        staging = self.store.begin_node(action.parent_ids, action.op, branch_id)
        try:
            params: dict = {"step": step}
            pool = getattr(self, "experience_pool", None)
            if pool is not None and action.op == "gepa":
                pp = self.cfg.policy.params
                if pp.get("localized_edits", True):
                    params["localized_edits"] = True
                if pp.get("cross_branch", True):
                    params["extra_reflective_records"] = (
                        pool.as_reflective_records(k=6)
                        + self._lineage_records(action.parent_ids[0], k=3))
            ctx = OperatorContext(
                parents=parents, staging_skill_dir=staging.skill_dir,
                bridge=self.bridge,
                capability_description=self.adapter.capability_description(),
                params=params)
            child = await asyncio.to_thread(op.propose, ctx)
            validate_artifact(staging.skill_dir)
        except Exception as e:
            self.store.fail_node(staging, f"{type(e).__name__}: {e}")
            self.policy.observe(PolicyObservation(
                node_id="", parent_ids=action.parent_ids, op=action.op,
                summary=None, branch_id=branch_id))
            self._event(event="expand_failed", op=action.op, error=str(e)[:500])
            return
        n_before = len(self.store.nodes())
        meta = self.store.commit_node(staging, op_impl_version=op.impl_version,
                                      op_inputs=child.op_inputs)
        aliased = len(self.store.nodes()) == n_before
        self._event(event="committed", node=meta.node_id, op=action.op,
                    aliased=aliased, desc=child.description)
        summary = await self.allocator.evaluate(meta.node_id, rung=0)
        from .graph.model import NodeStatus
        self.store.set_status(meta.node_id, NodeStatus.SCORED)
        self.policy.observe(PolicyObservation(
            node_id=meta.node_id, parent_ids=action.parent_ids, op=action.op,
            summary=summary, branch_id=meta.branch_id, aliased=aliased))
        self._event(event="scored", node=meta.node_id,
                    mean=summary.mean, n=summary.n)
        pool = getattr(self, "experience_pool", None)
        if (pool is not None and action.parent_ids and not aliased
                and hasattr(self.policy, "paired_delta")):
            delta, n_shared = self.policy.paired_delta(meta.node_id,
                                                       action.parent_ids[0])
            pool.add({"node": meta.node_id, "op": action.op,
                      "edit_summary": child.description[:400],
                      "delta": round(delta, 4), "n_shared": n_shared, "why": ""})

    def _lineage_records(self, node_id: str, k: int = 3) -> list[dict]:
        """Branch accept/reject history as reflective records (P1 lineage)."""
        out = []
        try:
            chain = [node_id] + self.store.lineage(node_id)
        except KeyError:
            return out
        for nid in chain[:k]:
            meta = self.store.node(nid)
            s = self.store.summary(nid)
            desc = str(meta.op_inputs.get("edits", "") or meta.op)[:300]
            out.append({
                "Inputs": "(this candidate's own lineage)",
                "Generated Outputs": f"ancestor {nid} ({meta.op}): {desc}",
                "Feedback": f"scored {s.mean:.3f} over {s.n} items.",
            })
        return out

    async def _do_evaluate(self, action: EvaluateAction) -> None:
        summary = await self.allocator.evaluate(action.node_id, action.rung)
        meta = self.store.node(action.node_id)
        self.policy.observe(PolicyObservation(
            node_id=action.node_id, parent_ids=meta.parents, op="evaluate",
            summary=summary, branch_id=meta.branch_id))
        self._event(event="promoted", node=action.node_id, rung=action.rung,
                    mean=summary.mean, n=summary.n)

    # ---------- reporting ----------

    def report(self) -> dict:
        best = None
        for meta in self.store.nodes():
            s = self.store.summary(meta.node_id)
            if s.n and (best is None or s.mean > best["mean"]):
                best = {"node": meta.node_id, "mean": s.mean, "n": s.n,
                        "op": meta.op, "branch": meta.branch_id}
        v = self.ledger.view()
        rep = {"best": best, "spent_tokens": v.spent_tokens,
               "n_rollouts": v.n_rollouts, "n_nodes": len(self.store.nodes())}
        self._event(event="report", **{k: v for k, v in rep.items() if k != "best"},
                    best=best)
        return rep
