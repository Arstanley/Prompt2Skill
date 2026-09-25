"""Rollout executor over SkillOpt's real env rollout code (searchqa first).

One rollout = their envs.<env>.rollout.process_one(item, ...) — their prompt
template, their chat loop, their deterministic evaluator — with the candidate
SKILL.md text injected as skill_content, against local vLLM via their
openai-compatible target backend.

Token capture: their process_one discards the usage dict chat_target returns,
so we wrap chat_target/chat_target_messages once and bill every call.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import shutil
import threading
import time
from pathlib import Path

from ..bench.adapter import Task
from ..bench.skillopt_envs import _SkillOptEnvAdapter, ensure_env_assets_installed
from ..budget import BudgetLedger
from ..graph.model import EvalRecord
from ..ids import rollout_id as make_rollout_id
from ..llm_bridge import LLMBridge
from .base import RolloutRequest

_WRAP_LOCK = threading.Lock()
_WRAPPED = False


def _install_usage_wrapper(ledger: BudgetLedger) -> None:
    """Bill every target-model call from inside their rollout code."""
    global _WRAPPED
    with _WRAP_LOCK:
        if _WRAPPED:
            return
        import itertools
        import skillopt.model as sm
        counter = itertools.count()

        def wrap(fn):
            def inner(*a, **k):
                out = fn(*a, **k)
                try:
                    usage = out[1] if isinstance(out, tuple) else {}
                    ledger.record("rollout_llm", f"soenv-{next(counter):07d}", 0.0,
                                  input_tokens=int(usage.get("prompt_tokens", 0)),
                                  output_tokens=int(usage.get("completion_tokens", 0)))
                except Exception:
                    pass
                return out
            return inner

        sm.chat_target = wrap(sm.chat_target)
        sm.chat_target_messages = wrap(sm.chat_target_messages)
        # env rollout modules import lazily via skillopt.model, but re-point any
        # already-imported direct references too
        import sys
        for name, mod in list(sys.modules.items()):
            if name.startswith("skillopt.envs.") and mod is not None:
                for attr in ("chat_target", "chat_target_messages"):
                    if hasattr(mod, attr):
                        setattr(mod, attr, wrap(getattr(mod, attr)))
        _WRAPPED = True


class SkillOptEnvExecutor:
    """RolloutExecutor over skillopt's process_one for text envs (searchqa)."""

    def __init__(self, ledger: BudgetLedger, bridge: LLMBridge, *,
                 adapter: _SkillOptEnvAdapter, max_concurrent: int = 6,
                 rollout_timeout_s: int = 300,
                 work_root: Path = Path("scratch/rollouts"),
                 keep_workdirs: bool = False):
        self.ledger = ledger
        self.bridge = bridge
        self.adapter = adapter
        self.rollout_timeout_s = rollout_timeout_s
        self.work_root = Path(work_root)
        self.keep_workdirs = keep_workdirs
        self._sem = asyncio.Semaphore(max_concurrent)
        ensure_env_assets_installed(adapter.env_name)
        bridge.configure_skillopt_env()
        from skillopt.model import set_target_backend, set_optimizer_backend
        set_target_backend("openai_chat")
        set_optimizer_backend("openai_chat")
        _install_usage_wrapper(ledger)

    async def run(self, req: RolloutRequest) -> EvalRecord:
        async with self._sem:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._run_sync, req),
                    timeout=self.rollout_timeout_s)
            except asyncio.TimeoutError:
                rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
                self.ledger.record("rollout", f"{rid}-meta", 0.0, detail="timeout")
                return EvalRecord(rollout_id=rid, node_id=req.node_id,
                                  task_id=req.task.task_id, replicate=req.replicate,
                                  passed=None, error="rollout_timeout",
                                  duration_s=float(self.rollout_timeout_s),
                                  split=req.split)

    def _run_sync(self, req: RolloutRequest) -> EvalRecord:
        import importlib
        process_one = importlib.import_module(
            f"skillopt.envs.{self.adapter.env_name}.rollout").process_one

        rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
        out_root = self.work_root / rid       # unique per (task, replicate)
        out_root.mkdir(parents=True, exist_ok=True)
        skill_md = req.skill_dir / "SKILL.md"
        skill_content = skill_md.read_text(encoding="utf-8") if skill_md.exists() else ""
        # their harness injects the raw skill body; our frontmatter is bookkeeping
        from ..operators.gepa_op import _split_frontmatter
        _, skill_content = _split_frontmatter(skill_content)
        item = dict(self.adapter.item(req.task.task_id))

        t0 = time.monotonic()
        passed: bool | None = None
        soft = 0.0
        error: str | None = None
        try:
            result = process_one(item, str(out_root), skill_content)
            passed = bool(result.get("hard"))
            soft = float(result.get("soft", 0.0))
        except Exception as e:  # noqa: BLE001 — harness crash = infra error
            error = f"{type(e).__name__}: {e}"
        duration = time.monotonic() - t0

        trace_path = self._persist_trace(out_root, req.traces_dir, rid,
                                         item_id=str(item.get("id", req.task.task_id)))
        rec = EvalRecord(
            rollout_id=rid, node_id=req.node_id, task_id=req.task.task_id,
            replicate=req.replicate, passed=passed,
            verifier_output_tail=f"soft={soft:.3f}" if error is None else "",
            duration_s=round(duration, 2), trace_path=trace_path,
            error=error[:2000] if error else None, split=req.split,
        )
        self.ledger.record("rollout", f"{rid}-meta", 0.0,
                           detail=f"{req.node_id}/{req.task.task_id}/r{req.replicate}")
        if not self.keep_workdirs:
            shutil.rmtree(out_root, ignore_errors=True)
        return rec

    def _persist_trace(self, out_root: Path, traces_dir: Path, rid: str,
                       item_id: str) -> str | None:
        conv = out_root / "predictions" / item_id / "conversation.json"
        if not conv.exists():
            return None
        traces_dir.mkdir(parents=True, exist_ok=True)
        out = traces_dir / f"{rid}.jsonl.gz"
        try:
            events = json.loads(conv.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        with gzip.open(out, "wt", encoding="utf-8") as f:
            for ev in events:
                role = ev.get("role") or ("assistant" if ev.get("type") == "message"
                                          else "system")
                f.write(json.dumps({"role": role,
                                    "content": str(ev.get("content", ""))}) + "\n")
        return str(out)
