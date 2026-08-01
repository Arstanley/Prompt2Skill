"""Generic rollout executor over a TaskPackage (text mode).

One rollout = one chat turn: system prompt carries the candidate skill body,
user message is the item's input verbatim; the package's agent-authored
verify.py (sandboxed subprocess) decides pass/fail. No domain code here.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import time
from pathlib import Path

from ..budget import BudgetLedger
from ..graph.model import EvalRecord
from ..ids import rollout_id as make_rollout_id
from ..llm_bridge import LLMBridge
from ..taskpkg import TaskPackage
from .base import RolloutRequest

SYSTEM_TMPL = """You are completing a task. Follow the skill guidance below if present.

{skill_section}Respond with your answer in the format the task requires."""


class TaskPkgExecutor:
    def __init__(self, ledger: BudgetLedger, bridge: LLMBridge, *,
                 package: TaskPackage, max_concurrent: int = 8,
                 rollout_timeout_s: int = 300, max_tokens: int = 1200):
        if package.mode != "text":
            raise NotImplementedError("files-mode executor not wired yet")
        self.ledger = ledger
        self.bridge = bridge
        self.pkg = package
        self.rollout_timeout_s = rollout_timeout_s
        self.max_tokens = max_tokens
        self._sem = asyncio.Semaphore(max_concurrent)

    async def run(self, req: RolloutRequest) -> EvalRecord:
        async with self._sem:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._run_sync, req),
                    timeout=self.rollout_timeout_s)
            except asyncio.TimeoutError:
                rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
                return EvalRecord(rollout_id=rid, node_id=req.node_id,
                                  task_id=req.task.task_id, replicate=req.replicate,
                                  passed=None, error="rollout_timeout",
                                  duration_s=float(self.rollout_timeout_s),
                                  split=req.split)

    def _run_sync(self, req: RolloutRequest) -> EvalRecord:
        from ..operators.gepa_op import _split_frontmatter
        rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
        skill_md = req.skill_dir / "SKILL.md"
        body = ""
        if skill_md.exists():
            _, body = _split_frontmatter(skill_md.read_text(encoding="utf-8"))
        skill_section = f"## Skill\n{body.strip()}\n\n" if body.strip() else ""
        item = self.pkg.items[req.task.task_id]
        messages = [
            {"role": "system", "content": SYSTEM_TMPL.format(skill_section=skill_section)},
            {"role": "user", "content": item["input"]},
        ]
        t0 = time.monotonic()
        passed: bool | None = None
        error: str | None = None
        tail = ""
        try:
            seed = abs(hash((req.node_id, req.task.task_id, req.replicate))) % (2**31)
            response, _ = self.bridge.chat(messages, kind="rollout_llm",
                                           max_tokens=self.max_tokens,
                                           temperature=0.2, seed=seed)
            ok, msg = self.pkg.verify(req.task.task_id, response)
            passed, tail = bool(ok), str(msg)[:300]
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
            response = ""
        duration = time.monotonic() - t0
        trace_path = None
        try:
            req.traces_dir.mkdir(parents=True, exist_ok=True)
            trace_path = str(req.traces_dir / f"{rid}.jsonl.gz")
            with gzip.open(trace_path, "wt", encoding="utf-8") as f:
                for m in messages + [{"role": "assistant", "content": response}]:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
        except Exception:
            trace_path = None
        self.ledger.record("rollout", f"{rid}-meta", 0.0,
                           detail=f"{req.node_id}/{req.task.task_id}/r{req.replicate}")
        return EvalRecord(rollout_id=rid, node_id=req.node_id,
                          task_id=req.task.task_id, replicate=req.replicate,
                          passed=passed, verifier_output_tail=tail,
                          duration_s=round(duration, 2), trace_path=trace_path,
                          error=error[:2000] if error else None, split=req.split)


class TaskPkgAdapter:
    """Benchmark-adapter interface over a TaskPackage."""

    def __init__(self, pkg_dir):
        self.pkg = TaskPackage(pkg_dir)
        spec_p = Path(pkg_dir) / "task_spec.json"
        self._spec = (json.loads(spec_p.read_text(encoding="utf-8"))
                      if spec_p.exists() else {})
        self.domain = self._spec.get("task_name", "taskpkg")

    def split_ids(self) -> dict:
        return self.pkg.split_ids()

    def discover(self, domains=None):
        from ..bench.adapter import Task
        return [Task(task_id=iid, domain=self.domain, task_dir=self.pkg.dir,
                     instructions=str(i["input"]), meta={})
                for iid, i in sorted(self.pkg.items.items())]

    def capability_description(self, domain: str = "") -> str:
        if self._spec:
            return (f"Task: {self._spec.get('task_name', 'unnamed')}. "
                    f"Input: {self._spec.get('input', '')} "
                    f"Expected output: {self._spec.get('output', '')} "
                    f"Notes: {'; '.join(self._spec.get('details', [])[:4])}")
        return str(self.pkg.manifest.get("analysis", "Complete the task."))
