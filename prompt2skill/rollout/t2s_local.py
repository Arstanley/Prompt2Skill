"""Rollout executor running Trace2Skill's real spreadsheet agent in-process.

One rollout = CLISkillPreloadedAgent (their ReAct + bash agent) on one
SpreadsheetBench instance with the CANDIDATE skill preloaded, LLM = local vLLM
via our billed BridgeClient, verdict = their deterministic compare_workbooks
against the golden workbook.

Notes:
- Their CLI's {xlsx, xlsx-122B, xlsx-35B} trio validation lives only in
  run_spreadsheetbench.py; the agent itself loads whatever skills_dir contains,
  and injects skills[0]. We stage the candidate as <root>/xlsx/ so behavior
  matches their canonical setup with exactly one skill loaded.
- Their bash tool executes on the host (their design); workspaces are isolated
  per rollout under work_root.
- Replicate variance: per-rollout sampling seed = f(node, task, replicate), which
  also bypasses their response disk-cache path (we never enable caching).
"""
from __future__ import annotations

import asyncio
import gzip
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from ..bench.adapter import Task
from ..bench.spreadsheetbench import SpreadsheetBenchAdapter
from ..budget import BudgetLedger
from ..graph.model import EvalRecord
from ..ids import rollout_id as make_rollout_id
from ..llm_bridge import LLMBridge
from .base import RolloutRequest

_T2S_BOOTSTRAPPED = False


def bootstrap_t2s(repo: Path) -> None:
    """Put the Trace2Skill repo on sys.path (their modules import from repo root)."""
    global _T2S_BOOTSTRAPPED
    if _T2S_BOOTSTRAPPED:
        return
    for p in (str(repo), str(repo / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    _T2S_BOOTSTRAPPED = True


def stage_skills_root(candidate_skill_dir: Path, dest_root: Path) -> Path:
    """Stage the candidate as <dest_root>/xlsx/ (the slot their agent injects)."""
    slot = dest_root / "xlsx"
    if slot.exists():
        shutil.rmtree(slot, ignore_errors=True)
    # dirs_exist_ok guards the residual race if two rollouts ever share a dir
    shutil.copytree(candidate_skill_dir, slot, dirs_exist_ok=True)
    if not (slot / "SKILL.md").exists():
        raise ValueError(f"candidate skill dir {candidate_skill_dir} has no SKILL.md")
    return dest_root


def rollout_seed(node_id: str, task_id: str, replicate: int) -> int:
    return abs(hash((node_id, task_id, replicate))) % (2**31)


class T2SLocalExecutor:
    def __init__(self, ledger: BudgetLedger, bridge: LLMBridge, *,
                 t2s_repo: Path, adapter: SpreadsheetBenchAdapter,
                 max_concurrent: int = 4, max_turns: int = 60,
                 temperature: float = 0.7, bash_timeout_s: int = 120,
                 rollout_timeout_s: int = 1800,
                 work_root: Path = Path("scratch/rollouts"),
                 keep_workdirs: bool = False,
                 task_note: str = ""):
        bootstrap_t2s(t2s_repo)
        self.ledger = ledger
        self.bridge = bridge
        self.t2s_repo = Path(t2s_repo)
        self.adapter = adapter
        self.max_turns = max_turns
        self.temperature = temperature
        self.bash_timeout_s = bash_timeout_s
        self.rollout_timeout_s = rollout_timeout_s
        self.work_root = Path(work_root)
        self.keep_workdirs = keep_workdirs
        # Harness-level text appended to every task prompt, identical for all
        # skills (including the empty direct skill); empty = stock prompt.
        self.task_note = task_note.strip()
        self._sem = asyncio.Semaphore(max_concurrent)
        self._instances: dict[str, object] = {}
        self._instances_lock = threading.Lock()

    # ----- their dataset objects -----

    def _instance_for(self, task: Task):
        with self._instances_lock:
            if not self._instances:
                from spreadsheet_agent.runner import SpreadsheetBenchRunner
                runner = SpreadsheetBenchRunner(agent=None, data_path=str(self.adapter.data_dir))
                for inst in runner.load_data():
                    self._instances[str(inst.id)] = inst
            inst = self._instances.get(task.task_id)
        if inst is None:
            raise KeyError(f"task {task.task_id} not in SpreadsheetBench dataset")
        return inst

    # ----- rollout -----

    async def run(self, req: RolloutRequest) -> EvalRecord:
        async with self._sem:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._run_sync, req),
                    timeout=self.rollout_timeout_s)
            except asyncio.TimeoutError:
                rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
                rec = EvalRecord(rollout_id=rid, node_id=req.node_id,
                                 task_id=req.task.task_id, replicate=req.replicate,
                                 passed=None, error="rollout_timeout",
                                 duration_s=float(self.rollout_timeout_s),
                                 split=req.split)
                self.ledger.record("rollout", f"{rid}-meta", 0.0, detail="timeout")
                return rec

    def _run_sync(self, req: RolloutRequest) -> EvalRecord:
        from spreadsheet_agent.agents.cli_skill_preloaded_agent import CLISkillPreloadedAgent
        from spreadsheet_agent.runner import SpreadsheetBenchRunner
        import spreadsheetbench_support

        rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate)
        rdir = self.work_root / rid
        for sub in ("skills", "outputs", "work", "logs"):
            (rdir / sub).mkdir(parents=True, exist_ok=True)
        stage_skills_root(req.skill_dir, rdir / "skills")

        seed = rollout_seed(req.node_id, req.task.task_id, req.replicate)
        client = self.bridge.trace2skill_client(kind="rollout_llm", seed=seed,
                                                temperature=self.temperature)
        t0 = time.monotonic()
        error: str | None = None
        passed: bool | None = None
        verifier_msg = ""
        try:
            agent_cls = CLISkillPreloadedAgent
            if self.task_note:
                note = self.task_note

                class NotedAgent(CLISkillPreloadedAgent):
                    def build_task_prompt(self, context) -> str:
                        working_dir = os.path.abspath(context.working_dir)
                        output_file = os.path.abspath(context.output_file)
                        return (super().build_task_prompt(context) + "\n\n"
                                + note.replace("{working_dir}", working_dir)
                                .replace("{output_path}", output_file)
                                .replace("{output_name}",
                                         os.path.basename(output_file)))

                agent_cls = NotedAgent
            agent = agent_cls(
                client=client, skills_dir=str(rdir / "skills"),
                max_turns=self.max_turns, temperature=self.temperature,
                verbose=False, timeout=self.bash_timeout_s,
                log_dir=str(rdir / "logs"), log_format="jsonl")
            runner = SpreadsheetBenchRunner(
                agent=agent, data_path=str(self.adapter.data_dir),
                output_dir=str(rdir / "outputs"), working_dir=str(rdir / "work"))
            instance = self._instance_for(req.task)
            runner.run_instance(instance)

            golden = self.adapter.golden_file(req.task)
            out_file = (rdir / "outputs" / req.task.meta["spreadsheet_path"]
                        / f"1_{req.task.task_id}_output.xlsx")
            ok, msg = spreadsheetbench_support.compare_workbooks(
                str(golden), str(out_file), req.task.meta["answer_position"])
            passed, verifier_msg = bool(ok), msg
        except Exception as e:  # noqa: BLE001 — any harness crash is an infra error
            error = f"{type(e).__name__}: {e}"
        duration = time.monotonic() - t0

        trace_path = self._persist_trace(rdir / "logs", req.traces_dir, rid)
        rec = EvalRecord(
            rollout_id=rid, node_id=req.node_id, task_id=req.task.task_id,
            replicate=req.replicate, passed=passed,
            verifier_output_tail=verifier_msg[-2000:],
            input_tokens=client.total_prompt_tokens,
            output_tokens=client.total_completion_tokens,
            duration_s=round(duration, 2), trace_path=trace_path,
            error=error[:2000] if error else None,
            split=req.split,
        )
        # LLM tokens were billed per call (kind=rollout_llm); this event counts the
        # rollout itself for the max_rollouts cap.
        self.ledger.record("rollout", f"{rid}-meta", 0.0,
                           detail=f"{req.node_id}/{req.task.task_id}/r{req.replicate}")
        if not self.keep_workdirs:
            shutil.rmtree(rdir, ignore_errors=True)
        return rec

    def _persist_trace(self, log_dir: Path, traces_dir: Path, rid: str) -> str | None:
        traces_dir.mkdir(parents=True, exist_ok=True)
        logs = sorted(log_dir.glob("*.jsonl")) + sorted(log_dir.glob("*.md"))
        if not logs:
            return None
        out = traces_dir / f"{rid}.jsonl.gz"
        with open(logs[0], "rb") as f_in, gzip.open(out, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        return str(out)
