"""Rollout executor wrapping the BenchFlow `bench` CLI (SkillsBench's harness).

One rollout = `bench eval run --tasks-dir <task> --agent <agent> --skill-mode
with-skill --skills-dir <candidate> --jobs-dir <fresh dir>` -> harvest the trial's
result.json (reward, cost, tokens) and trajectory JSONL.

Skill injection via --skills-dir is a first-class BenchFlow flag; always passed
explicitly (the default would silently fall back to the task's own shipped skills).
"""
from __future__ import annotations

import asyncio
import gzip
import json
import shutil
import time
from pathlib import Path

from ..bench.adapter import Task
from ..budget import BudgetLedger
from ..graph.model import EvalRecord
from ..ids import rollout_id as make_rollout_id
from .base import RolloutRequest

INFRA_ERROR_MARKERS = (
    "RateLimitError", "AgentTimeoutError", "VerifierTimeoutError",
    "docker", "connection", "Sandbox", "build",
)


def build_command(bench_bin: str, task_dir: Path, agent: str, model: str,
                  sandbox: str, jobs_dir: Path, skill_dir: Path | None) -> list[str]:
    cmd = [bench_bin, "eval", "run",
           "--tasks-dir", str(task_dir),
           "--agent", agent,
           "--model", model,
           "--sandbox", sandbox,
           "--jobs-dir", str(jobs_dir)]
    if skill_dir is not None:
        cmd += ["--skill-mode", "with-skill", "--skills-dir", str(skill_dir)]
    else:
        cmd += ["--skill-mode", "no-skill"]
    return cmd


def find_result_json(jobs_dir: Path) -> Path | None:
    hits = sorted(jobs_dir.rglob("result.json"), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def harvest_trial(jobs_dir: Path) -> dict:
    """Extract {reward, cost_usd, tokens, error, trial_dir} from a bench jobs dir."""
    rp = find_result_json(jobs_dir)
    if rp is None:
        return {"reward": None, "error": "no result.json", "trial_dir": None}
    result = json.loads(rp.read_text(encoding="utf-8"))
    rewards = result.get("rewards") or {}
    mi = result.get("model_info") or {}
    return {
        "reward": rewards.get("reward"),
        "cost_usd": float(mi.get("cost_usd") or 0.0),
        "input_tokens": int(mi.get("n_input_tokens") or 0),
        "output_tokens": int(mi.get("n_output_tokens") or 0),
        "cache_read_tokens": int(mi.get("n_cache_tokens") or 0),
        "error": result.get("error") or result.get("verifier_error"),
        "trial_dir": rp.parent,
    }


def persist_traces(trial_dir: Path, traces_dir: Path, rollout_id: str) -> str | None:
    """Gzip the trial's trajectory JSONL (plus verifier stdout) into the node's traces dir."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    candidates = [p for p in trial_dir.rglob("*.jsonl")
                  if "trajectory" in p.name.lower() or "acp" in p.name.lower()]
    if not candidates:  # fall back to any jsonl that isn't ours
        candidates = list(trial_dir.rglob("*.jsonl"))
    out_path = traces_dir / f"{rollout_id}.jsonl.gz"
    if not candidates:
        return None
    src = max(candidates, key=lambda p: p.stat().st_size)
    with open(src, "rb") as f_in, gzip.open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    for extra in ("test-stdout.txt", "output.txt"):
        hits = list(trial_dir.rglob(extra))
        if hits:
            shutil.copyfile(hits[0], traces_dir / f"{rollout_id}.verifier.txt")
            break
    return str(out_path)


def verifier_tail(trial_dir: Path | None, n_chars: int = 2000) -> str:
    if trial_dir is None:
        return ""
    for name in ("test-stdout.txt", "output.txt"):
        hits = list(trial_dir.rglob(name))
        if hits:
            return hits[0].read_text(encoding="utf-8", errors="replace")[-n_chars:]
    return ""


class BenchflowExecutor:
    def __init__(self, ledger: BudgetLedger, *, bench_bin: str = "bench",
                 agent: str = "claude-code", model: str = "claude-sonnet-4-5",
                 sandbox: str = "docker", max_concurrent: int = 4,
                 timeout_s: int = 1800, max_retries: int = 2,
                 work_root: Path = Path("scratch/rollouts"),
                 keep_trial_dirs: bool = False):
        self.ledger = ledger
        self.bench_bin = bench_bin
        self.agent = agent
        self.model = model
        self.sandbox = sandbox
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.work_root = Path(work_root)
        self.keep_trial_dirs = keep_trial_dirs
        self._sem = asyncio.Semaphore(max_concurrent)

    async def run(self, req: RolloutRequest) -> EvalRecord:
        rec: EvalRecord | None = None
        for attempt in range(self.max_retries + 1):
            rec = await self._run_once(req, attempt)
            if rec.passed is not None:
                return rec
            if rec.error and not any(m.lower() in rec.error.lower()
                                     for m in INFRA_ERROR_MARKERS):
                return rec  # non-infra error: don't burn retries
        return rec

    async def _run_once(self, req: RolloutRequest, attempt: int) -> EvalRecord:
        rid = make_rollout_id(req.node_id, req.task.task_id, req.replicate, attempt)
        jobs_dir = self.work_root / rid
        jobs_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_command(self.bench_bin, req.task.task_dir, self.agent, self.model,
                            self.sandbox, jobs_dir, req.skill_dir)
        t0 = time.monotonic()
        error: str | None = None
        async with self._sem:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT)
                try:
                    out, _ = await asyncio.wait_for(proc.communicate(), self.timeout_s)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    error = "timeout"
                    out = b""
            except FileNotFoundError:
                raise RuntimeError(f"bench CLI not found at {self.bench_bin!r}")
        duration = time.monotonic() - t0

        trial = harvest_trial(jobs_dir)
        if error is None and trial["reward"] is None:
            tail = out.decode(errors="replace")[-500:] if out else ""
            error = trial.get("error") or f"no reward; bench output tail: {tail}"
        elif error is None:
            error = trial.get("error")

        passed = None if trial["reward"] is None else bool(float(trial["reward"]) >= 1.0)
        trace_path = None
        if trial["trial_dir"] is not None:
            trace_path = persist_traces(trial["trial_dir"], req.traces_dir, rid)

        rec = EvalRecord(
            rollout_id=rid, node_id=req.node_id, task_id=req.task.task_id,
            replicate=req.replicate, passed=passed,
            verifier_exit=None,
            verifier_output_tail=verifier_tail(trial.get("trial_dir")),
            cost_usd=trial.get("cost_usd", 0.0),
            input_tokens=trial.get("input_tokens", 0),
            output_tokens=trial.get("output_tokens", 0),
            cache_read_tokens=trial.get("cache_read_tokens", 0),
            duration_s=round(duration, 2),
            trace_path=trace_path,
            error=(str(error)[:2000] if error else None) if passed is None else None,
        )
        self.ledger.record("rollout", rid, rec.cost_usd,
                           input_tokens=rec.input_tokens, output_tokens=rec.output_tokens,
                           cache_read_tokens=rec.cache_read_tokens,
                           detail=f"{req.node_id}/{req.task.task_id}/r{req.replicate}")
        if not self.keep_trial_dirs:
            shutil.rmtree(jobs_dir, ignore_errors=True)
        return rec


class OracleExecutor(BenchflowExecutor):
    """Runs the task's oracle solution (no LLM, no API key) — task-validity gate."""

    def __init__(self, ledger: BudgetLedger, **kw):
        kw.setdefault("agent", "oracle")
        super().__init__(ledger, **kw)

    async def run_task(self, task: Task, scratch: Path) -> EvalRecord:
        req = RolloutRequest(
            rollout_id=f"oracle-{task.task_id}", node_id="oracle",
            skill_dir=None,  # type: ignore[arg-type]
            task=task, replicate=0, traces_dir=scratch / "traces")
        return await self._run_once(req, 0)
