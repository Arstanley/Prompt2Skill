"""Trace2Skill operator: their real ParallelSkillEvolver as a consolidation macro-step.

Their pipeline consumes analyzed *lesson records*, not raw traces, and their
error analyst is SpreadsheetBench-eval-coupled — so the trace->lesson step is a
single billed LLM call per trace here (modeled on their success-analyst pattern),
then the real evolver refines a COPY of the parent skill dir in place.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .base import OperatorContext, ProposedChild, TraceDigest, validate_artifact

ANALYST_SYSTEM = (
    "You analyze one agent execution trajectory and extract transferable lessons "
    "for improving a reusable skill document. Return STRICT JSON only."
)

ANALYST_TMPL = """The agent below {outcome} the task.

Task: {task_id}
Verifier said: {verifier}

Trajectory (truncated):
{trajectory}

Current skill (excerpt):
{skill_excerpt}

Extract 1-3 lessons as JSON:
{{"items": [{{"type": "{item_type}", "title": "...", "description": "one-line", "content": "the transferable lesson, concrete and actionable", "relation_to_skill": "what the skill should add/change"}}]}}"""


def _render_trajectory(t: TraceDigest, max_chars: int = 6000) -> str:
    parts = []
    for m in t.messages:
        if m["role"] == "system":
            continue
        parts.append(f"[{m['role']}] {m['content']}")
    text = "\n".join(parts)
    if len(text) > max_chars:
        half = max_chars // 2
        text = text[:half] + "\n...[truncated]...\n" + text[-half:]
    return text


class Trace2SkillOperator:
    name = "trace2skill"
    impl_version = "trace2skill@3d0b52a"

    def __init__(self, max_traces: int = 16, max_workers: int = 4,
                 merge_batch_size: int = 5, include_successes: bool = True):
        self.max_traces = max_traces
        self.max_workers = max_workers
        self.merge_batch_size = merge_batch_size
        self.include_successes = include_successes

    def analyze(self, ctx: OperatorContext, traces: list[TraceDigest],
                skill_excerpt: str) -> list[dict]:
        records = []
        for t in traces:
            item_type = "success_memory" if t.passed else "failure_cause"
            prompt = ANALYST_TMPL.format(
                outcome="SOLVED" if t.passed else "FAILED",
                task_id=t.task_id, verifier=t.verifier_message or "(none)",
                trajectory=_render_trajectory(t),
                skill_excerpt=skill_excerpt[:2000], item_type=item_type)
            text = ctx.bridge.chat_text(
                [{"role": "system", "content": ANALYST_SYSTEM},
                 {"role": "user", "content": prompt}],
                kind="analyst_llm", temperature=0.3)
            items = _parse_items(text)
            if items:
                records.append({"instance_id": f"{t.task_id}-r{t.replicate}",
                                "items": items})
        return records

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        parent = ctx.parents[0]
        traces = parent.traces(failures_only=not self.include_successes,
                               limit=self.max_traces)
        if not traces:
            raise ValueError("trace2skill operator needs traces")

        records = self.analyze(ctx, traces, parent.skill_md())
        if not records:
            raise ValueError("lesson analyst extracted no records")

        from skill_evolver.parallel_success_evolving_agent import CombinedParallelSkillEvolver

        # their max_skill_lines is prompt-level guidance only (a status line the
        # LLM sees), so an oversized rewrite is possible; retry once before
        # failing the step. Evolver mutates skill_dir in place -> staging copy.
        result = None
        for attempt in range(2):
            if ctx.staging_skill_dir.exists():
                shutil.rmtree(ctx.staging_skill_dir)
            shutil.copytree(parent.skill_dir, ctx.staging_skill_dir)
            evolver = CombinedParallelSkillEvolver(
                client=ctx.bridge.trace2skill_client(kind="operator_llm"),
                skill_dir=str(ctx.staging_skill_dir),
                merge_batch_size=self.merge_batch_size,
                max_workers=self.max_workers,
                verbose=False,
                max_skill_lines=450,
            )
            result = evolver.run(records, input_mode="records")
            try:
                validate_artifact(ctx.staging_skill_dir)
                break
            except ValueError:
                if attempt == 1:
                    raise
        return ProposedChild(
            description=f"trace2skill consolidation over {len(records)} lesson records",
            op_inputs={"n_records": len(records),
                       "n_llm_calls": result.get("total_llm_calls"),
                       "changelog": str(result.get("changelog", ""))[:2000]})


def _parse_items(text: str) -> list[dict]:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            return []
        try:
            obj = json.loads(t[start:end + 1])
        except json.JSONDecodeError:
            return []
    items = obj.get("items", []) if isinstance(obj, dict) else []
    ok_types = {"failure_cause", "failure_memory", "success_memory"}
    return [i for i in items
            if isinstance(i, dict) and i.get("type") in ok_types
            and i.get("title") and i.get("content")][:3]
