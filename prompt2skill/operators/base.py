"""Operator interface: consume parent node(s) + eval evidence, produce a child artifact."""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..graph.model import EvalRecord, EvalSummary, NodeMeta


@dataclass
class TraceDigest:
    task_id: str
    replicate: int
    passed: bool
    messages: list[dict]           # [{"role","content"}, ...] — t2s trajectory format
    verifier_message: str = ""


@dataclass
class NodeView:
    meta: NodeMeta
    skill_dir: Path
    summary: EvalSummary
    records: list[EvalRecord]
    traces_dir: Path

    def skill_md(self) -> str:
        return (self.skill_dir / "SKILL.md").read_text(encoding="utf-8")

    def load_trace(self, rec: EvalRecord) -> TraceDigest | None:
        if not rec.trace_path or not Path(rec.trace_path).exists():
            return None
        messages: list[dict] = []
        with gzip.open(rec.trace_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and "role" in obj and "content" in obj:
                    messages.append({"role": obj["role"], "content": obj["content"]})
        if not messages:
            return None
        return TraceDigest(task_id=rec.task_id, replicate=rec.replicate,
                           passed=bool(rec.passed), messages=messages,
                           verifier_message=rec.verifier_output_tail)

    def traces(self, *, failures_only: bool = False, limit: int | None = None) -> list[TraceDigest]:
        """Evidence traces for operators: train-split rollouts when available
        (SkillOpt-style data hygiene), falling back to val traces otherwise."""
        train_recs = [r for r in self.records
                      if getattr(r, "split", "val") == "train" and r.passed is not None]
        pool = train_recs or [r for r in self.records if r.passed is not None]
        out: list[TraceDigest] = []
        for rec in pool:
            if failures_only and rec.passed:
                continue
            d = self.load_trace(rec)
            if d is not None:
                out.append(d)
            if limit is not None and len(out) >= limit:
                break
        return out


@dataclass
class OperatorContext:
    parents: list[NodeView]
    staging_skill_dir: Path        # write the child artifact here
    bridge: "LLMBridge"            # noqa: F821 — avoid import cycle
    capability_description: str = ""
    params: dict = field(default_factory=dict)
    branch_records: list[EvalRecord] = field(default_factory=list)  # lineage-wide evidence


@dataclass
class ProposedChild:
    description: str
    op_inputs: dict = field(default_factory=dict)


class Operator(Protocol):
    name: str
    impl_version: str

    def propose(self, ctx: OperatorContext) -> ProposedChild: ...


SKILL_FRONTMATTER = """---
name: {name}
description: {description}
---
"""


def ensure_frontmatter(skill_md: str, name: str, description: str) -> str:
    """Their discover_skills silently drops skills without name: frontmatter."""
    if skill_md.lstrip().startswith("---"):
        return skill_md
    return SKILL_FRONTMATTER.format(name=name, description=description) + skill_md


def validate_artifact(skill_dir: Path, *, max_skill_lines: int = 500) -> None:
    md = skill_dir / "SKILL.md"
    if not md.exists():
        raise ValueError("artifact missing SKILL.md")
    text = md.read_text(encoding="utf-8")
    if not text.lstrip().startswith("---"):
        raise ValueError("SKILL.md missing YAML frontmatter")
    import re
    fm = re.match(r"^\s*---\s*\n(.*?)\n---", text, re.DOTALL)
    if not fm or not re.search(r"^name:\s*\S", fm.group(1), re.MULTILINE):
        raise ValueError("SKILL.md frontmatter missing name:")
    if len(text.splitlines()) > max_skill_lines:
        raise ValueError(f"SKILL.md exceeds {max_skill_lines} lines")
