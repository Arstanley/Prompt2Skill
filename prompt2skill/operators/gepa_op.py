"""GEPA operator: their real StatelessReflectionLM reflective mutation as one step."""
from __future__ import annotations

import shutil
from pathlib import Path

from .base import (NodeView, OperatorContext, ProposedChild, TraceDigest,
                   ensure_frontmatter, validate_artifact)


import re

_FM_RE = re.compile(r"^\s*(---\s*\n.*?\n---\s*\n)", re.DOTALL)


def _split_frontmatter(skill_md: str) -> tuple[str, str]:
    m = _FM_RE.match(skill_md)
    return (m.group(1), skill_md[m.end():]) if m else ("", skill_md)


def _candidate_from_node(view: NodeView, components: str) -> tuple[dict[str, str], str]:
    """GEPA optimizes the SKILL.md body; frontmatter is reattached verbatim."""
    fm, body = _split_frontmatter(view.skill_md())
    cand = {"SKILL.md": body}
    if components == "all":
        for p in sorted(view.skill_dir.rglob("*.md")):
            rel = str(p.relative_to(view.skill_dir))
            if rel != "SKILL.md":
                cand[rel] = p.read_text(encoding="utf-8")
    return cand, fm


def _feedback_records(traces: list[TraceDigest]) -> list[dict]:
    out = []
    for t in traces:
        transcript = "\n".join(
            f"[{m['role']}] {m['content'][:1500]}" for m in t.messages
            if m["role"] != "system")[:8000]
        out.append({
            "Inputs": f"task {t.task_id}",
            "Generated Outputs": transcript,
            "Feedback": ("PASSED." if t.passed else
                         f"FAILED. Verifier: {t.verifier_message or 'wrong output'}"),
        })
    return out


class GepaOperator:
    name = "gepa"

    def __init__(self, components: str = "skill_md", max_traces: int = 10):
        self.components = components       # "skill_md" | "all"
        self.max_traces = max_traces
        import importlib.metadata
        self.impl_version = f"gepa=={importlib.metadata.version('gepa')}"

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        from gepa.proposer.reflective_mutation.reflection_lm import StatelessReflectionLM

        parent = ctx.parents[0]
        traces = parent.traces(limit=self.max_traces)
        if not traces:
            raise ValueError("gepa operator needs traces")

        candidate, frontmatter = _candidate_from_node(parent, self.components)
        to_update = list(candidate) if self.components == "all" else ["SKILL.md"]
        reflective = {c: _feedback_records(traces) for c in to_update}

        reflector = StatelessReflectionLM(ctx.bridge.gepa_lm())
        proposal, _ = reflector.reflect(candidate, reflective, to_update)
        new_texts = proposal.new_texts
        if not new_texts or all(new_texts.get(c, candidate[c]) == candidate[c]
                                for c in to_update):
            raise ValueError("gepa reflection produced no change")

        shutil.copytree(parent.skill_dir, ctx.staging_skill_dir, dirs_exist_ok=True)
        for comp, text in new_texts.items():
            if comp == "SKILL.md":
                _, body = _split_frontmatter(text)  # in case the LM invented one
                text = (frontmatter + body) if frontmatter else ensure_frontmatter(
                    body, "xlsx", "Spreadsheet manipulation procedures")
            dest = ctx.staging_skill_dir / comp
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        validate_artifact(ctx.staging_skill_dir)
        return ProposedChild(
            description=f"gepa reflective mutation of {sorted(new_texts)}",
            op_inputs={"n_traces": len(traces), "components": sorted(new_texts)})
