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

    # P3 (X-GEPA): localized edits — same placeholders as their default template
    LOCALIZED_TEMPLATE = (
        "I provided an assistant with the instruction document below to guide it "
        "on tasks:\n```\n<curr_param>\n```\n\nHere are examples of how it "
        "performed, with feedback, plus lessons learned from other candidate "
        "documents in this optimization run:\n<side_info>\n\nWrite an improved "
        "version of the document. IMPORTANT: the document is long and most of it "
        "already works — identify the SECTION(S) responsible for the observed "
        "failures and modify ONLY those; reproduce every other section verbatim. "
        "Do not shorten, summarize, or drop sections that are unrelated to the "
        "failures. Provide the complete new document within ``` blocks."
    )

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        from gepa.proposer.reflective_mutation.reflection_lm import StatelessReflectionLM

        parent = ctx.parents[0]
        traces = parent.traces(limit=self.max_traces)
        if not traces:
            raise ValueError("gepa operator needs traces")

        candidate, frontmatter = _candidate_from_node(parent, self.components)
        to_update = list(candidate) if self.components == "all" else ["SKILL.md"]
        # vary evidence across retry attempts: identical prompts get cache-served
        # identical (possibly no-change) reflections -- a deterministic dead loop
        import random as _rnd
        rng = _rnd.Random(ctx.params.get("step", 0))
        traces = list(traces)
        rng.shuffle(traces)
        reflective = {c: _feedback_records(traces) for c in to_update}
        # P1 (X-GEPA): cross-branch lessons + lineage context ride in as extra
        # reflective records — their StatelessReflectionLM takes arbitrary dicts
        extra = list(ctx.params.get("extra_reflective_records", []))
        if extra:
            for c in to_update:
                reflective[c] = list(reflective[c]) + extra

        # localized edits presume a long document; on a near-empty seed the
        # "reproduce other sections verbatim" instruction collapses to no-op
        doc_lines = len(candidate.get("SKILL.md", "").splitlines())
        template = (self.LOCALIZED_TEMPLATE
                    if ctx.params.get("localized_edits") and doc_lines >= 15
                    else None)
        reflector = StatelessReflectionLM(ctx.bridge.gepa_lm(),
                                          reflection_prompt_template=template)
        proposal, _ = reflector.reflect(candidate, reflective, to_update)
        new_texts = proposal.new_texts
        if not new_texts or all(new_texts.get(c, candidate[c]) == candidate[c]
                                for c in to_update):
            raise ValueError("gepa reflection produced no change")
        # P3 structural guard: a full-rewrite that nukes unrelated sections
        # (observed: 289 -> 63 lines) is a rejected step, not a candidate
        if ctx.params.get("localized_edits"):
            old_n = len(candidate["SKILL.md"].splitlines()) or 1
            new_n = len(_split_frontmatter(new_texts.get("SKILL.md", ""))[1].splitlines())
            if new_n < 0.6 * old_n:
                raise ValueError(
                    f"rewrite collapsed document ({old_n} -> {new_n} lines)")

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
