"""Aggregate operator (ours): evidence-guided fusion of top-k nodes into a fresh root."""
from __future__ import annotations

from .base import OperatorContext, ProposedChild, ensure_frontmatter, validate_artifact
from .draft import _strip_fences

SYSTEM = (
    "You merge several versions of an agent skill into one stronger skill. "
    "Keep what demonstrably works, drop redundancy and contradictions. "
    "Output ONLY the merged SKILL.md, starting with YAML frontmatter."
)

USER_TMPL = """Merge these {k} skill versions into one. Per-task validation evidence shows
what each version is uniquely good at — preserve those strengths.

{sections}

Constraints: at most {max_lines} lines; keep the most concrete, verified recipes."""


def _profile(view) -> str:
    wins = sorted(t for t, (p, n) in view.summary.by_task.items() if n and p / n >= 0.5)
    return (f"pass rate {view.summary.mean:.2f} over {view.summary.n} rollouts; "
            f"strong on: {', '.join(wins[:12]) or 'nothing yet'}")


class AggregateOperator:
    name = "aggregate"
    impl_version = "aggregate-v1"

    def __init__(self, max_lines: int = 400):
        self.max_lines = max_lines

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        if len(ctx.parents) < 2:
            raise ValueError("aggregate needs >= 2 parents")
        sections = "\n\n".join(
            f"=== VERSION {i + 1} ({v.meta.node_id}) — {_profile(v)} ===\n{v.skill_md()}"
            for i, v in enumerate(ctx.parents))
        text = ctx.bridge.chat_text(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": USER_TMPL.format(
                 k=len(ctx.parents), sections=sections, max_lines=self.max_lines)}],
            kind="operator_llm")
        text = ensure_frontmatter(_strip_fences(text), "xlsx", "Merged spreadsheet skill")
        (ctx.staging_skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
        validate_artifact(ctx.staging_skill_dir)
        return ProposedChild(
            description=f"aggregated {len(ctx.parents)} branch bests",
            op_inputs={"parents": [v.meta.node_id for v in ctx.parents]})
