"""Draft operator: capability description (+ a few task instructions) -> seed skill.

Ours by necessity: every branch needs a root, and Trace2Skill refines in place.
Never sees verifiers or golden files.
"""
from __future__ import annotations

from .base import OperatorContext, ProposedChild, ensure_frontmatter

SYSTEM = (
    "You write high-quality agent skills: a SKILL.md file that a command-line "
    "agent loads before solving tasks. A good skill captures reusable procedures, "
    "pitfalls, and tool recipes for the domain — not answers to specific tasks. "
    "Output ONLY the SKILL.md content, starting with YAML frontmatter containing "
    "name and description."
)

USER_TMPL = """Write a SKILL.md for the following capability.

{capability}

Example task instructions from this domain (write GENERAL procedures, do not answer these):
{examples}

Constraints: at most {max_lines} lines; concrete shell/python recipes preferred over prose;
include a short verification checklist the agent should run before declaring completion."""


class DraftOperator:
    name = "draft"
    impl_version = "draft-v1"

    def __init__(self, example_instructions: list[str] | None = None,
                 max_lines: int = 300):
        self.example_instructions = example_instructions or []
        self.max_lines = max_lines

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        examples = "\n---\n".join(self.example_instructions[:3]) or "(none provided)"
        text = ctx.bridge.chat_text(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": USER_TMPL.format(
                 capability=ctx.capability_description, examples=examples,
                 max_lines=self.max_lines)}],
            kind="operator_llm")
        text = _strip_fences(text)
        text = ensure_frontmatter(text, "xlsx", "Spreadsheet manipulation procedures")
        (ctx.staging_skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
        return ProposedChild(description="drafted seed skill from capability description")


class SeedImportOperator:
    """Warm-start root: import a human-written skill verbatim as the seed.

    Registered under the 'draft' operator name when seed_source=human, so every
    policy's root-creation step works unchanged. The artifact gets frontmatter
    (their initial.md has none) but the body is untouched.
    """
    name = "draft"

    def __init__(self, seed_path):
        from pathlib import Path
        self.seed_path = Path(seed_path)
        self.impl_version = f"human-seed:{self.seed_path.name}"

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        text = self.seed_path.read_text(encoding="utf-8")
        text = ensure_frontmatter(text, "xlsx", "Spreadsheet manipulation procedures")
        (ctx.staging_skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
        return ProposedChild(
            description=f"imported human seed skill ({self.seed_path.name})",
            op_inputs={"seed_path": str(self.seed_path)})


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.index("\n") if "\n" in t else 0
        t = t[first_nl + 1:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip() + "\n"
