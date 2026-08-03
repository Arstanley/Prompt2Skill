"""Parse markdown-defined agents and skills (frontmatter + body)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parent


@dataclass
class AgentDef:
    name: str
    description: str
    tools: list[str]
    max_steps: int
    imports: list[str] = field(default_factory=list)
    body: str = ""


def _split_frontmatter(text: str) -> tuple[dict, str]:
    import yaml
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    return (yaml.safe_load(parts[1]) or {}), parts[2].strip()


def load_agent(name_or_path: str | Path) -> AgentDef:
    p = Path(name_or_path)
    if not p.suffix:
        p = HARNESS_DIR / "agents" / f"{p.name}.md"
    fm, body = _split_frontmatter(p.read_text(encoding="utf-8"))
    return AgentDef(
        name=str(fm.get("name", p.stem)),
        description=str(fm.get("description", "")),
        tools=list(fm.get("tools", [])),
        max_steps=int(fm.get("max_steps", 25)),
        imports=list(fm.get("imports", [])),
        body=body,
    )


def load_skill_doc(name: str) -> str:
    p = HARNESS_DIR / "skills" / name / "SKILL.md"
    if not p.exists():
        avail = sorted(d.name for d in (HARNESS_DIR / "skills").iterdir()
                       if (d / "SKILL.md").exists())
        return f"error: no skill named {name!r}. Available: {', '.join(avail)}"
    return p.read_text(encoding="utf-8")


def list_skills() -> list[str]:
    d = HARNESS_DIR / "skills"
    return sorted(x.name for x in d.iterdir() if (x / "SKILL.md").exists())
