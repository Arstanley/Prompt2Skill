"""SkillsBench adapter: BenchFlow task.md packages under tasks/<task-id>/."""
from __future__ import annotations

from pathlib import Path

import yaml

from .adapter import Task


def parse_task_md(path: Path) -> tuple[dict, str]:
    """Split a task.md into (frontmatter dict, prompt body)."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing YAML frontmatter")
    _, fm, body = text.split("---", 2)
    return yaml.safe_load(fm) or {}, body.strip()


class SkillsBenchAdapter:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.tasks_dir = self.root / "tasks"
        if not self.tasks_dir.is_dir():
            raise FileNotFoundError(f"no tasks/ under {self.root}")

    def discover(self, domains: list[str] | None = None) -> list[Task]:
        out: list[Task] = []
        for d in sorted(self.tasks_dir.iterdir()):
            md = d / "task.md"
            if not md.exists():
                continue
            fm, body = parse_task_md(md)
            meta = fm.get("metadata", {})
            domain = meta.get("category", "unknown")
            if domains and domain not in domains:
                continue
            out.append(Task(
                task_id=d.name, domain=domain, task_dir=d.resolve(),
                instructions=body, difficulty=meta.get("difficulty", ""),
                meta={
                    "subcategory": meta.get("subcategory", ""),
                    "tags": meta.get("tags", []),
                    "required_skills": meta.get("required_skills", []),
                    "agent_timeout_sec": (fm.get("agent") or {}).get("timeout_sec", 900),
                    "verifier_timeout_sec": (fm.get("verifier") or {}).get("timeout_sec", 900),
                },
            ))
        return out

    def domains(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.discover():
            counts[t.domain] = counts.get(t.domain, 0) + 1
        return counts

    def capability_description(self, domain: str) -> str:
        """Domain summary for the draft operator: category plus task-level signals.

        Built only from task instructions metadata (subcategories/tags), never
        from verifiers or oracle solutions.
        """
        tasks = self.discover([domain])
        subs = sorted({t.meta["subcategory"] for t in tasks if t.meta["subcategory"]})
        tags = sorted({tag for t in tasks for tag in t.meta["tags"]})
        return (
            f"Domain: {domain}. The agent must reliably complete {len(tasks)} kinds of "
            f"professional tasks covering: {', '.join(subs) or domain}. "
            f"Recurring themes and tools: {', '.join(tags[:25])}."
        )
