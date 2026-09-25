"""Atomic artifact writes and immutable skill provenance."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def bind_config(path: Path, value: dict) -> None:
    """Never resume records under a different skill, author, model, or harness."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Configuration changed for {path}; use a new run directory")
    else:
        write_json(path, value)


def skill_body(text: str) -> str:
    """Remove only entrypoint metadata, preserving the instruction body verbatim."""
    lines = text.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                return "".join(lines[i + 1:])
        raise ValueError("Unclosed skill frontmatter")
    return text
