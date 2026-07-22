"""Node / rollout identifiers and content hashing."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def content_hash_dir(path: Path) -> str:
    """Deterministic sha256 over a directory's file contents and relative paths."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def node_id(seq: int, content_hash: str) -> str:
    return f"n{seq:04d}-{content_hash[:6]}"


_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def slug(text: str, max_len: int = 40) -> str:
    return _SLUG_RE.sub("-", text).strip("-").lower()[:max_len]


def rollout_id(node: str, task_id: str, replicate: int, attempt: int = 0) -> str:
    """Deterministic per (node, task, replicate); attempt suffix distinguishes infra retries."""
    base = f"ro-{node}-{slug(task_id)}-r{replicate}"
    return base if attempt == 0 else f"{base}-a{attempt}"
