"""Immutable external initialization for a fresh closed-loop workspace."""
from __future__ import annotations

from pathlib import Path

from prompt2skill.baselines.domain_skills import bind_config, digest, skill_body


def initialize_external_seed(state: dict, workdir: Path, source: Path | None) -> bool:
    """Apply once, retain the seed as a finalist, and preserve learned resumes.

    Returns whether a fresh initialization was applied. A resumed run requires
    the same source bytes. Never splice a new seed into an already trained run.
    Task specifications, data banks, and optimizer settings are not rewritten.
    """
    prior = state.get("external_seed")
    if source is None:
        if prior is not None:
            raise ValueError("This workspace requires its original --seed-skill when resuming")
        return False
    source = source / "SKILL.md" if source.is_dir() else source
    raw = source.read_bytes()
    body = skill_body(raw.decode("utf-8"))
    if not body.strip():
        raise ValueError("External seed has an empty instruction body")
    metadata = {"source": str(source.resolve()), "sha256": digest(raw),
                "body_sha256": digest(body.encode())}
    if prior is not None:
        if prior != metadata or state.get("initial_skill") != body:
            raise ValueError("External seed changed; use a new workspace")
        # The current skill may already contain accepted improvements.
        return False
    if state.get("round", 0) or any(state.get(k) for k in ("train", "frozen_val", "accepted", "history")):
        raise ValueError("--seed-skill can initialize only a fresh optimization workspace")
    target = workdir / "initial_seed"
    bind_config(target / "provenance.json", metadata)
    snapshot = target / "SKILL.md"
    if snapshot.exists() and snapshot.read_bytes() != raw:
        raise ValueError("Archived initial seed changed")
    snapshot.write_bytes(raw)
    state.update(skill=body, initial_skill=body, external_seed=metadata)
    return True


def initial_skill(state: dict, default: str) -> str:
    return state.get("initial_skill", default)
