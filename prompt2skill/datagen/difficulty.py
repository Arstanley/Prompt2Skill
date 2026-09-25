"""Difficulty screening + frontier-quota selection for agent-built pools.

The self-evolution mechanism (user-approved, option 1): items are screened by
rolling a FIXED probe solver (the one-shot draft skill) over them; items the
probe always solves are dead weight for optimization (no flippable outcomes),
items it sometimes/always fails are the frontier where gradient lives. Aggregate
pass-rate feedback — not failure traces — drives regeneration, keeping the
target static (difficulty vs a fixed draft), unlike trace-conditioned
co-evolution. Precedents: SFL 2502.12272 (p(1-p) screening), AutoBencher
2407.08351 (aggregate-accuracy-driven regeneration), R-Zero 2508.05004
(~50% target); our refill-to-quota against a fixed reference is the new bit.
"""
from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

from ..ids import rollout_id as make_rollout_id
from ..rollout.base import RolloutRequest
from ..rollout.generic import TaskPkgAdapter, TaskPkgExecutor


def write_probe_draft(bridge, pkg_dir: Path, probe_dir: Path) -> Path:
    """One-shot draft skill from the package's spec + 3 example inputs.

    This is the FIXED reference solver for all screening in this pool build —
    written once from the first delivered batch, never updated.
    """
    from ..operators.base import OperatorContext
    from ..operators.draft import DraftOperator

    probe_dir = Path(probe_dir)
    if (probe_dir / "SKILL.md").exists():
        return probe_dir
    probe_dir.mkdir(parents=True, exist_ok=True)
    adapter = TaskPkgAdapter(pkg_dir)
    examples = [t.instructions[:1500] for t in adapter.discover()[:3]]
    op = DraftOperator(example_instructions=examples)
    op.propose(OperatorContext(
        parents=[], staging_skill_dir=probe_dir, bridge=bridge,
        capability_description=adapter.capability_description()))
    return probe_dir


def screen_difficulty(bridge, ledger, pkg_dir: Path, probe_skill_dir: Path, *,
                      reps: int = 2, concurrency: int = 12) -> dict[str, int]:
    """Roll the probe over each not-yet-screened item; return {id: passes}.

    Incremental: results persist in <pkg_dir>/difficulty.json and items already
    screened are skipped, so refill rounds only pay for their new items.
    """
    pkg_dir = Path(pkg_dir)
    diff_p = pkg_dir / "difficulty.json"
    scores: dict[str, int] = (json.loads(diff_p.read_text(encoding="utf-8"))
                              if diff_p.exists() else {})
    adapter = TaskPkgAdapter(pkg_dir)
    todo = [t for t in adapter.discover() if t.task_id not in scores]
    if not todo:
        return scores
    ex = TaskPkgExecutor(ledger, bridge, package=adapter.pkg,
                         max_concurrent=concurrency)

    async def go():
        reqs = [RolloutRequest(
            rollout_id=make_rollout_id("probe", t.task_id, rep),
            node_id="probe", skill_dir=Path(probe_skill_dir), task=t,
            replicate=rep, traces_dir=pkg_dir / "probe_traces", split="train")
            for t in todo for rep in range(reps)]
        return await asyncio.gather(*(ex.run(r) for r in reqs))

    recs = asyncio.run(go())
    counts: dict[str, int] = {t.task_id: 0 for t in todo}
    for r in recs:
        if r.passed:
            counts[r.task_id] += 1
    scores.update(counts)
    diff_p.write_text(json.dumps(scores, indent=0, sort_keys=True),
                      encoding="utf-8")
    return scores


def frontier_ids(scores: dict[str, int], reps: int = 2) -> list[str]:
    """Items the probe failed at least once — where optimization signal lives."""
    return [i for i, p in scores.items() if p < reps]


def stratified_select(scores: dict[str, int], *, reps: int = 2,
                      target: int = 120, easy_frac: float = 0.3,
                      seed: int = 0) -> list[str]:
    """Frontier first, plus a capped stratum of always-pass canaries."""
    rng = random.Random(seed)
    front = frontier_ids(scores, reps)
    easy = [i for i in scores if i not in set(front)]
    rng.shuffle(front)
    rng.shuffle(easy)
    n_easy_cap = int(target * easy_frac)
    n_front = min(len(front), target - min(len(easy), n_easy_cap))
    n_easy = min(len(easy), target - n_front)  # backfill if frontier is short
    return sorted(front[:n_front] + easy[:n_easy])


def difficulty_feedback(pkg_dir: Path, scores: dict[str, int], *,
                        reps: int = 2, k_examples: int = 3) -> str:
    """Aggregate feedback text for the next generation session."""
    pkg = TaskPkgAdapter(pkg_dir).pkg
    front = frontier_ids(scores, reps)
    n = len(scores)
    solved = [i for i in scores if i not in set(front)]
    if not n:
        return ""
    ex = "\n".join(f"  - {str(pkg.items[i]['input'])[:220]}..."
                   for i in solved[:k_examples] if i in pkg.items)
    return (f"\nDIFFICULTY FEEDBACK from screening: the reference solver already "
            f"solves {len(solved)}/{n} delivered items every time — those are "
            f"useless for optimization. Examples of TOO-EASY items:\n{ex}\n"
            "Make new items HARDER for a model that holds the snippets: larger "
            "paraphrase distance between clue and source text (no shared "
            "distinctive words), answer buried mid-snippet among several "
            "same-type entities, distractor snippets on closely related topics "
            "containing plausible wrong answers of the same type, clues that "
            "require combining two facts within one snippet. Do NOT make items "
            "unverifiable or ambiguous — the answer must still be exactly one "
            "clear span in one snippet.\n")
