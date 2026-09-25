"""SkillOpt operator: their real reflect -> merge -> clip -> apply pipeline as one step.

Wraps the four module-level stage functions of skillopt (pip 0.2.0), exactly as
their ReflACTTrainer composes them, with loop-context kwargs left at defaults.
Only SKILL.md is edited (their optimizer works on a single markdown string);
references/ and scripts/ pass through untouched.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import skillopt  # noqa: F401 — pinned dependency

from .base import NodeView, OperatorContext, ProposedChild, TraceDigest, validate_artifact


def ensure_prompts_installed() -> None:
    """The skillopt 0.2.0 wheel omits its prompt .md files; install our vendored
    copies (from the same-version GitHub tree, MIT) into the package dir."""
    import skillopt.prompts as sp
    pkg_dir = Path(sp.__file__).parent
    vendored = Path(__file__).resolve().parents[1] / "resources" / "skillopt" / "prompts"
    if not (pkg_dir / "analyst_error.md").exists() and vendored.is_dir():
        for f in vendored.glob("*.md"):
            shutil.copyfile(f, pkg_dir / f.name)


def _truncate_messages(msgs: list[dict], *, per_msg: int = 2400,
                       total: int = 12000) -> list[dict]:
    """Fit a trajectory into skillopt's context budget (they hardcode 16384
    completion tokens against our 32k window). Keep head+tail of long messages,
    and prefer the task statement plus the trajectory's end when over budget."""
    out = []
    for m in msgs:
        c = m["content"]
        if len(c) > per_msg:
            c = c[:per_msg // 2] + "\n...[truncated]...\n" + c[-per_msg // 2:]
        out.append({"role": m["role"], "content": c})
    size = sum(len(m["content"]) for m in out)
    while size > total and len(out) > 3:
        dropped = out.pop(1)  # keep msg 0 (task) and the tail of the trajectory
        size -= len(dropped["content"])
    return out


def _materialize_for_reflect(traces: list[TraceDigest], prediction_dir: Path) -> list[dict]:
    """Write traces in skillopt's on-disk layout and build RolloutResult dicts.

    Their reflect stage reads prediction_dir/<id>/conversation.json; the
    {"role","content"} message lists from the t2s trajectory pass through as-is
    (fmt_trajectory accepts that shape).
    """
    results = []
    for i, t in enumerate(traces):
        rid = f"{t.task_id}-r{t.replicate}-{i}"
        d = prediction_dir / rid
        d.mkdir(parents=True, exist_ok=True)
        # skill text already goes to the reflect prompt as skill_content; the
        # system message would duplicate it inside every trajectory
        msgs = _truncate_messages([m for m in t.messages if m["role"] != "system"])
        (d / "conversation.json").write_text(
            json.dumps(msgs, ensure_ascii=False), encoding="utf-8")
        results.append({
            "id": rid,
            "hard": 1.0 if t.passed else 0.0,
            "soft": 1.0 if t.passed else 0.0,
            "fail_reason": t.verifier_message if not t.passed else "",
        })
    return results


class SkillOptOperator:
    name = "skillopt"

    def __init__(self, max_edits: int = 4, minibatch_size: int = 3,
                 max_traces: int = 12, workers: int = 4):
        self.max_edits = max_edits          # their textual learning rate
        self.minibatch_size = minibatch_size
        self.max_traces = max_traces
        self.workers = workers
        import importlib.metadata
        self.impl_version = f"skillopt=={importlib.metadata.version('skillopt')}"

    def propose(self, ctx: OperatorContext) -> ProposedChild:
        from skillopt.gradient.reflect import run_minibatch_reflect
        from skillopt.gradient.aggregate import merge_patches
        from skillopt.optimizer.clip import rank_and_select
        from skillopt.optimizer.skill import apply_patch
        from skillopt.model.azure_openai import tracker

        parent: NodeView = ctx.parents[0]
        ensure_prompts_installed()
        ctx.bridge.configure_skillopt_env()
        skill = parent.skill_md()

        traces = parent.traces(limit=self.max_traces)
        if not traces:
            raise ValueError("skillopt operator needs at least one trace with evidence")

        before = tracker.summary().get("_total", {})
        with tempfile.TemporaryDirectory(prefix="skillopt-op-") as tmp:
            pred_dir = Path(tmp) / "pred"
            patches_dir = Path(tmp) / "patches"
            patches_dir.mkdir(parents=True)
            results = _materialize_for_reflect(traces, pred_dir)

            # Their analysts silently None out on JSON-parse flakes, and in
            # patch mode LLM-proposed anchors can miss the skill text verbatim
            # so apply skips every edit (a rejected step in their trainer's
            # terms). Try their default patch mode, then fall back to their
            # documented anchor-free mode (rewrite_from_suggestions).
            new_skill, ranked, report, used_mode = skill, None, None, None
            last_reason = "no attempts"
            for mode, attempt in (("patch", 0), ("patch", 1),
                                  ("rewrite_from_suggestions", 0),
                                  ("rewrite_from_suggestions", 1)):
                raw = run_minibatch_reflect(
                    results, skill, str(pred_dir), str(patches_dir),
                    self.workers, False, minibatch_size=self.minibatch_size,
                    edit_budget=self.max_edits, random_seed=attempt or None,
                    update_mode=mode)
                raw = [p for p in raw if p]
                fail = [p for p in raw if p.get("source_type") == "failure"]
                succ = [p for p in raw if p.get("source_type") == "success"]
                for f in patches_dir.glob("minibatch_*.json"):
                    f.unlink()  # their resume cache would replay this attempt
                if not fail and not succ:
                    last_reason = f"{mode}: reflect produced no patches"
                    continue
                merged = merge_patches(skill, fail, succ, workers=self.workers,
                                       verbose=False, update_mode=mode)
                ranked = rank_and_select(skill, merged, self.max_edits,
                                         update_mode=mode)
                # merge/clip LLMs sometimes empty the payload even when the
                # analysts produced items; fall back down the ladder before
                # burning an attempt (raw = unmerged analyst output)
                from skillopt.optimizer.update_modes import (get_payload_items,
                                                             set_payload_items)
                if not get_payload_items(ranked, mode):
                    fallback = get_payload_items(merged, mode)
                    if not fallback:
                        fallback = [item for p in (fail + succ)
                                    for item in get_payload_items(p.get("patch") or {}, mode)]
                    if fallback:
                        ranked = set_payload_items(dict(ranked or {}),
                                                   fallback[:2 * self.max_edits], mode)
                    else:
                        last_reason = f"{mode}: pipeline produced empty payload"
                        continue
                if mode == "patch":
                    try:
                        from skillopt.optimizer.skill import apply_patch_with_report
                        new_skill, report = apply_patch_with_report(skill, ranked)
                    except ImportError:
                        new_skill = apply_patch(skill, ranked)
                else:
                    from skillopt.optimizer.rewrite import rewrite_skill_from_suggestions
                    # reasoning_effort default "high" 400s against vLLM's
                    # OpenAI-compatible endpoint; None omits the param
                    res = rewrite_skill_from_suggestions(
                        skill, ranked, max_completion_tokens=10000,
                        reasoning_effort=None)
                    new_skill = (res or {}).get("new_skill") or skill
                if new_skill.strip() != skill.strip():
                    used_mode = mode
                    break
                last_reason = f"{mode}: no textual change"
            else:
                raise ValueError(f"skillopt step rejected after 4 attempts: {last_reason}")

        after = tracker.summary().get("_total", {})
        usage = {"prompt_tokens": after.get("prompt_tokens", 0) - before.get("prompt_tokens", 0),
                 "completion_tokens": after.get("completion_tokens", 0) - before.get("completion_tokens", 0)}
        ctx.bridge.bill_skillopt_usage(
            usage, ref=f"skillopt-op-{parent.meta.node_id}-{ctx.params.get('step', 0)}")

        shutil.copytree(parent.skill_dir, ctx.staging_skill_dir, dirs_exist_ok=True)
        (ctx.staging_skill_dir / "SKILL.md").write_text(new_skill, encoding="utf-8")
        validate_artifact(ctx.staging_skill_dir)
        edits = (ranked or {}).get("edits", (ranked or {}).get("suggestions", []))
        return ProposedChild(
            description=f"skillopt {used_mode}: {len(edits)} item(s), lr={self.max_edits}",
            op_inputs={"n_traces": len(traces), "mode": used_mode,
                       "edits": edits[:8], "apply_report": report, "usage": usage})
