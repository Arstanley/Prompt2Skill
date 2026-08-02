"""Agentic pool builder v2: sessions + difficulty screen + refill-to-quota.

Loop: agent session delivers items -> probe draft (fixed, from first batch)
screens them -> frontier counted -> if below quota, next session runs with
aggregate difficulty feedback. Final pool = stratified frontier selection.

Usage: build_agentic_pool.py <dest> [--quota 72] [--target 120] [--max-sessions 10] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.agents.data_agent1 import (_load_items, audit_items_against_spec,  # noqa: E402
                                             build_package_agentic)
from prompt2skill.datagen.difficulty import (difficulty_feedback, frontier_ids,  # noqa: E402
                                             screen_difficulty, stratified_select,
                                             write_probe_draft)
from prompt2skill.taskpkg import TaskPackage  # noqa: E402

PROMPT = ("Create a model that answers quiz-show-style trivia clues from provided "
          "search results. Each input has a context of about 10 short web-search "
          "snippets (most irrelevant to the clue) and a declarative trivia clue "
          "(a statement describing the answer, not a plain question); the answer "
          "is a short phrase (1-3 words) appearing in the snippets; the model "
          "outputs only that short answer phrase. Cover obscure facts, not just "
          "famous ones — items an average person would need the snippets to answer.")

DIVERSITY = ["world history and geography",
             "natural sciences, medicine, and technology",
             "sports, games, and competitions",
             "film, television, and music",
             "literature, visual arts, and mythology",
             "politics, economics, and organizations"]

REPS = 2

# structural contract for this task spec: input must carry the ~10 snippets,
# not just the clue. Enforced by add_items at delivery AND at merge (legacy).
CONTRACT = {"min_input_chars": 600,
            "required_regex": r"\[DOC\]|\[SNIPPET|Snippet \d|\n\n",
            "min_matches": 5}


def valid_input(it: dict) -> bool:
    import re
    inp = it.get("input")
    if not isinstance(inp, str) or len(inp) < CONTRACT["min_input_chars"]:
        return False
    return len(re.findall(CONTRACT["required_regex"], inp)) >= CONTRACT["min_matches"]


def merge_sessions(dest: Path, n_sessions: int) -> int:
    """Union all sessions' structurally valid items; returns total unique."""
    all_items, seen = [], set()
    for s in range(n_sessions):
        try:
            items = _load_items(dest / f"session-{s}")
        except Exception:
            continue
        for it in items:
            if not isinstance(it, dict) or not valid_input(it):
                continue
            key = str(it["input"])[:80]
            if key in seen:
                continue
            seen.add(key)
            iid = str(it["id"])
            it = dict(it, id=iid if iid.startswith(f"s{s}-") else f"s{s}-{iid}")
            all_items.append(it)
        sess = dest / f"session-{s}"
        for aux in ("verify.py", "task_spec.json"):
            if not (dest / aux).exists() and (sess / aux).exists():
                shutil.copy(sess / aux, dest / aux)
    (dest / "items.json").write_text(
        json.dumps(all_items, ensure_ascii=False, indent=1), encoding="utf-8")
    if not (dest / "manifest.json").exists():   # TaskPackage requires one
        (dest / "manifest.json").write_text(json.dumps(
            {"mode": "text", "analysis": "building", "counts": {}}), encoding="utf-8")
    return len(all_items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--quota", type=int, default=72, help="frontier items needed")
    ap.add_argument("--target", type=int, default=120, help="final pool size")
    ap.add_argument("--max-sessions", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(dest / "datagen-budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)

    feedback = ""
    s = 0
    while s < args.max_sessions:
        sess_dir = dest / f"session-{s}"
        sess_dir.mkdir(parents=True, exist_ok=True)
        (sess_dir / "item_contract.json").write_text(json.dumps(CONTRACT),
                                                     encoding="utf-8")
        if not ((sess_dir / "items.jsonl").exists() or (sess_dir / "items.json").exists()):
            hint = DIVERSITY[s % len(DIVERSITY)] + feedback
            try:
                build_package_agentic(bridge, PROMPT, sess_dir, n_items=15,
                                      seed=args.seed * 100 + s,
                                      diversity_hint=hint)
            except Exception as e:
                print(f"session {s} failed: {e}", flush=True)
        n = merge_sessions(dest, s + 1)
        # in-loop quality audit on not-yet-audited items: hard-but-malformed
        # items must be dropped BEFORE they count as frontier, and their
        # rejection reasons must reach the next session's feedback
        audited_p = dest / "audited.json"
        audited = (json.loads(audited_p.read_text()) if audited_p.exists()
                   else {"ok": [], "dropped": {}})
        items_now = json.loads((dest / "items.json").read_text(encoding="utf-8"))
        new_items = [i for i in items_now
                     if i["id"] not in set(audited["ok"]) | set(audited["dropped"])]
        if new_items:
            fails = audit_items_against_spec(bridge, dest, sample=len(items_now),
                                             only_ids=[i["id"] for i in new_items])
            bad = {f[0]: f[1] for f in fails}
            audited["dropped"].update(bad)
            audited["ok"] += [i["id"] for i in new_items if i["id"] not in bad]
            audited_p.write_text(json.dumps(audited, indent=0), encoding="utf-8")
        keep = [i for i in items_now if i["id"] not in audited["dropped"]]
        (dest / "items.json").write_text(
            json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
        probe = write_probe_draft(bridge, dest, dest / "probe_skill")
        scores = screen_difficulty(bridge, ledger, dest, probe, reps=REPS)
        valid_ids = {i["id"] for i in keep}
        scores = {i: p for i, p in scores.items() if i in valid_ids}
        front = frontier_ids(scores, REPS)
        print(f"[round {s}] pool={len(keep)} (audit-dropped {len(audited['dropped'])}) "
              f"screened={len(scores)} frontier={len(front)} (quota {args.quota})",
              flush=True)
        s += 1
        if len(front) >= args.quota:
            break
        feedback = difficulty_feedback(dest, scores, reps=REPS)
        if audited["dropped"]:
            reasons = list(audited["dropped"].values())[-4:]
            feedback += ("\nQUALITY AUDIT feedback: some delivered items were "
                         "REJECTED for format violations — hard items must STILL "
                         "follow the input format exactly (10 coherent ~60-word "
                         "web-search-style snippets, then the clue). Recent "
                         "rejection reasons:\n- " + "\n- ".join(r[:200] for r in reasons)
                         + "\n")

    # final stratified pool: frontier + easy canaries (valid items only)
    scores = json.loads((dest / "difficulty.json").read_text(encoding="utf-8"))
    valid_now = {i["id"] for i in json.loads((dest / "items.json").read_text(encoding="utf-8"))}
    scores = {i: p for i, p in scores.items() if i in valid_now}
    picked = stratified_select(scores, reps=REPS, target=args.target,
                               easy_frac=0.3, seed=args.seed)
    items = {i["id"]: i for i in json.loads((dest / "items.json").read_text(encoding="utf-8"))}
    final = [items[i] for i in picked if i in items]
    (dest / "items.json").write_text(json.dumps(final, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    import random
    ids = [i["id"] for i in final]
    random.Random(args.seed).shuffle(ids)
    n_val = int(len(ids) * 0.6)
    (dest / "split.json").write_text(json.dumps(
        {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]), "test": []},
        indent=1), encoding="utf-8")
    front_set = set(frontier_ids(scores, REPS))
    manifest = {
        "mode": "text", "analysis": "agentic + difficulty-calibrated refill",
        "counts": {"total": len(ids), "val": n_val, "train": len(ids) - n_val},
        "difficulty": {"screened": len(scores), "frontier_total": len(front_set),
                       "frontier_in_pool": sum(1 for i in ids if i in front_set),
                       "probe_pass_rate": round(sum(scores.values()) /
                                                (REPS * len(scores)), 3)},
        "sessions": s,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    failures = audit_items_against_spec(bridge, dest, sample=8)
    ok, cal = TaskPackage(dest).calibrate()
    manifest["calibration"] = cal
    manifest["audit_failures"] = failures[:5]
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("FINAL:", json.dumps(manifest), flush=True)
    if failures or not ok:
        print("WARNING: audit/calibration issues — inspect before running arms",
              flush=True)


if __name__ == "__main__":
    main()
