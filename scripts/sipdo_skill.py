"""SIPDO in skill space (arXiv 2505.19514 adapted): self-evolving skill via
closed-loop hard-sample generation.

Loop (per round):
  1. EVAL   — current skill answers every accumulated item (target model).
  2. GEN    — data agent creates new grounded items CONDITIONED ON the current
              skill text and its freshest failures ("items this skill would
              get wrong"). Retrieval-grounded, validated by add_items.
  3. SCREEN — new items the current skill already solves twice are marked
              easy; failures join the frontier. Difficulty is definitional:
              hard == current skill fails it.
  4. UPDATE — reflection on sampled failures rewrites the skill (target-model
              reflection, whole-doc); accepted only if the pool score
              improves (paired, same items).
Final skill is test-evaluated once on the real benchmark, OUTSIDE this loop.

Deliberately simple: one file, flat state.json, resume-safe per round.
Usage: sipdo_skill.py <workdir> [--rounds 8] [--gen-per-round 10]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

PROMPT = ("Develop a model that answers Jeopardy! questions based on searched "
          "articles. Each input contains web-search result snippets followed "
          "by a Jeopardy-style clue; the correct response is a short phrase "
          "found in the snippets; the model outputs only that short answer.")

SEED_SKILL = ("Answer the question using the provided context. Reply with "
              "only the answer, inside <answer></answer> tags.")

REFLECT = """You are improving a skill (system prompt) for a model that must:
{task}

CURRENT SKILL:
---
{skill}
---

The model, using this exact skill, FAILED these items (its wrong answer shown):
{failures}

Rewrite the COMPLETE skill so the model gets items like these right while
keeping what already works. Address the failure PATTERNS (how the model reads
the input, resolves distractors, picks the answer span, formats output) — do
not mention specific items. Keep it under 120 lines, imperative, concrete.
The model must still put its final answer inside <answer></answer> tags.
Output ONLY the new skill text, no commentary."""


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def _answer(resp: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
    return m[-1] if m else resp


def solve(bridge, skill: str, item: dict, *, temperature: float = 0.0,
          seed: int | None = 0) -> tuple[bool, str]:
    resp = bridge.chat_text(
        [{"role": "system", "content": skill},
         {"role": "user", "content": str(item["input"])}],
        kind="rollout", temperature=temperature, seed=seed, max_tokens=400)
    got = _answer(resp)
    ok = bool(_norm(item["reference_output"])) and \
        _norm(item["reference_output"]) in _norm(got)
    return ok, got


def eval_pool(bridge, skill: str, items: list[dict]) -> dict[str, tuple[bool, str]]:
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda it: solve(bridge, skill, it), items))
    return {str(it["id"]): r for it, r in zip(items, results)}


def generate_round(bridge, workdir: Path, rnd: int, skill: str,
                   failures: list[dict], n_items: int) -> list[dict]:
    """One challenger session: draft items, PROBE the live solver, deliver
    only what it actually gets wrong (verified-adversarial generation)."""
    import os

    from smolagents import CodeAgent, tool

    from prompt2skill.agents.frontier import agent_model
    from prompt2skill.agents.tools import ALL_TOOLS
    from prompt2skill.harness.loader import load_agent

    ws = workdir / f"gen-{rnd}"
    if not (ws / "items.jsonl").exists():
        ws.mkdir(parents=True, exist_ok=True)
        os.environ["P2S_WORKSPACE"] = str(ws)
        # validity gate INSIDE the adversarial game: without it the challenger
        # wins by delivering self-contradictory items (measured: ref 8849 vs
        # input text 8848 — solver "fails" because the item is broken)
        (ws / "item_contract.json").write_text(json.dumps(
            {"min_input_chars": 200, "require_grounded": True}))

        @tool
        def probe_model(input_text: str) -> str:
            """Ask the CURRENT model (with its current skill) to answer a
            candidate item input. Returns the model's answer. Use this to
            VERIFY a candidate is hard BEFORE delivering it: if the model
            answers correctly, the item is too easy — revise or discard.

            Args:
                input_text: the full item input exactly as the model would see it
            """
            _, got = solve(bridge, skill, {"input": input_text,
                                           "reference_output": ""},
                           temperature=0.7, seed=rnd)
            return got[:300]

        fb = "\n\n".join(
            f"FAILED ITEM (model answered {f['got']!r}, correct was "
            f"{f['reference_output']!r}):\n{f['input'][:1500]}"
            for f in failures[:3]) or "(none yet — first round)"
        task = (f"TASK SPEC: build items for this task:\n{PROMPT}\n\n"
                f"ADVERSARIAL ASSIGNMENT (SIPDO round {rnd}): you are the "
                f"CHALLENGER. The solver model currently uses this skill:\n"
                f"---\n{skill}\n---\nIts recent failures:\n{fb}\n\n"
                f"Deliver up to {n_items} NEW items the solver GETS WRONG, "
                "verified. Per item: draft (valid + grounded: answer verbatim "
                "in the input), call probe_model with the input; if the "
                "solver is CORRECT the item is too easy — revise (more "
                "indirection, stronger distractors, less salient answer) and "
                "probe again, at most twice, then move on. The MOMENT the "
                "solver answers one WRONG, deliver it via add_items — one "
                "item at a time, never hoard. A few verified-hard items beat "
                "many unverified ones; delivering fewer than the quota is "
                "fine. Reuse one retrieval across several candidates to save "
                "steps.")
        agent_def = load_agent("data-agent")
        agent = CodeAgent(
            tools=ALL_TOOLS + [probe_model],
            model=agent_model("http://127.0.0.1:8000/v1", "Qwen/Qwen3-32B"),
            max_steps=36, verbosity_level=1,
            additional_authorized_imports=[
                "json", "os", "re", "random", "pathlib", "hashlib", "math",
                "string", "collections", "itertools", "textwrap", "csv",
                "uuid", "time", "datasets", "wikipedia"])
        agent.run(agent_def.body + "\n\nWorkspace: " + str(ws) + "\n\n" + task)
        try:
            bridge.ledger.record(
                "datagen_llm", f"challenger-r{rnd}", 0.0,
                input_tokens=int(agent.monitor.total_input_token_count),
                output_tokens=int(agent.monitor.total_output_token_count))
        except Exception:
            pass
    out = []
    jl = ws / "items.jsonl"
    if not jl.exists():          # dry round: challenger delivered nothing
        return out
    for line in jl.read_text(encoding="utf-8").splitlines():
        try:
            it = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(it.get("input"), str) and \
                _norm(it.get("reference_output", "")) in _norm(it["input"]):
            out.append({"id": f"r{rnd}-{it['id']}", "input": it["input"],
                        "reference_output": it["reference_output"]})
    return out


def reflect_update(bridge, skill: str, items: list[dict],
                   results: dict, rnd: int) -> tuple[str, float, float]:
    """Try up to 3 reflected rewrites; accept the first that beats the pool
    score (paired: same items, temp 0)."""
    import random
    base = sum(ok for ok, _ in results.values()) / max(1, len(results))
    fails = [dict(it, got=results[str(it["id"])][1]) for it in items
             if not results[str(it["id"])][0]]
    if not fails:
        return skill, base, base
    for attempt in range(3):
        random.Random(rnd * 10 + attempt).shuffle(fails)
        shown = "\n\n".join(
            f"- INPUT (tail): ...{f['input'][-900:]}\n  MODEL ANSWERED: "
            f"{f['got'][:120]!r}\n  CORRECT: {f['reference_output']!r}"
            for f in fails[:6])
        cand = bridge.chat_text(
            [{"role": "user", "content": REFLECT.format(
                task=PROMPT, skill=skill, failures=shown)}],
            kind="operator_llm", temperature=0.8, seed=rnd * 100 + attempt,
            max_tokens=3000).strip()
        if len(cand) < 40:
            continue
        cand_results = eval_pool(bridge, cand, items)
        score = sum(ok for ok, _ in cand_results.values()) / len(cand_results)
        if score > base:
            return cand, base, score
    return skill, base, base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--gen-per-round", type=int, default=10)
    args = ap.parse_args()
    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    state_p = wd / "state.json"
    state = (json.loads(state_p.read_text()) if state_p.exists()
             else {"round": 0, "skill": SEED_SKILL, "items": [],
                   "history": []})
    ledger = BudgetLedger(wd / "budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)

    while state["round"] < args.rounds:
        rnd = state["round"]
        items = state["items"]
        results = eval_pool(bridge, state["skill"], items) if items else {}
        fails = [dict(it, got=results[str(it["id"])][1]) for it in items
                 if not results[str(it["id"])][0]]
        new = generate_round(bridge, wd, rnd, state["skill"], fails,
                             args.gen_per_round)
        if not new and not fails:
            state["history"].append({"round": rnd, "dry": True})
            state["round"] = rnd + 1
            state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1))
            dry = 0
            for h in reversed(state["history"]):
                if not h.get("dry"):
                    break
                dry += 1
            print(f"[sipdo r{rnd}] DRY round ({dry}/3 consecutive)", flush=True)
            if dry >= 3:
                print("stopping: 3 consecutive dry rounds", flush=True)
                break
            continue
        # screen new items against the CURRENT skill: hard == fails >=1 of 2
        hard = 0
        for it in new:
            misses = 0
            for rep in range(2):
                ok, _ = solve(bridge, state["skill"], it, temperature=0.7,
                              seed=500 + rep)
                misses += (not ok)
            it["born_hard"] = misses > 0
            hard += it["born_hard"]
        items.extend(new)
        results = eval_pool(bridge, state["skill"], items)
        new_skill, before, after = reflect_update(
            bridge, state["skill"], items, results, rnd)
        accepted = new_skill != state["skill"]
        state["skill"] = new_skill
        state["items"] = items
        state["round"] = rnd + 1
        state["history"].append(
            {"round": rnd, "pool": len(items), "new": len(new),
             "new_hard": hard, "score_before": round(before, 4),
             "score_after": round(after, 4), "accepted": accepted})
        state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        print(f"[sipdo r{rnd}] pool={len(items)} (+{len(new)}, {hard} hard) "
              f"score {before:.3f}->{after:.3f} accepted={accepted}",
              flush=True)

    skill_dir = wd / "final_skill"
    skill_dir.mkdir(exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: skill\ndescription: SIPDO self-evolved skill\n---\n"
        + state["skill"], encoding="utf-8")
    print(f"FINAL skill at {skill_dir}; history:")
    for h in state["history"]:
        print(" ", json.dumps(h), flush=True)


if __name__ == "__main__":
    main()
