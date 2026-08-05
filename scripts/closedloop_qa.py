"""Closed-loop self-evolving skill development (revised framework, 2026-08-04).

User vision: the contribution is the LOOP, not the optimizer.
  prompt ("I want a model to answer Jeopardy! questions")
    -> data agent RETRIEVES real task data (grounded: actual Jeopardy Q/A,
       Prompt2Model-style dataset search) conditioned on the current skill's
       FAILURE INSTANCES
    -> swappable optimizer (default: SkillOpt) optimizes the skill on the pool
    -> failures of the optimized skill feed the next data round
    -> repeat; final skill tested ONCE on the real benchmark, question-only.

Difficulty comes from RETRIEVAL, not construction: real questions are valid
by construction, and hard ones exist in the bank — the loop finds them.

Leakage guard: retrieved questions matching any SearchQA test question are
dropped before entering the pool.

Usage: closedloop_qa.py <workdir> [--rounds 4] [--per-round 100]
                        [--optimizer skillopt]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402

PROMPT = "I want a model to answer Jeopardy! questions."

SEED_SKILL = ("Answer the Jeopardy! question. Reply with only the answer, "
              "inside <answer></answer> tags.")

VERIFY_PY = '''import re, string
def _norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"\\b(a|an|the)\\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\\s+", " ", s).strip()
def verify(item, response, workdir):
    m = re.findall(r"<answer>(.*?)</answer>", str(response), flags=re.S)
    got = _norm(m[-1] if m else response)
    ref = _norm(item["reference_output"])
    ok = bool(ref) and (ref == got or ref in got)
    return ok, "" if ok else f"expected {item['reference_output']!r}"
'''


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def test_question_norms() -> set:
    from prompt2skill.bench.skillopt_envs import SearchQAAdapter
    ad = SearchQAAdapter()
    test = set(ad.split_ids()["test"])
    return {_norm(ad.item(t.task_id)["question"])
            for t in ad.discover() if t.task_id in test}


def data_round(bridge, wd: Path, rnd: int, failures: list[dict],
               per_round: int) -> list[dict]:
    """Data agent retrieves REAL Jeopardy Q/A, conditioned on failures."""
    import os

    from smolagents import CodeAgent

    from prompt2skill.agents.frontier import agent_model
    from prompt2skill.agents.tools import ALL_TOOLS
    from prompt2skill.harness.loader import load_agent

    ws = wd / f"data-{rnd}"
    if not (ws / "items.jsonl").exists():
        ws.mkdir(parents=True, exist_ok=True)
        os.environ["P2S_WORKSPACE"] = str(ws)
        (ws / "item_contract.json").write_text(json.dumps(
            {"min_input_chars": 20}))
        fb = ""
        if failures:
            shown = "\n".join(
                f"- Q: {f['input'][:220]}\n  correct: "
                f"{f['reference_output']!r}; model answered: {f['got'][:80]!r}"
                for f in failures[:12])
            fb = (f"\n\nFAILURE FEEDBACK (round {rnd}): the current optimized "
                  f"skill still gets these REAL questions wrong:\n{shown}\n"
                  "Retrieve MORE real questions LIKE THESE — same categories, "
                  "answer types, and difficulty profile (obscure entities, "
                  "wordplay, common-noun answers, before-and-after, etc.). "
                  "Prioritize what the model finds hard.")
        task = (f"TASK SPEC: the user wants: {PROMPT}\n\n"
                "Build the dataset by RETRIEVING REAL Jeopardy! questions "
                "with their correct answers — actual aired questions from "
                "public sources (HuggingFace datasets of Jeopardy/J! Archive "
                "questions are ideal: search_hf_datasets + peek_hf_dataset, "
                "then bulk-sample with the fetch_hf_rows tool — NEVER iterate "
                "load_dataset yourself, it crashes the sandbox; web "
                "sources also fine). Do NOT write questions yourself — every "
                "item must be a real question you retrieved, verbatim, with "
                "its real answer. Sample DIVERSELY across categories and "
                f"difficulty. Deliver {per_round} items via add_items as "
                '{"id", "input": "<the question, optionally with its '
                'category prefix>", "reference_output": "<the answer>"}.'
                + fb)
        agent_def = load_agent("data-agent")
        agent = CodeAgent(
            tools=ALL_TOOLS,
            model=agent_model("http://127.0.0.1:8000/v1", "Qwen/Qwen3-32B"),
            max_steps=30, verbosity_level=1,
            additional_authorized_imports=[
                "json", "os", "re", "random", "pathlib", "hashlib", "math",
                "string", "collections", "itertools", "textwrap", "csv",
                "uuid", "time"])
        agent.run(agent_def.body + "\n\nWorkspace: " + str(ws) + "\n\n" + task)
        try:
            bridge.ledger.record(
                "datagen_llm", f"data-r{rnd}", 0.0,
                input_tokens=int(agent.monitor.total_input_token_count),
                output_tokens=int(agent.monitor.total_output_token_count))
        except Exception:
            pass
    out = []
    jl = ws / "items.jsonl"
    if not jl.exists():
        return out
    for line in jl.read_text(encoding="utf-8").splitlines():
        try:
            it = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(it.get("input"), str) and \
                isinstance(it.get("reference_output"), str):
            out.append({"id": f"r{rnd}-{it['id']}", "input": it["input"],
                        "reference_output": it["reference_output"]})
    return out


def write_pool(wd: Path, items: list[dict], seed: int = 0) -> Path:
    import random
    pool = wd / "pool"
    pool.mkdir(exist_ok=True)
    (pool / "items.json").write_text(json.dumps(items, ensure_ascii=False,
                                                indent=1), encoding="utf-8")
    (pool / "verify.py").write_text(VERIFY_PY, encoding="utf-8")
    ids = [str(i["id"]) for i in items]
    random.Random(seed).shuffle(ids)
    n_val = int(len(ids) * 0.6)
    (pool / "split.json").write_text(json.dumps(
        {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]),
         "test": []}, indent=1), encoding="utf-8")
    (pool / "manifest.json").write_text(json.dumps(
        {"mode": "text", "analysis": "closed-loop retrieved Jeopardy pool",
         "counts": {"total": len(ids), "val": n_val,
                    "train": len(ids) - n_val}}, indent=1))
    return pool


def optimize(wd: Path, rnd: int, pool: Path, seed_skill_md: Path,
             optimizer: str, max_rollouts: int) -> Path:
    """One optimizer run (swappable; default skillopt), warm-started."""
    import yaml
    ops = {"skillopt": {"operators": {"enabled": ["draft", "skillopt"],
                                     "skillopt_max_edits": 4,
                                     "seed_source": "human",
                                     "seed_path": str(seed_skill_md)},
                        "policy": {"name": "skillopt_greedy",
                                   "params": {"max_edit_steps": 8}}},
           "gepa": {"operators": {"enabled": [], "seed_source": "human",
                                  "seed_path": str(seed_skill_md)},
                    "policy": {"name": "gepa_loop", "params": {}}},
           "xgepa": {"operators": {"enabled": ["draft", "gepa", "aggregate"],
                                   "seed_source": "human",
                                   "seed_path": str(seed_skill_md)},
                     "policy": {"name": "xgepa", "params": {}}}}[optimizer]
    name = f"{wd.name}-r{rnd}-{optimizer}"
    cfg = {"run": {"name": name, "seed": 0, "budget_usd": None,
                   "max_rollouts": max_rollouts},
           "benchmark": {"adapter": "taskpkg", "root": str(pool),
                         "domains": ["taskpkg"],
                         "split": {"val_tasks": 0, "test_tasks": 0, "seed": 0}},
           "rollout": {"model": "Qwen/Qwen3-32B", "max_concurrent": 8,
                       "timeout_s": 300, "max_turns": 1, "train_batch": 0},
           "operator_llm": {"model": "Qwen/Qwen3-32B"},
           "allocator": {"name": "halving", "rung0_tasks": 24,
                         "rungs": [{"tasks": "subset", "reps": 1},
                                   {"tasks": "full", "reps": 2}]},
           **ops}
    run_dir = ROOT / "runs" / name
    cfg_p = ROOT / "runs" / f"{name}.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    subprocess.run([sys.executable, "-m", "prompt2skill.cli",
                    "run", "-c", str(cfg_p), "--run-dir", str(run_dir),
                    "--max-steps", "40"], cwd=ROOT, check=False,
                   capture_output=True, text=True, timeout=14400)
    return run_dir


def best_skill(run_dir: Path) -> tuple[Path, float]:
    from prompt2skill.harness.tools import best_nodes
    rows = json.loads(best_nodes(str(run_dir), 1))
    if not rows:
        raise RuntimeError(f"no scored nodes in {run_dir}")
    return Path(rows[0]["skill_dir"]) / "SKILL.md", rows[0]["val_mean"]


def skill_failures(bridge, skill_md: Path, items: list[dict]) -> list[dict]:
    """Evaluate the optimized skill on the pool; return failure instances."""
    from concurrent.futures import ThreadPoolExecutor

    from prompt2skill.operators.gepa_op import _split_frontmatter
    _, body = _split_frontmatter(skill_md.read_text(encoding="utf-8"))

    def one(it):
        resp = bridge.chat_text(
            [{"role": "system", "content": body},
             {"role": "user", "content": str(it["input"])}],
            kind="rollout", temperature=0.0, seed=0, max_tokens=300)
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = m[-1] if m else resp
        ok = _norm(it["reference_output"]) in _norm(got)
        return it, ok, got
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(one, items))
    return [dict(it, got=got) for it, ok, got in rows if not ok]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per-round", type=int, default=100)
    ap.add_argument("--optimizer", default="skillopt",
                    choices=["skillopt", "gepa", "xgepa"])
    ap.add_argument("--rollouts-per-round", type=int, default=400)
    args = ap.parse_args()
    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    state_p = wd / "state.json"
    state = (json.loads(state_p.read_text()) if state_p.exists()
             else {"round": 0, "items": [], "failures": [],
                   "skill_md": "", "history": []})
    ledger = BudgetLedger(wd / "budget.jsonl")
    bridge = LLMBridge(LLMConfig(), ledger)
    seed_md = wd / "seed" / "SKILL.md"
    seed_md.parent.mkdir(exist_ok=True)
    if not seed_md.exists():
        seed_md.write_text("---\nname: skill\ndescription: seed\n---\n"
                           + SEED_SKILL, encoding="utf-8")
    test_norms = test_question_norms()

    while state["round"] < args.rounds:
        rnd = state["round"]
        new = data_round(bridge, wd, rnd, state["failures"], args.per_round)
        # leakage guard: drop anything matching a test question
        seen = {_norm(i["input"])[:120] for i in state["items"]}
        kept = []
        leaked = dup = 0
        for it in new:
            nq = _norm(it["input"])
            if any(nq[-100:] in t or t[-100:] in nq for t in test_norms if t):
                leaked += 1
                continue
            if nq[:120] in seen:
                dup += 1
                continue
            seen.add(nq[:120])
            kept.append(it)
        state["items"].extend(kept)
        if len(state["items"]) < 20:
            print(f"[loop r{rnd}] only {len(state['items'])} items "
                  f"(+{len(kept)}, leaked {leaked}, dup {dup}) — need more",
                  flush=True)
            state["round"] = rnd + 1
            state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1))
            continue
        pool = write_pool(wd, state["items"])
        prev = Path(state["skill_md"]) if state["skill_md"] else seed_md
        run_dir = optimize(wd, rnd, pool, prev, args.optimizer,
                           args.rollouts_per_round)
        skill_md, val = best_skill(run_dir)
        fails = skill_failures(bridge, skill_md, state["items"])
        state["skill_md"] = str(skill_md)
        state["failures"] = [{"input": f["input"],
                              "reference_output": f["reference_output"],
                              "got": f["got"]} for f in fails]
        state["round"] = rnd + 1
        state["history"].append(
            {"round": rnd, "pool": len(state["items"]), "added": len(kept),
             "leaked": leaked, "dup": dup, "best_val": val,
             "failures": len(fails)})
        state_p.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        print(f"[loop r{rnd}] pool={len(state['items'])} (+{len(kept)}, "
              f"leaked {leaked}, dup {dup}) best_val={val:.3f} "
              f"failures={len(fails)}", flush=True)

    # FINAL SELECTION on unbiased data (user design fix, 2026-08-04): the
    # loop's pool is failure-enriched = a biased validator; gains on it are
    # partly regression-to-mean and do not transfer (measured: pool-val
    # ordering inverted on both a fresh bank slice and the real test).
    # Select among {seed, every round's best} on a FRESH unconditioned
    # retrieval — guarantees output >= seed up to selection noise.
    from prompt2skill.harness.tools import best_nodes as _bn
    from prompt2skill.operators.gepa_op import _split_frontmatter

    cands = {"seed": SEED_SKILL}
    for rnd in range(args.rounds):
        rows = json.loads(_bn(str(ROOT / "runs" /
                                  f"{wd.name}-r{rnd}-{args.optimizer}"), 1))
        if rows:
            _, body = _split_frontmatter(
                (Path(rows[0]["skill_dir"]) / "SKILL.md").read_text())
            cands[f"r{rnd}"] = body
    sel_p = wd / "selection_set.json"
    if sel_p.exists():
        sel = json.loads(sel_p.read_text())
    else:
        from prompt2skill.agents.tools import fetch_hf_rows
        pool_norms = {_norm(i["input"])[:120] for i in state["items"]}
        sel = []
        for skip in (50000, 80000, 110000, 140000, 170000):
            for r in json.loads(fetch_hf_rows(
                    "openaccess-ai-collective/jeopardy", n=250, skip=skip)):
                q, a = str(r.get("question", "")), str(r.get("answer", ""))
                nq = _norm(q)
                if not q or not a or nq[:120] in pool_norms:
                    continue
                if any(nq[-100:] in t or t[-100:] in nq
                       for t in test_norms if t):
                    continue
                sel.append({"input": q, "reference_output": a})
            if len(sel) >= 500:
                break
        sel = sel[:500]
        sel_p.write_text(json.dumps(sel, ensure_ascii=False))
    scores = {}
    for name, body in cands.items():
        fails = skill_failures(bridge, _write_tmp_skill(wd, name, body), sel)
        scores[name] = 1 - len(fails) / max(1, len(sel))
        print(f"[select] {name}: {scores[name]:.3f} on {len(sel)} unbiased",
              flush=True)
    winner = max(scores, key=lambda k: (scores[k], k == "seed"))
    final = wd / "final_skill"
    final.mkdir(exist_ok=True)
    (final / "SKILL.md").write_text(
        "---\nname: skill\ndescription: closed-loop selected skill\n---\n"
        + cands[winner], encoding="utf-8")
    print(f"FINAL skill = {winner} ({scores[winner]:.3f}) at {final}",
          flush=True)
    for h in state["history"]:
        print(" ", json.dumps(h), flush=True)


def _write_tmp_skill(wd: Path, name: str, body: str) -> Path:
    p = wd / "sel_cands" / name
    p.mkdir(parents=True, exist_ok=True)
    md = p / "SKILL.md"
    md.write_text("---\nname: skill\ndescription: cand\n---\n" + body,
                  encoding="utf-8")
    return md


if __name__ == "__main__":
    main()
