"""Stage C orchestrator: optimization arms + test evals, sequential queue.

For each (setting, seed) pool: xgepa arm + vanilla-gepa arm at matched budget;
then 1400-task test evals of every condition's output skill. Resume-safe at
every level (engine runs, gepa state, test evaluator records).

Usage: run_stagec.py [--seeds 0 1 2] [--budget 400] [--skip-tests]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

XGEPA_CFG = """run: {{name: {name}, seed: {seed}, budget_usd: null, max_rollouts: {budget}}}
benchmark:
  adapter: synthetic_qa
  root: {pool}
  domains: [searchqa]
  split: {{val_tasks: 0, test_tasks: 0, seed: {seed}}}
rollout: {{model: Qwen/Qwen3-32B, max_concurrent: 8, timeout_s: 300, max_turns: 1, train_batch: 0}}
operator_llm: {{model: Qwen/Qwen3-32B}}
operators: {{enabled: [draft, gepa, aggregate]}}
policy: {{name: {policy}, params: {{}}}}
allocator:
  name: halving
  rung0_tasks: 24
  rungs:
    - {{tasks: subset, reps: 1}}
    - {{tasks: full, reps: 2}}
"""


def sh(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def best_skill_dir(run_dir: Path) -> Path | None:
    sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                    str(ROOT / "third_party" / "Trace2Skill" / "src")]
    from prompt2skill.graph.store import GraphStore
    store = GraphStore(run_dir)
    best, best_n = None, -1.0
    for m in store.nodes():
        s = store.summary(m.node_id)
        if s.n >= 24 and (s.mean, s.n) > (best_n, 0):
            best, best_n = m.node_id, s.mean
    return store.skill_dir(best) if best else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--tag", default="", help="pool dir tag: pools/qa{tag}-*")
    args = ap.parse_args()

    runs = ROOT / "runs"
    tests = ROOT / "runs" / "qa-test-evals"
    arms = []
    for seed in args.seeds:
        for setting in ("P", "PE"):
            pool = ROOT / "pools" / f"qa{args.tag}-{setting}-s{seed}"
            if not (pool / "pool_manifest.json").exists():
                print(f"SKIP {pool.name}: pool missing")
                continue
            for policy in ("xgepa", "gepa_loop"):
                name = f"qa{args.tag}-{setting}-s{seed}-{policy}"
                run_dir = runs / name
                cfg = runs / f"{name}.yaml"
                cfg.write_text(XGEPA_CFG.format(
                    name=name, seed=seed, budget=args.budget,
                    pool=str(pool), policy=policy))
                print(f"=== arm {name}")
                rc = sh([PY, "-m", "prompt2skill.cli", "run", "-c", str(cfg),
                         "--run-dir", str(run_dir), "--max-steps", "40"],
                        runs / f"{name}.log")
                print(f"    exit {rc}")
                arms.append((name, run_dir, policy))

    if args.skip_tests:
        return
    # test evals: optimized arms + one-shot drafts (the xgepa run's root draft)
    for name, run_dir, policy in arms:
        if policy == "gepa_loop":
            skill = run_dir / "best_skill"
        else:
            skill = best_skill_dir(run_dir)
        if skill and Path(skill).exists():
            sh([PY, "scripts/test_eval_qa.py", str(tests), name,
                "--skill", str(skill)], tests / f"{name}.log")
            print(f"tested {name}")
    print("done")


if __name__ == "__main__":
    main()
