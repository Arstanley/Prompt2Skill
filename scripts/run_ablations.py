"""Mechanism ablations on the v2 P pools (primary setting), 3 seeds.

Variants (each = full X-GEPA minus one mechanism):
  noxb    — cross_branch off (no experience pool / lineage in reflections)
  vanedit — vanilla GEPA edit prompt (no localized template, no collapse guard)

Compare against the existing full X-GEPA arms (runs/qad-P-s{seed}-xgepa) with
paired McNemar on the 1400-task test evals.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")

CFG = """run: {{name: {name}, seed: {seed}, budget_usd: null, max_rollouts: 400}}
benchmark:
  adapter: synthetic_qa
  root: {pool}
  domains: [searchqa]
  split: {{val_tasks: 0, test_tasks: 0, seed: {seed}}}
rollout: {{model: Qwen/Qwen3-32B, max_concurrent: 8, timeout_s: 300, max_turns: 1, train_batch: 0}}
operator_llm: {{model: Qwen/Qwen3-32B}}
operators: {{enabled: [draft, gepa, aggregate]}}
policy: {{name: xgepa, params: {params}}}
allocator:
  name: halving
  rung0_tasks: 24
  rungs:
    - {{tasks: subset, reps: 1}}
    - {{tasks: full, reps: 2}}
"""

VARIANTS = {
    "noxb": "{cross_branch: false}",
    "vanedit": "{localized_edits: false}",
}


def sh(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def best_skill_dir(run_dir: Path):
    sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Trace2Skill"),
                    str(ROOT / "third_party" / "Trace2Skill" / "src")]
    from prompt2skill.graph.store import GraphStore
    store = GraphStore(run_dir)
    best, best_m = None, -1.0
    for m in store.nodes():
        s = store.summary(m.node_id)
        if s.n >= 24 and s.mean > best_m:
            best, best_m = m.node_id, s.mean
    return store.skill_dir(best) if best else None


def main():
    runs, tests = ROOT / "runs", ROOT / "runs" / "qa-test-evals"
    done = []
    for variant, params in VARIANTS.items():
        for seed in (0, 1, 2):
            name = f"qad-P-s{seed}-xgepa-{variant}"
            pool = ROOT / "pools" / f"qad-P-s{seed}"
            cfg = runs / f"{name}.yaml"
            cfg.write_text(CFG.format(name=name, seed=seed, pool=str(pool),
                                      params=params))
            print(f"=== arm {name}", flush=True)
            rc = sh([PY, "-m", "prompt2skill.cli", "run", "-c", str(cfg),
                     "--run-dir", str(runs / name), "--max-steps", "40"],
                    runs / f"{name}.log")
            print(f"    exit {rc}", flush=True)
            done.append(name)
    for name in done:
        skill = best_skill_dir(runs / name)
        if skill and Path(skill).exists():
            sh([PY, "scripts/test_eval_qa.py", str(tests), name,
                "--skill", str(skill)], tests / f"{name}.log")
            print(f"tested {name}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
