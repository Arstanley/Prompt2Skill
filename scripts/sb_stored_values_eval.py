"""SpreadsheetBench re-evaluation with a shared stored-values scoring note.

Every method (empty direct skill, seed skill, shipped Prompt2Skill skill) gets
the same harness-level note (configs/sb_stored_values_note.md) appended to
each task prompt; skills are unchanged. One run per arm on the 280-task test
split, Haiku 4.5 and GPT-5.5 queues in parallel, all proxy calls through the
shared limiter (P2S_RPM). Respects runs/EXPERIMENTS_STOPPED.json: each arm
starts only while SCOPE is in allowed_campaigns, and a running arm is
terminated if SCOPE is removed.

Usage: source <env with P2S_AGENT_BASE_URL/P2S_AGENT_API_KEY>;
       python scripts/sb_stored_values_eval.py [--haiku-p2s-replicate]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "sb-stored-values-v1"
CONTROL = ROOT / "runs/EXPERIMENTS_STOPPED.json"
NOTE = ROOT / "configs/sb_stored_values_note.md"
RUN_DIR = ROOT / "runs/sb-test-evals"
DIRECT = ROOT / "runs/sb-test-evals/direct-emptyskill"
SEED = ROOT / "work/loop-sb-gpt55/skills/fsel-seed"
P2S = {"haiku": ROOT / "work/loop-sb-haiku/final_skill",
       "gpt55": ROOT / "work/loop-sb-gpt55/final_skill"}
MODELS = {"haiku": "claude-haiku-4.5", "gpt55": "gpt-5.5"}


def authorized() -> bool:
    for attempt in range(6):
        try:
            return SCOPE in json.loads(CONTROL.read_text()).get("allowed_campaigns", [])
        except (OSError, json.JSONDecodeError):
            time.sleep(0.25 * 2 ** attempt)
    return False


def run_arm(label: str, model: str, skill: Path, python: str) -> int:
    if not authorized():
        print(f"[{label}] {SCOPE} not authorized; skipping", flush=True)
        return -1
    env = dict(os.environ,
               P2S_LLM_BASE_URL=os.environ["P2S_AGENT_BASE_URL"],
               P2S_LLM_MODEL=model,
               P2S_EVAL_CONCURRENCY=os.environ.get("P2S_EVAL_CONCURRENCY", "5"),
               P2S_SB_TASK_NOTE=str(NOTE),
               P2S_RPM=os.environ.get("P2S_RPM", "40"))
    log = RUN_DIR / "test_eval" / f"{label}.log"
    cmd = [python, str(ROOT / "scripts/test_eval_skill.py"), str(RUN_DIR),
           str(skill), label, "1"]
    print(f"[{label}] start {model} skill={skill.relative_to(ROOT)}", flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(30)
            if not authorized():
                print(f"[{label}] {SCOPE} removed; terminating", flush=True)
                proc.terminate()
                proc.wait(timeout=120)
                return -2
    print(f"[{label}] exit {proc.returncode}", flush=True)
    return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--haiku-p2s-replicate", action="store_true",
                    help="also run Haiku's shipped P2S skill (identical to its seed)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--all-parallel", action="store_true",
                    help="run every arm concurrently instead of per-model queues")
    ap.add_argument("--arms", default="",
                    help="comma-separated labels to run (default: all)")
    args = ap.parse_args()
    queues = {
        "haiku": [("sb-sv-direct-haiku", DIRECT), ("sb-sv-seed-haiku", SEED)]
                 + ([("sb-sv-loop-haiku", P2S["haiku"])] if args.haiku_p2s_replicate else []),
        "gpt55": [("sb-sv-direct-gpt55", DIRECT), ("sb-sv-loop-gpt55", P2S["gpt55"]),
                  ("sb-sv-seed-gpt55", SEED)],
    }
    if args.arms:
        keep = set(args.arms.split(","))
        queues = {tag: [a for a in arms if a[0] in keep] for tag, arms in queues.items()}

    def worker(tag: str) -> None:
        for label, skill in queues[tag]:
            if run_arm(label, MODELS[tag], skill, args.python) < 0:
                return

    if args.all_parallel:
        threads = [threading.Thread(target=run_arm,
                                    args=(label, MODELS[tag], skill, args.python))
                   for tag, arms in queues.items() for label, skill in arms]
    else:
        threads = [threading.Thread(target=worker, args=(t,)) for t in queues]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
