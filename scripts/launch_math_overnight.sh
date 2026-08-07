#!/bin/bash
# Overnight math loop: baselines -> loop (supervised) -> final test row.
cd "$(dirname "$0")/.."
# frontier budget exhausted 2026-08-06: local agent fallback
.venv/bin/python scripts/test_eval_math.py runs/math-evals math-seed --concurrency 8
.venv/bin/python scripts/test_eval_math.py runs/math-evals math-direct \
  --skill runs/math-evals/direct-skill --concurrency 8
for attempt in $(seq 1 10); do
  .venv/bin/python scripts/closedloop_math.py work/loop-math0 --rounds 5 --cands 5 && break
  echo "[supervisor] math loop rc=$? (attempt $attempt), retry 60s" >&2
  sleep 60
done
.venv/bin/python scripts/test_eval_math.py runs/math-evals math-loopv2 \
  --skill work/loop-math0/final_skill --concurrency 8
