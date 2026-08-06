#!/bin/bash
# Overnight SB closed loop: supervisor + chained real-test eval of the result.
cd "$(dirname "$0")/.."
source configs/frontier.env
for attempt in $(seq 1 10); do
  .venv/bin/python scripts/closedloop_sb.py work/loop-sb0 --rounds 3 --cands 3 && break
  echo "[supervisor] sb loop rc=$? (attempt $attempt), retrying in 60s" >&2
  sleep 60
done
# test-once on the real 280 tasks (same protocol as every other SB row)
export P2S_LLM_BASE_URL=http://127.0.0.1:8000/v1
export P2S_EVAL_CONCURRENCY=5
.venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals work/loop-sb0/final_skill sb-loopv2 1
