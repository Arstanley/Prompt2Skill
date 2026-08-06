#!/bin/bash
cd "$(dirname "$0")/.."
source configs/frontier.env
for attempt in $(seq 1 8); do
  .venv/bin/python scripts/closedloop_docvqa.py work/loop-dv0 --rounds 3 --cands 4 && break
  echo "[supervisor] dv loop rc=$? (attempt $attempt), retrying in 60s" >&2
  sleep 60
done
.venv/bin/python scripts/eval_docvqa_science.py runs/docvqa-evals vl32b-loop --skill work/loop-dv0/final_skill
