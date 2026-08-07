#!/bin/bash
cd "$(dirname "$0")/.."
# frontier budget exhausted 2026-08-06: local agent fallback
M=Qwen/Qwen2.5-VL-7B-Instruct
.venv/bin/python scripts/eval_docvqa_science.py runs/docvqa-evals vl7b-seed --llm-model $M
for attempt in $(seq 1 8); do
  .venv/bin/python scripts/closedloop_docvqa.py work/loop-dv7b --rounds 3 --cands 4 --solver-model $M && break
  echo "[supervisor] dv7b rc=$? (attempt $attempt), retry in 60s" >&2
  sleep 60
done
.venv/bin/python scripts/eval_docvqa_science.py runs/docvqa-evals vl7b-loop --skill work/loop-dv7b/final_skill --llm-model $M
