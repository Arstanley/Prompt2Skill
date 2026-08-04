#!/bin/bash
cd "$(dirname "$0")/.."
export P2S_LLM_BASE_URL=http://127.0.0.1:8000/v1
export P2S_EVAL_CONCURRENCY=5
exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals \
  runs/sb-test-evals/direct-emptyskill sb-direct 1
