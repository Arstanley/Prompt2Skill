#!/bin/bash
cd "$(dirname "$0")/.."
export P2S_LLM_BASE_URL=http://127.0.0.1:8001/v1
export P2S_EVAL_CONCURRENCY=4
case "$1" in
  gepa) exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals runs/dev3-gepa/best_skill sb-real-gepa 1 ;;
  graph) exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals runs/dev3-graph/graph/nodes/n0013-*/skill sb-real-graph 1 ;;
esac
