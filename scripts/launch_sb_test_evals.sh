#!/bin/bash
cd "$(dirname "$0")/.."
export P2S_EVAL_CONCURRENCY=5
case "$1" in
  xgepa)
    export P2S_LLM_BASE_URL=http://127.0.0.1:8001/v1
    exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals \
      runs/xlsx-f0-xgepa/graph/nodes/n0002-785b1d/skill sb-xgepa 1 ;;
  gepa)
    export P2S_LLM_BASE_URL=http://127.0.0.1:8000/v1
    exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals \
      runs/xlsx-f0-gepa/best_skill sb-gepa 1 ;;
  draft)
    export P2S_LLM_BASE_URL=http://127.0.0.1:8001/v1
    exec .venv/bin/python scripts/test_eval_skill.py runs/sb-test-evals \
      runs/xlsx-f0-xgepa/graph/nodes/n0000-02a198/skill sb-draft 1 ;;
esac
