#!/bin/bash
cd "$(dirname "$0")/.."
source configs/frontier.env
exec .venv/bin/python scripts/test_eval_qa.py runs/qa-test-evals direct-sonnet45 \
  --n 1400 --concurrency 12 \
  --llm-base-url "$P2S_DATA_AGENT_BASE_URL" --llm-model claude-sonnet-4.5
