#!/bin/bash
cd "$(dirname "$0")/.."
source configs/frontier.env
URL="$P2S_DATA_AGENT_BASE_URL"
.venv/bin/python scripts/closedloop_qa_v2.py work/loop-qa-gpt55 \
  --rounds 6 --cands 6 --solver-base-url "$URL" --solver-model gpt-5.5 \
  && .venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-gpt55-loopv2 \
    --skill work/loop-qa-gpt55/final_skill --llm-base-url "$URL" --llm-model gpt-5.5 --concurrency 4
.venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-gpt55-seed \
  --skill runs/qa-qonly-evals/seed-skill --llm-base-url "$URL" --llm-model gpt-5.5 --concurrency 4
.venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-gpt55-direct \
  --llm-base-url "$URL" --llm-model gpt-5.5 --concurrency 4
