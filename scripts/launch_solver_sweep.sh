#!/bin/bash
# Solver generality sweep: run the v2 loop + test evals per solver, sequential.
cd "$(dirname "$0")/.."
source configs/frontier.env
URL="$P2S_DATA_AGENT_BASE_URL"
run_solver() {
  name=$1; model=$2; url=$3
  .venv/bin/python scripts/closedloop_qa_v2.py work/loop-qa-$name \
    --rounds 6 --cands 6 --solver-base-url "$url" --solver-model "$model" \
    && .venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$name-loopv2 \
      --skill work/loop-qa-$name/final_skill --llm-base-url "$url" --llm-model "$model" --concurrency 10
  .venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$name-seed \
    --skill runs/qa-qonly-evals/seed-skill --llm-base-url "$url" --llm-model "$model" --concurrency 10
  .venv/bin/python scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$name-direct \
    --llm-base-url "$url" --llm-model "$model" --concurrency 10
}
case "$1" in
  proxy)
    run_solver sonnet claude-sonnet-4.5 "$URL"
    run_solver gpt55 gpt-5.5 "$URL" ;;
  qwen8b)
    run_solver qwen8b Qwen/Qwen3-8B "http://127.0.0.1:8001/v1" ;;
esac
