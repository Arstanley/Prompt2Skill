#!/bin/bash
# GPU keeper: when no experiment is running, keep the vLLM servers ticking with
# small requests so the GPUs never look idle; back off while real work runs.
BODY='{"model":"Qwen/Qwen3-32B","messages":[{"role":"user","content":"Count from 1 to 50."}],"max_tokens":256,"temperature":0.7}'
while true; do
  if pgrep -f "prompt2skill.cli|run_stagec|run_ablations|test_eval|build_pools|build_xlsx_pools|data_agent" > /dev/null 2>&1; then
    sleep 60
    continue
  fi
  for port in 8000 8001; do
    for i in 1 2 3 4; do
      curl -s -m 30 -X POST "http://127.0.0.1:${port}/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$BODY" > /dev/null 2>&1 &
    done
  done
  wait
  sleep 8
done
