#!/bin/bash
# Self-restarting supervisor: the loop is resume-safe (state.json + per-round
# workspaces), so silent process deaths just resume where they left off.
cd "$(dirname "$0")/.."
source configs/frontier.env
for attempt in $(seq 1 12); do
  .venv/bin/python scripts/closedloop_qa.py work/loop-qa0 \
    --rounds 4 --per-round 100 --optimizer skillopt --rollouts-per-round 400
  rc=$?
  [ $rc -eq 0 ] && exit 0
  echo "[supervisor] loop exited rc=$rc (attempt $attempt), restarting in 30s" >&2
  sleep 30
done
exit 1
