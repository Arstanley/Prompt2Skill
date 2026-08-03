#!/bin/bash
# Launch both frontier-data-agent pool builds (separate file: pkill-safe).
cd "$(dirname "$0")/.."
source configs/frontier.env
case "$1" in
  jeopardy)
    exec .venv/bin/python scripts/build_agentic_pool.py pools/qa-jeopardy-f0 \
      --quota 60 --target 130 --max-sessions 30 ;;
  xlsx)
    exec .venv/bin/python scripts/build_xlsx_pool.py pools/xlsx-agentic-f0 \
      --quota 30 --target 60 --max-sessions 16 ;;
  *) echo "usage: $0 jeopardy|xlsx"; exit 2 ;;
esac
