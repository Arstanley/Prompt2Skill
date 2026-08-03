#!/bin/bash
cd "$(dirname "$0")/.."
name=$1
exec .venv/bin/python -m prompt2skill.cli --llm-base-url http://127.0.0.1:8001/v1 \
  run -c runs/$name.yaml --run-dir runs/$name --max-steps 60
