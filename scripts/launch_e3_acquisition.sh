#!/bin/bash
# E3 launcher: loads frontier credentials, then runs the resumable orchestrator.
set -euo pipefail
cd "$(dirname "$0")/.."
source configs/frontier.env
mkdir -p runs/e3-acquisition
exec .venv/bin/python -u scripts/e3_acquisition.py
