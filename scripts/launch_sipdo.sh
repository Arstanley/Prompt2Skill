#!/bin/bash
cd "$(dirname "$0")/.."
source configs/frontier.env
exec .venv/bin/python scripts/sipdo_skill.py work/sipdo-qa0 --rounds 8 --gen-per-round 10
