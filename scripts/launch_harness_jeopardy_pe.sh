#!/bin/bash
# P+E harness run: prompt + 4 real user examples -> dataset -> skill.
cd "$(dirname "$0")/.."
source configs/frontier.env
W=work/jeopardy-pe0
PROMPT="Develop a model that answers Jeopardy! questions based on searched articles. Each input contains web-search result snippets followed by a Jeopardy-style clue; the correct response is a short phrase found in the snippets; the model outputs only that short answer."
for TOPIC in "world history and empires" "science and inventions" \
             "literature and authors" "geography and capitals" \
             "arts, film and music"; do
  .venv/bin/python -m prompt2skill.harness.cli data "$PROMPT" -w $W \
    --n-items 14 --diversity "$TOPIC" \
    --examples configs/searchqa_user_examples.json
done
.venv/bin/python -m prompt2skill.harness.cli model -w $W --rollout-budget 300
