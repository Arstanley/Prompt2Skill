#!/bin/bash
# Main-matrix runs: 4 datasets x 4 solvers, ALL loops with gpt-5.5 reflector.
# Chains: A=GPU0(32B) B=GPU1(8B) C=proxy(gpt-5.5 solver) D=proxy(haiku solver)
# Usage: launch_matrix_rgpt.sh <A|B|C|D>
set -u
cd "$(dirname "$0")/.."
source configs/frontier.env
PROXY="$P2S_AGENT_BASE_URL"
PY=.venv/bin/python
REFL="--reflector-base-url $PROXY --reflector-model gpt-5.5"
SQ_X="--exclude-datasets rajpurkar/squad,squad,mrqa,squad_v2 --exclude-questions data/squad-test.json"
MA_X="--exclude-datasets aime,aimo,math-ai,omni-math,olympiadbench --exclude-questions data/aime-test.json"
SQ_P="I want a model that reads a passage and answers questions about it."
MA_P="I want a model that answers math olympiad questions."

case "$1" in
A)  # SQuAD-32B loop+test, then SearchQA-32B loop+test (GPU0)
  $PY scripts/closedloop_auto.py work/loop-squad-32b-rgpt --prompt "$SQ_P" $SQ_X \
      --rounds 5 --cands 5 --solver-base-url http://127.0.0.1:8000/v1 \
      --solver-model Qwen/Qwen3-32B $REFL
  $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-32b-rgpt \
      --skill work/loop-squad-32b-rgpt/final_skill --n 1000 --concurrency 8
  $PY scripts/closedloop_qa_v2.py work/loop-qa-32b-rgpt --rounds 5 --cands 5 \
      --solver-base-url http://127.0.0.1:8000/v1 --solver-model Qwen/Qwen3-32B $REFL
  $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-32b-rgpt \
      --skill work/loop-qa-32b-rgpt/final_skill --n 1400 --concurrency 12
  ;;
B)  # AIME-8B baselines+loop+test, then SearchQA-8B loop+test (GPU1)
  $PY scripts/test_eval_math.py runs/math-evals math-direct-8b \
      --skill runs/math-evals/direct-skill --concurrency 8 \
      --llm-base-url http://127.0.0.1:8001/v1 --llm-model Qwen/Qwen3-8B
  $PY scripts/test_eval_math.py runs/math-evals math-seed-8b --concurrency 8 \
      --llm-base-url http://127.0.0.1:8001/v1 --llm-model Qwen/Qwen3-8B
  $PY scripts/closedloop_auto.py work/loop-math-8b-rgpt --prompt "$MA_P" $MA_X \
      --rounds 4 --cands 5 --solver-base-url http://127.0.0.1:8001/v1 \
      --solver-model Qwen/Qwen3-8B $REFL
  $PY scripts/test_eval_math.py runs/math-evals math-autoloop-8b-rgpt \
      --skill work/loop-math-8b-rgpt/final_skill --concurrency 8 \
      --llm-base-url http://127.0.0.1:8001/v1 --llm-model Qwen/Qwen3-8B
  $PY scripts/closedloop_qa_v2.py work/loop-qa-8b-rgpt --rounds 5 --cands 5 \
      --solver-base-url http://127.0.0.1:8001/v1 --solver-model Qwen/Qwen3-8B $REFL
  $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-8b-rgpt \
      --skill work/loop-qa-8b-rgpt/final_skill --n 1400 --concurrency 12 \
      --llm-base-url http://127.0.0.1:8001/v1 --llm-model Qwen/Qwen3-8B
  ;;
C)  # gpt-5.5 solver: SQuAD baselines+loop+test, then AIME baselines+loop+test
  $PY scripts/test_eval_squad.py runs/squad-evals squad-direct-gpt55 \
      --n 1000 --concurrency 4 --llm-base-url $PROXY --llm-model gpt-5.5
  $PY scripts/test_eval_squad.py runs/squad-evals squad-seed-gpt55 \
      --skill work/squad/seed-skill --n 1000 --concurrency 4 \
      --llm-base-url $PROXY --llm-model gpt-5.5
  $PY scripts/closedloop_auto.py work/loop-squad-gpt55-rgpt --prompt "$SQ_P" $SQ_X \
      --rounds 4 --cands 5 --solver-base-url $PROXY --solver-model gpt-5.5 $REFL
  $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-gpt55-rgpt \
      --skill work/loop-squad-gpt55-rgpt/final_skill --n 1000 --concurrency 4 \
      --llm-base-url $PROXY --llm-model gpt-5.5
  $PY scripts/test_eval_math.py runs/math-evals math-direct-gpt55 \
      --skill runs/math-evals/direct-skill --concurrency 4 \
      --llm-base-url $PROXY --llm-model gpt-5.5
  $PY scripts/test_eval_math.py runs/math-evals math-seed-gpt55 --concurrency 4 \
      --llm-base-url $PROXY --llm-model gpt-5.5
  $PY scripts/closedloop_auto.py work/loop-math-gpt55-rgpt --prompt "$MA_P" $MA_X \
      --rounds 3 --cands 4 --solver-base-url $PROXY --solver-model gpt-5.5 $REFL
  $PY scripts/test_eval_math.py runs/math-evals math-autoloop-gpt55-rgpt \
      --skill work/loop-math-gpt55-rgpt/final_skill --concurrency 4 \
      --llm-base-url $PROXY --llm-model gpt-5.5
  ;;
D)  # claude-haiku-4.5 solver: SearchQA, SQuAD, AIME (baselines+loop+test each)
  $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-haiku-direct \
      --n 1400 --concurrency 4 --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-haiku-seed \
      --skill work/qa-seed-skill --n 1400 --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/closedloop_qa_v2.py work/loop-qa-haiku-rgpt --rounds 5 --cands 5 \
      --solver-base-url $PROXY --solver-model claude-haiku-4.5 $REFL
  $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-haiku-rgpt \
      --skill work/loop-qa-haiku-rgpt/final_skill --n 1400 --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/test_eval_squad.py runs/squad-evals squad-direct-haiku \
      --n 1000 --concurrency 4 --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/test_eval_squad.py runs/squad-evals squad-seed-haiku \
      --skill work/squad/seed-skill --n 1000 --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/closedloop_auto.py work/loop-squad-haiku-rgpt --prompt "$SQ_P" $SQ_X \
      --rounds 4 --cands 5 --solver-base-url $PROXY --solver-model claude-haiku-4.5 $REFL
  $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-haiku-rgpt \
      --skill work/loop-squad-haiku-rgpt/final_skill --n 1000 --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/test_eval_math.py runs/math-evals math-direct-haiku \
      --skill runs/math-evals/direct-skill --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/test_eval_math.py runs/math-evals math-seed-haiku --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  $PY scripts/closedloop_auto.py work/loop-math-haiku-rgpt --prompt "$MA_P" $MA_X \
      --rounds 3 --cands 4 --solver-base-url $PROXY --solver-model claude-haiku-4.5 $REFL
  $PY scripts/test_eval_math.py runs/math-evals math-autoloop-haiku-rgpt \
      --skill work/loop-math-haiku-rgpt/final_skill --concurrency 4 \
      --llm-base-url $PROXY --llm-model claude-haiku-4.5
  ;;
esac
