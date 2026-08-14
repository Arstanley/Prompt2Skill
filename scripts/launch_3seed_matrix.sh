#!/bin/bash
# 3-seed coverage for every main-table cell (direct/seed/system x 4 solvers
# x 4 benchmarks). Replicates use labels -r2/-r3 (evals) and -rep2/-rep3
# (loop workdirs). System-loop reps reuse each dataset's discovered
# spec+banks (data-agent artifacts) with fresh rounds — same configs as the
# committed cells. Long SB eval tail keeps GPUs under sustained load.
# Usage: launch_3seed_matrix.sh <G0|G1|P>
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
L32=http://127.0.0.1:8000/v1
L8=http://127.0.0.1:8001/v1

seed_wd() {  # seed_wd <new_wd> <src_wd>   (copy spec+banks, fresh rounds)
  $PY - "$1" "$2" <<'PYEOF'
import json, sys
from pathlib import Path
new, src = Path(sys.argv[1]), Path(sys.argv[2])
s = json.loads((src / "state.json").read_text())
new.mkdir(exist_ok=True)
st = {"round": 0, "spec": s["spec"], "banks": s["banks"],
      "skill": s["spec"]["seed_skill"], "train": [], "frozen_val": [],
      "accepted": [], "cursors": {}, "history": []}
(new / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1))
(new / "seed_skill").mkdir(exist_ok=True)
(new / "seed_skill/SKILL.md").write_text(
    "---\nname: skill\ndescription: seed\n---\n" + s["spec"]["seed_skill"])
PYEOF
}

case "$1" in
G0)  # ============ Qwen3-32B on GPU0 ============
  for r in r2 r3; do
    $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-direct-$r --n 1400 --concurrency 12
    $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-seed-$r --skill work/qa-seed-skill --n 1400 --concurrency 12
    $PY scripts/test_eval_squad.py runs/squad-evals squad-direct-$r --n 1000 --concurrency 8
    $PY scripts/test_eval_squad.py runs/squad-evals squad-seed-$r --skill work/squad/seed-skill --n 1000 --concurrency 8
    $PY scripts/test_eval_math.py runs/math-evals math-direct-$r --skill runs/math-evals/direct-skill --concurrency 8
  done
  for rep in rep2 rep3; do
    seed_wd work/loop-squad-32b-rgpt-$rep work/loop-squad-auto
    $PY scripts/closedloop_auto.py work/loop-squad-32b-rgpt-$rep --prompt "$SQ_P" $SQ_X \
        --rounds 5 --cands 5 --solver-base-url $L32 --solver-model Qwen/Qwen3-32B $REFL
    $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-32b-rgpt-${rep/rep/r} \
        --skill work/loop-squad-32b-rgpt-$rep/final_skill --n 1000 --concurrency 8
    seed_wd work/loop-math-rgpt-$rep work/loop-math-rgpt
    $PY scripts/closedloop_auto.py work/loop-math-rgpt-$rep --prompt "$MA_P" $MA_X \
        --rounds 4 --cands 5 --solver-base-url $L32 --solver-model Qwen/Qwen3-32B $REFL
    $PY scripts/test_eval_math.py runs/math-evals math-autoloop-rgpt-${rep/rep/r} \
        --skill work/loop-math-rgpt-$rep/final_skill --concurrency 8
  done
  export P2S_LLM_BASE_URL=$L32 P2S_LLM_MODEL=Qwen/Qwen3-32B P2S_EVAL_CONCURRENCY=5
  for r in r2 r3; do
    $PY scripts/test_eval_skill.py runs/sb-test-evals runs/sb-test-evals/direct-emptyskill sb-direct-$r 1
    $PY scripts/test_eval_skill.py runs/sb-test-evals work/loop-sb0/skills/fsel-seed sb-seed-$r 1
    $PY scripts/test_eval_skill.py runs/sb-test-evals work/loop-sb0/skills/fsel-draft sb-draft-$r 1
  done
  ;;
G1)  # ============ Qwen3-8B on GPU1 ============
  for r in r2 r3; do
    $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-qwen8b-direct-$r --n 1400 --concurrency 12 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-qwen8b-seed-$r --skill work/qa-seed-skill --n 1400 --concurrency 12 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    $PY scripts/test_eval_squad.py runs/squad-evals squad-direct-8b-$r --n 1000 --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    $PY scripts/test_eval_squad.py runs/squad-evals squad-seed-8b-$r --skill work/squad/seed-skill --n 1000 --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    $PY scripts/test_eval_math.py runs/math-evals math-direct-8b-$r --skill runs/math-evals/direct-skill --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    $PY scripts/test_eval_math.py runs/math-evals math-seed-8b-$r --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
  done
  for rep in rep2 rep3; do
    seed_wd work/loop-squad-8b-rgpt-$rep work/loop-squad-auto
    $PY scripts/closedloop_auto.py work/loop-squad-8b-rgpt-$rep --prompt "$SQ_P" $SQ_X \
        --rounds 5 --cands 5 --solver-base-url $L8 --solver-model Qwen/Qwen3-8B $REFL
    $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-8b-rgpt-${rep/rep/r} \
        --skill work/loop-squad-8b-rgpt-$rep/final_skill --n 1000 --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
    seed_wd work/loop-math-8b-rgpt-$rep work/loop-math-rgpt
    $PY scripts/closedloop_auto.py work/loop-math-8b-rgpt-$rep --prompt "$MA_P" $MA_X \
        --rounds 4 --cands 5 --solver-base-url $L8 --solver-model Qwen/Qwen3-8B $REFL
    $PY scripts/test_eval_math.py runs/math-evals math-autoloop-8b-rgpt-${rep/rep/r} \
        --skill work/loop-math-8b-rgpt-$rep/final_skill --concurrency 8 --llm-base-url $L8 --llm-model Qwen/Qwen3-8B
  done
  export P2S_LLM_BASE_URL=$L8 P2S_LLM_MODEL=Qwen/Qwen3-8B P2S_EVAL_CONCURRENCY=5
  for r in r2 r3; do
    $PY scripts/test_eval_skill.py runs/sb-test-evals runs/sb-test-evals/direct-emptyskill sb-direct-8b-$r 1
    $PY scripts/test_eval_skill.py runs/sb-test-evals work/loop-sb0/skills/fsel-seed sb-seed-8b-$r 1
    $PY scripts/test_eval_skill.py runs/sb-test-evals work/loop-sb0/skills/fsel-draft sb-draft-8b-$r 1
  done
  ;;
P)  # ============ proxy: haiku fully, then gpt-5.5 (serialized, conc 3) ============
  for M in claude-haiku-4.5 gpt-5.5; do
    if [ "$M" = "claude-haiku-4.5" ]; then TAG=haiku; QW=loop-qa-haiku-rgpt; else TAG=gpt55; QW=loop-qa-gpt55; fi
    for r in r2 r3; do
      $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$TAG-direct-$r --n 1400 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$TAG-seed-$r --skill work/qa-seed-skill --n 1400 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      $PY scripts/test_eval_squad.py runs/squad-evals squad-direct-$TAG-$r --n 1000 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      $PY scripts/test_eval_squad.py runs/squad-evals squad-seed-$TAG-$r --skill work/squad/seed-skill --n 1000 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      $PY scripts/test_eval_math.py runs/math-evals math-direct-$TAG-$r --skill runs/math-evals/direct-skill --concurrency 4 --llm-base-url $PROXY --llm-model $M
      $PY scripts/test_eval_math.py runs/math-evals math-seed-$TAG-$r --concurrency 4 --llm-base-url $PROXY --llm-model $M
    done
    for rep in rep2 rep3; do
      $PY scripts/closedloop_qa_v2.py work/loop-qa-$TAG-$rep --rounds 5 --cands 5 \
          --solver-base-url $PROXY --solver-model $M $REFL
      $PY scripts/test_eval_qa_qonly.py runs/qa-qonly-evals qonly-$TAG-rgpt-${rep/rep/r} \
          --skill work/loop-qa-$TAG-$rep/final_skill --n 1400 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      seed_wd work/loop-squad-$TAG-rgpt-$rep work/loop-squad-auto
      $PY scripts/closedloop_auto.py work/loop-squad-$TAG-rgpt-$rep --prompt "$SQ_P" $SQ_X \
          --rounds 4 --cands 5 --solver-base-url $PROXY --solver-model $M $REFL
      $PY scripts/test_eval_squad.py runs/squad-evals squad-autoloop-$TAG-rgpt-${rep/rep/r} \
          --skill work/loop-squad-$TAG-rgpt-$rep/final_skill --n 1000 --concurrency 3 --llm-base-url $PROXY --llm-model $M
      seed_wd work/loop-math-$TAG-rgpt-$rep work/loop-math-rgpt
      $PY scripts/closedloop_auto.py work/loop-math-$TAG-rgpt-$rep --prompt "$MA_P" $MA_X \
          --rounds 3 --cands 4 --solver-base-url $PROXY --solver-model $M $REFL
      $PY scripts/test_eval_math.py runs/math-evals math-autoloop-$TAG-rgpt-${rep/rep/r} \
          --skill work/loop-math-$TAG-rgpt-$rep/final_skill --concurrency 4 --llm-base-url $PROXY --llm-model $M
    done
  done
  ;;
esac
