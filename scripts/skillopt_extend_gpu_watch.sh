#!/bin/bash
# Waits for the reviewer-components campaign to release a GPU, then serves
# Qwen3-8B there and runs the three AIME SkillOpt runs (optimize, then test).
# If the SpreadsheetBench chain stopped because its shared 32B server vanished,
# serves Qwen3-32B on the other free GPU and resumes that chain.
# Usage: scripts/skillopt_extend_gpu_watch.sh <components-runner-pid>
set -u
cd "$(dirname "$0")/.."
OUT=runs/reviewer-skillopt-extend
PYX=/mnt/localssd/bni_autoskill_venv/bin/python
VLLM_PY=/mnt/localssd/autorm_bni_vllm_venv/bin/python
M8=/mnt/localssd/bni_models/Qwen3-8B-b968826
M32=/mnt/localssd/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137
COMPONENTS_PID=$1
log() { echo "[$(date -Is)] $*"; }
stopped() { [ -e "$OUT/STOP" ]; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1"; }
alive() { curl -sf -m 10 "$1/models" > /dev/null; }

free_gpu() {  # a GPU idle for 3 consecutive minutes, excluding $1
  local g n
  for g in 0 1; do
    [ "$g" = "${1:-}" ] && continue
    n=0
    while [ "$(gpu_used $g)" -lt 1500 ]; do
      n=$((n + 1)); [ $n -ge 4 ] && { echo $g; return 0; }
      sleep 60
    done
  done
  return 1
}

serve() {  # gpu port model name extra-args...
  local gpu=$1 port=$2 model=$3 name=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 setsid "$VLLM_PY" \
    -m vllm.entrypoints.openai.api_server --model "$model" --served-model-name "$name" \
    --host 127.0.0.1 --port "$port" --dtype bfloat16 --generation-config vllm \
    --no-enable-log-requests --disable-uvicorn-access-log "$@" >> "$OUT/server-$port.log" 2>&1 &
  echo $! > "$OUT/server-$port.pid"
  for _ in $(seq 120); do alive "http://127.0.0.1:$port/v1" && { log "server $name ready on gpu $gpu port $port"; return 0; }; sleep 10; done
  log "server $name failed to start"; return 1
}

SB_PID=""
sb_chain_running() { pgrep -f "optimize sb && for r in" > /dev/null || { [ -n "$SB_PID" ] && kill -0 "$SB_PID" 2> /dev/null; }; }
sb_done() { [ -e "$OUT/test-evals/sb/test_eval/sb-skillopt-32b-r3.json" ]; }

log "waiting for components runner $COMPONENTS_PID to exit"
while kill -0 "$COMPONENTS_PID" 2> /dev/null; do stopped && exit 0; sleep 60; done
log "components runner exited"
until GPU8=$(free_gpu); do stopped && exit 0; sleep 60; done
serve "$GPU8" 8101 "$M8" Qwen/Qwen3-8B --max-model-len 16384 --max-num-seqs 160 --gpu-memory-utilization 0.90 || exit 1

set -a; source configs/frontier.env; set +a
export AIME_SOLVER_URL=http://127.0.0.1:8101/v1 AIME_ROLLOUT_CONCURRENCY=48 AIME_TEST_CONCURRENCY=32
pids=()
for r in aime-r1 aime-r2 aime-r3; do
  ( "$PYX" -u scripts/reviewer_skillopt_extend.py optimize "$r" && "$PYX" -u scripts/reviewer_skillopt_extend.py test "$r" ) >> "$OUT/$r.log" 2>&1 &
  pids+=($!)
  log "launched $r (pid $!)"
done

GPU32=""
while :; do
  stopped && break
  running=0
  for p in "${pids[@]}"; do kill -0 "$p" 2> /dev/null && running=1; done
  if ! sb_done && ! sb_chain_running && ! alive http://127.0.0.1:8041/v1 && [ -z "$GPU32" ]; then
    if GPU32=$(free_gpu "$GPU8"); then
      serve "$GPU32" 8100 "$M32" Qwen/Qwen3-32B --max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization 0.92 || exit 1
      rm -f "$OUT/runs/sb/.optimize.lock"
      ( export SB_SOLVER_URL=http://127.0.0.1:8100/v1 SB_ROLLOUT_CONCURRENCY=6 SB_TEST_CONCURRENCY=6
        echo "=== resume on own 32B server $(date -Is) ==="
        "$PYX" -u scripts/reviewer_skillopt_extend.py optimize sb \
          && for k in 1 2 3; do "$PYX" -u scripts/reviewer_skillopt_extend.py test sb --rep "$k" || break; done
        "$PYX" -u scripts/reviewer_skillopt_extend.py report ) >> "$OUT/sb.log" 2>&1 &
      SB_PID=$!
      log "resumed SB chain on gpu $GPU32 (pid $SB_PID)"
    else
      GPU32=""
    fi
  fi
  # Leave once AIME is finished and SB is finished or halted for a reason needing manual review.
  [ $running -eq 0 ] && ! sb_chain_running && { sb_done || alive http://127.0.0.1:8041/v1 || [ -n "$GPU32" ]; } && break
  sleep 60
done
wait
"$PYX" -u scripts/reviewer_skillopt_extend.py report >> "$OUT/watch.log" 2>&1
for port in 8100 8101; do
  [ -e "$OUT/server-$port.pid" ] && kill "$(cat "$OUT/server-$port.pid")" 2> /dev/null
done
log "done"
