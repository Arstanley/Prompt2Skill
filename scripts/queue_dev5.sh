#!/bin/bash
# waits for dev4 searchqa arms to exit, then launches dev5 livemath arms (no GPU gap)
cd /sensei-fs-3/users/bni/autoskill
while pgrep -f "dev4_searchqa" > /dev/null; do sleep 300; done
for arm in graph gepa; do
  nohup .venv/bin/python -m prompt2skill.cli run -c configs/dev5_livemath_$arm.yaml --run-dir runs/dev5-livemath-$arm > runs/dev5-livemath-$arm.log 2>&1 &
  echo "$arm=$!"
done
for arm in skillopt t2s; do
  nohup .venv/bin/python -m prompt2skill.cli --llm-base-url http://127.0.0.1:8001/v1 run -c configs/dev5_livemath_$arm.yaml --run-dir runs/dev5-livemath-$arm > runs/dev5-livemath-$arm.log 2>&1 &
  echo "$arm=$!"
done > runs/dev5.pids
echo "DEV5 LIVEMATH ARMS LAUNCHED"
wait
