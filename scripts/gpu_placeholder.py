"""GPU placeholder: keep idle GPUs busy, yield as soon as real work appears.

One child process per GPU runs bf16 matmuls while holding a resident buffer
(--hold-gb, or --hold-frac of total memory; default 4 GB so a vLLM launch with
--gpu-memory-utilization 0.9 still fits. Larger holds make such launches fail
their startup memory check before the placeholder can yield). Every few
seconds each child checks nvidia-smi for compute processes on its GPU other
than the placeholders; if any exist it frees its memory and sleeps until the
GPU is idle again. Stop: touch runs/gpu-placeholder/STOP (or kill the parent).

Usage: <serving-venv>/bin/python scripts/gpu_placeholder.py [--gpus 0,1,...] [--hours H] [--hold-gb G | --hold-frac F]
Note: launchers that require fully idle GPUs (e.g. acceptance_thresholds.py)
refuse to start while the placeholder is running; stop it first.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/gpu-placeholder"
CHECK_EVERY_S = 5
HOLD_GB = 4
N = 8192


def smi(query, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    out = subprocess.run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def pids_on(uuid):
    return {pid for pid, u in smi("pid,gpu_uuid", "apps") if u == uuid}


def child(index, uuid, deadline, hold_gb, hold_frac):
    import torch
    torch.cuda.set_device(0)  # CUDA_VISIBLE_DEVICES pins this child to one GPU
    if hold_frac > 0:
        hold_gb = hold_frac * torch.cuda.get_device_properties(0).total_memory / 2**30
    status = OUT / f"gpu{index}.json"
    hold = a = b = None
    own = set()
    busy_s = yield_s = 0.0
    while time.time() < deadline and not (OUT / "STOP").exists():
        if hold is None:
            hold = torch.empty(int(hold_gb * 2**30), dtype=torch.uint8, device="cuda")
            hold.fill_(1)  # touch the pages so the memory is really resident
            a = torch.randn(N, N, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(N, N, dtype=torch.bfloat16, device="cuda")
            torch.cuda.synchronize()
            time.sleep(1)
            # Container PID namespaces can hide our own PID; whatever is on the
            # GPU right after we allocate (it was idle when we started) is us.
            own = pids_on(uuid)
        others = pids_on(uuid) - own
        if others:
            del hold, a, b
            hold = a = b = None
            torch.cuda.empty_cache()
            state = {"gpu": index, "state": "yielded", "others": sorted(others), "at": time.time()}
            status.write_text(json.dumps(state))
            while pids_on(uuid) - own and not (OUT / "STOP").exists() and time.time() < deadline:
                time.sleep(30)
                yield_s += 30
            continue
        t0 = time.time()
        while time.time() - t0 < CHECK_EVERY_S:
            for _ in range(20):
                a = (a @ b) * 1e-2
            torch.cuda.synchronize()
        busy_s += time.time() - t0
        status.write_text(json.dumps({"gpu": index, "state": "busy", "busy_s": round(busy_s),
                                      "yielded_s": round(yield_s), "at": time.time()}))
    status.write_text(json.dumps({"gpu": index, "state": "stopped", "at": time.time()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus", default="")
    ap.add_argument("--hours", type=float, default=0, help="0 = run until STOP")
    ap.add_argument("--hold-gb", type=float, default=HOLD_GB, help="resident memory per GPU in GB")
    ap.add_argument("--hold-frac", type=float, default=0, help="resident memory as a fraction of GPU memory (overrides --hold-gb)")
    ap.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        idx, uuid, deadline = args.child
        child(int(idx), uuid, float(deadline), args.hold_gb, args.hold_frac)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STOP").unlink(missing_ok=True)
    gpus = smi("index,uuid")
    wanted = {g for g in args.gpus.split(",") if g} or {g[0] for g in gpus}
    deadline = time.time() + args.hours * 3600 if args.hours else float("inf")
    procs = []
    for idx, uuid in gpus:
        if idx not in wanted:
            continue
        if pids_on(uuid):
            print(f"GPU {idx} is in use; not placing a placeholder there", flush=True)
            continue
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": idx}
        procs.append(subprocess.Popen([sys.executable, __file__, "--child", idx, uuid, str(deadline),
                                      "--hold-gb", str(args.hold_gb), "--hold-frac", str(args.hold_frac)], env=env))
    (OUT / "process.json").write_text(json.dumps({"parent": os.getpid(), "children": [p.pid for p in procs],
                                                  "started": time.time(), "deadline": deadline}))
    print(f"placeholder running on {len(procs)} GPU(s); touch {OUT / 'STOP'} to stop", flush=True)

    def stop(*_):
        (OUT / "STOP").touch()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for p in procs:
        p.wait()


if __name__ == "__main__":
    main()
