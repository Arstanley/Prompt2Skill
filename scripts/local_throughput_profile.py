"""Bounded local inference profiling, separate from scientific evaluations.

Uses vLLM's synthetic traffic to measure batching, context-length, throughput,
and latency. No proxy calls, model training, or paper-score changes.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prompt2skill.baselines.domain_skills import bind_config, write_json
from scripts.model_extension import Campaign, CONFIG, SERVE_PYTHON, cached_snapshot, ensure_experiments_enabled, gpu_memory_used
from scripts.gpu_work_monitor import sample_gpus
from scripts.monitor_domain_baselines import active_process

OUT = ROOT / "runs/local-throughput-profile"
SCOPE = "local-throughput-profile-v1"
ASSIGN = {0: ("gemma412b", "gemma4e4b"), 1: ("gemma431b", "qwen8b")}
LIMIT_SECONDS = 6 * 3600


def models():
    cfg = json.loads(CONFIG.read_text())
    result = {m["solver"]: m for m in cfg["models"]}
    result["qwen8b"] = {"solver": "qwen8b", "name": "Qwen3-8B", "model": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
    return result


def cases():
    return [{"concurrency": c, "input_tokens": i, "output_tokens": o, "requests": 256}
            for o in (256, 2048) for i in (512, 4096) for c in (4, 16, 32)]


def command(model, snapshot, port, case, destination):
    return [str(SERVE_PYTHON), "-m", "vllm.entrypoints.cli.main", "bench", "serve",
        "--backend", "openai", "--base-url", f"http://127.0.0.1:{port}",
        "--model", model["model"], "--tokenizer", str(snapshot), "--dataset-name", "random",
        "--random-input-len", str(case["input_tokens"]), "--random-output-len", str(case["output_tokens"]),
        "--random-range-ratio", "0", "--num-prompts", str(case["requests"]),
        "--max-concurrency", str(case["concurrency"]), "--request-rate", "inf", "--ignore-eos",
        "--seed", "0", "--save-result", "--result-dir", str(destination.parent),
        "--result-filename", destination.name]


def worker(gpu):
    out = OUT / f"gpu{gpu}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_experiments_enabled(SCOPE)
        deadline = time.monotonic() + LIMIT_SECONDS
        for name in ("current-child.json", "server-process.json"):
            path = out / name
            if path.exists() and active_process(json.loads(path.read_text())):
                raise RuntimeError("Previous profiling process is still live")
        cfg = copy.deepcopy(json.loads(CONFIG.read_text()))
        cfg["serving"].update(gpu=gpu, port=8020 + gpu)
        campaign = Campaign(cfg, out, execution_scope=SCOPE)
        completed = 0
        try:
            for solver in ASSIGN[gpu]:
                model = models()[solver]
                roots = [ROOT / "runs/model-extension-single-text/gpu0", ROOT / "runs/model-extension",
                         ROOT / "runs/optional-examples"]
                cache_root = next((p for p in roots if cached_snapshot(model, p / "model-cache")), None)
                if cache_root is None:
                    raise RuntimeError(f"Pinned local checkpoint unavailable: {solver}")
                campaign.result_out = cache_root
                snapshot = cached_snapshot(model, cache_root / "model-cache")
                cfg["serving"].pop("chat_template", None)
                if solver == "qwen8b":
                    cfg["serving"]["chat_template"] = "configs/qwen3_nothink.jinja"
                while gpu_memory_used(gpu) > 1500:
                    campaign.status("waiting_for_gpu", gpu=gpu)
                    time.sleep(15)
                    ensure_experiments_enabled(SCOPE)
                    if time.monotonic() >= deadline:
                        campaign.status("time_limit", completed=completed)
                        return
                campaign.status("starting_model", solver=solver, gpu=gpu)
                campaign.start_server(model)
                for case in cases():
                    ensure_experiments_enabled(SCOPE)
                    if time.monotonic() >= deadline:
                        campaign.status("time_limit", completed=completed)
                        return
                    label = f"{solver}-i{case['input_tokens']}-o{case['output_tokens']}-c{case['concurrency']}-fixed"
                    dest = out / "results" / f"{label}.json"
                    dest.parent.mkdir(exist_ok=True)
                    if dest.exists() and json.loads(dest.read_text()).get("completed") == case["requests"]:
                        completed += 1
                        continue
                    cmd = command(model, snapshot, cfg["serving"]["port"], case, dest)
                    bind_config(dest.with_suffix(".config.json"), {"model": model, "case": case,
                        "command": cmd, "scientific_evaluation": False, "traffic": "synthetic"})
                    campaign.status("profiling", solver=solver, gpu=gpu, case=case, completed=completed)
                    with (out / f"{label}.log").open("a") as log:
                        child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                    write_json(out / "current-child.json", {"pid": child.pid, "command": cmd})
                    try:
                        code = child.wait(timeout=max(1, deadline-time.monotonic()))
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGTERM)
                        child.wait(timeout=30)
                        campaign.status("time_limit", completed=completed)
                        return
                    if code or not dest.exists() or json.loads(dest.read_text()).get("completed") != case["requests"]:
                        raise RuntimeError(f"Profile incomplete: {label}; see log")
                    completed += 1
                campaign.stop_server()
            campaign.status("complete", completed=completed, expected=24)
        except Exception as exc:
            campaign.status("failed", error=str(exc), completed=completed)
            raise
        finally:
            campaign.stop_server()


def supervise():
    OUT.mkdir(parents=True, exist_ok=True)
    ensure_experiments_enabled(SCOPE)
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_config(OUT / "plan.json", {"scope": SCOPE, "assignments": {str(k):list(v) for k,v in ASSIGN.items()},
            "cases": cases(), "max_seconds_per_gpu": LIMIT_SECONDS, "paid_api_calls": 0,
            "purpose": "Measure latency and throughput across batching/context settings; synthetic traffic, not paper evaluations."})
        workers = []
        for gpu in ASSIGN:
            out = OUT / f"gpu{gpu}"
            out.mkdir(exist_ok=True)
            cmd = [sys.executable, "-u", "scripts/local_throughput_profile.py", "--gpu", str(gpu)]
            with (out / "queue.log").open("a") as log:
                p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            write_json(out / "queue-process.json", {"pid": p.pid, "command": cmd})
            workers.append(p)
        while True:
            live = any(p.poll() is None for p in workers)
            states = {str(g): json.loads((OUT / f"gpu{g}/status.json").read_text())
                      if (OUT / f"gpu{g}/status.json").exists() else {"status": "starting"} for g in ASSIGN}
            sample = {"time": time.time(), "gpus": sample_gpus()}
            with (OUT / "utilization.jsonl").open("a") as f:
                f.write(json.dumps(sample) + "\n")
            write_json(OUT / "status.json", {"status": "running" if live else "needs_next_work",
                "workers": states, **sample, "next_research_batch": "awaiting user choice or Llama checkpoint access"})
            if not live:
                return
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    worker(args.gpu) if args.gpu is not None else supervise()
