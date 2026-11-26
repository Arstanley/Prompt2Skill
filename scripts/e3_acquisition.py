"""E3: P2S's own data acquisition on real human-labeled tasks that come with
only a few demonstrations and no matching labeled training set.

For each task: Direct (the user's request + demos as the system prompt, i.e.
the "prompt" candidate of P2S final selection) and the main-table P2S
pipeline (closedloop_auto.py: spec -> dataset discovery -> retrieval or, if
no usable bank, synthesis -> 5 rounds x 5 candidates, GPT-5.5 reflector,
Qwen3-8B solver). Every acquisition decision is logged by the loop.

Resume-safe; one Qwen3-8B vLLM server is started on the first GPU that
becomes free and stopped at exit. Respects runs/EXPERIMENTS_STOPPED.json
(scope e3-acquisition-v1). Launch through scripts/launch_e3_acquisition.sh
so the frontier credentials are in the environment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/e3-acquisition"
SCOPE = "e3-acquisition-v1"
PY = str(ROOT / ".venv/bin/python")
SERVE_PY = "/mnt/localssd/reviewer-skillopt-aime-20261109/serve_venv/bin/python"
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SNAPSHOT = Path("/mnt/localssd/e3-acquisition") / f"qwen3-8b-{REVISION}"
PORT = 8051
URL = f"http://127.0.0.1:{PORT}/v1"
ROUNDS, CANDS = 5, 5
FREE_MIB = 4000
P2M_BLOCK = "conala,scattershot,timebank,tempeval,temporal,timex"
LB_BLOCK = "legalbench,legal-bench,legal_bench,nguha,refugee-law-lab,a2aj"
TASKS = [
    {"name": "temporal", "block": P2M_BLOCK,
     "eval": ["scripts/test_eval_temporal.py"]},
    {"name": "mconala", "block": P2M_BLOCK,
     "eval": ["scripts/test_eval_mconala.py"]},
    {"name": "canada_tax_court_outcomes", "block": LB_BLOCK,
     "eval": ["scripts/test_eval_legalbench.py", "--task", "canada_tax_court_outcomes"]},
    {"name": "function_of_decision_section", "block": LB_BLOCK,
     "eval": ["scripts/test_eval_legalbench.py", "--task", "function_of_decision_section"]},
    {"name": "definition_extraction", "block": LB_BLOCK,
     "eval": ["scripts/test_eval_legalbench.py", "--task", "definition_extraction"]},
]
CODE = ["scripts/closedloop_auto.py", "scripts/closedloop_qa_v2.py",
        "prompt2skill/agents/tools.py", "prompt2skill/agents/text_setup.py",
        "prompt2skill/llm_bridge.py", "prompt2skill/seed_initialization.py",
        "scripts/test_eval_temporal.py", "scripts/test_eval_mconala.py",
        "scripts/test_eval_legalbench.py", "scripts/e3_acquisition.py",
        "data/e3/manifest.json"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(**kv) -> None:
    path = OUT / "status.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur.update(kv, updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    path.write_text(json.dumps(cur, indent=1))


def allowed() -> bool:
    ctl = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if not ctl.exists():
        return True
    try:
        return SCOPE in json.loads(ctl.read_text()).get("allowed_campaigns", [])
    except (OSError, json.JSONDecodeError):
        return False


def check() -> None:
    if not allowed() or (OUT / "STOP").exists():
        status(phase="stopped_by_user")
        raise SystemExit("stopped by control file")


def free_gpu() -> int | None:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=30).strip().splitlines()
    for row in rows:
        idx, used = (int(x) for x in row.split(","))
        if used < FREE_MIB:
            return idx
    return None


def healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/models", timeout=5) as r:
            return MODEL in r.read().decode()
    except Exception:
        return False


def start_server() -> subprocess.Popen | None:
    if healthy():
        return None
    while True:
        check()
        gpu = free_gpu()
        if gpu is not None:
            break
        status(phase="waiting_for_gpu")
        time.sleep(60)
    cmd = [SERVE_PY, "-m", "vllm.entrypoints.openai.api_server", "--model", str(SNAPSHOT),
           "--served-model-name", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
           "--dtype", "bfloat16", "--max-model-len", "32768", "--max-num-seqs", "32",
           "--gpu-memory-utilization", "0.85", "--generation-config", "vllm",
           "--chat-template", str(ROOT / "configs/qwen3_nothink.jinja")]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(OUT / "vllm.log", "a")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    status(phase="starting_model", gpu=gpu, server_pid=proc.pid, server_cmd=cmd)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited during startup; see vllm.log")
        if healthy():
            return proc
        time.sleep(10)
    raise RuntimeError("vLLM did not become healthy in 20 minutes")


def run(cmd: list[str], log: Path) -> None:
    check()
    with open(log, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd[:3])}; see {log}")


def task_dir(name: str) -> Path:
    d = OUT / name
    (d / "eval").mkdir(parents=True, exist_ok=True)
    return d


def do_task(t: dict) -> None:
    name, d = t["name"], task_dir(t["name"])
    prompt = (ROOT / f"data/e3/{name}-prompt.txt").read_text().strip()
    direct = d / "direct-skill"
    direct.mkdir(exist_ok=True)
    # Identical to closedloop_auto.finalize()'s "prompt" candidate.
    (direct / "SKILL.md").write_text(
        "---\nname: direct\ndescription: user request as system prompt\n---\n"
        + prompt + " Put the final answer inside <answer></answer> tags.", encoding="utf-8")
    common = ["--concurrency", "24", "--llm-base-url", URL, "--llm-model", MODEL]
    if not (d / "eval/direct.json").exists():
        status(phase="direct_eval", task=name)
        run([PY, "-u", *t["eval"], str(d / "eval"), "direct", "--skill", str(direct), *common],
            d / "eval.log")
    if not (d / "loop/final_skill/SKILL.md").exists():
        status(phase="p2s_loop", task=name)
        refl = os.environ["P2S_AGENT_BASE_URL"]
        run([PY, "-u", "scripts/closedloop_auto.py", str(d / "loop"), "--prompt", prompt,
             "--exclude-datasets", t["block"],
             "--exclude-questions", str(ROOT / f"data/e3/{name}-exclude.json"),
             "--rounds", str(ROUNDS), "--cands", str(CANDS),
             "--solver-base-url", URL, "--solver-model", MODEL,
             "--reflector-base-url", refl, "--reflector-model", "gpt-5.5"],
            d / "loop.log")
    if not (d / "eval/p2s.json").exists():
        status(phase="p2s_eval", task=name)
        run([PY, "-u", *t["eval"], str(d / "eval"), "p2s", "--skill",
             str(d / "loop/final_skill"), *common], d / "eval.log")
    done = json.loads((OUT / "status.json").read_text()).get("completed_tasks", [])
    status(completed_tasks=sorted(set(done) | {name}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.json"
    if not manifest.exists():
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
        manifest.write_text(json.dumps({
            "scope": SCOPE, "solver": MODEL, "solver_revision": REVISION,
            "reflector": "gpt-5.5", "rounds": ROUNDS, "cands": CANDS,
            "tasks": TASKS, "git_head": head,
            "code_sha256": {c: sha(ROOT / c) for c in CODE},
            "note": "Working tree may differ from git_head; code_sha256 is authoritative."},
            indent=1))
    check()
    server = start_server()

    def stop(*_):
        if server and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
        sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    try:
        for t in TASKS:
            try:
                do_task(t)
            except RuntimeError as e:
                status(**{f"error_{t['name']}": str(e)})
                print(f"[e3] {t['name']} failed: {e}", flush=True)
        run([PY, "-u", "scripts/e3_report.py"], OUT / "report.log")
        status(phase="complete")
    finally:
        if server and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
        status(server_stopped=True)


if __name__ == "__main__":
    main()
