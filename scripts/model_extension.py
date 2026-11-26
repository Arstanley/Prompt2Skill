"""Queue the five requested local solvers after the current baseline round.

No model server or evaluation starts before the full prerequisite gate passes.
Secrets are inherited from the launch environment and never written to disk.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import (  # noqa: E402
    BENCHMARKS, RUNS, SOLVERS, bind_config, completed_score, digest,
    json_digest, prepare_skill, result_path, validated_score, write_json,
)
from scripts.domain_skill_baselines import (  # noqa: E402
    command_for, expected_n, finalize_spreadsheet_result, local_endpoint, preflight, spreadsheet_split,
)
from scripts.monitor_domain_baselines import active_process  # noqa: E402
from scripts.proxy_budget_guard import proxy_reader  # noqa: E402

CONFIG = ROOT / "configs/model_extension.json"
OUT = ROOT / "runs/model-extension"
EVAL_PYTHON = ROOT / ".venv/bin/python"
SERVE_PYTHON = Path("/mnt/localssd/bni-venv-serve/bin/python")
HUB_CACHE = Path("/mnt/localssd/.cache/huggingface/hub")


class BudgetPause(RuntimeError):
    pass


def ensure_experiments_enabled(scope: str | None = None) -> None:
    stop = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if stop.exists():
        allowed = json.loads(stop.read_text()).get("allowed_campaigns", [])
        if scope is not None and scope in allowed:
            return
        raise SystemExit("Experiments were stopped by the user; restart is disabled.")


def prerequisites(progress: dict, records: list[dict]) -> tuple[bool, str]:
    # Do not mistake exited/failed workers for a completed experimental round.
    if progress.get("expected") != 96 or progress.get("completed") != 96:
        return False, f"current round: {progress.get('completed', 0)}/96 validated"
    if any(active_process(record) for record in records):
        return False, "current round still has live workers"
    return True, "current round complete"


def cached_snapshot(model: dict, cache: Path = HUB_CACHE) -> Path | None:
    path = cache / ("models--" + model["model"].replace("/", "--")) / "snapshots" / model["revision"]
    if not all((path / name).is_file() for name in ("config.json", "tokenizer_config.json", "tokenizer.json")):
        return None
    index = path / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not all((path / name).is_file() and (path / name).stat().st_size > 0 for name in weights):
        return None
    return path


def scheduled_models(cfg: dict, out: Path) -> list[dict]:
    """A runtime schedule may reorder the frozen models, never add/drop them."""
    models = {m["solver"]: m for m in cfg["models"]}
    path = out / "schedule.json"
    order = json.loads(path.read_text()).get("model_order", list(models)) if path.exists() else list(models)
    if len(order) != len(models) or set(order) != set(models):
        raise ValueError("Model schedule must be a permutation of the frozen campaign")
    return [models[name] for name in order]


def model_complete(cfg: dict, model: dict, out: Path) -> bool:
    return all(completed_score(result_path(benchmark, model["solver"], condition, rep, out)) is not None
               for condition in cfg["conditions"] for rep in range(1, cfg["repeats"] + 1)
               for benchmark in cfg["benchmarks"])


def server_command(model: dict, source: Path, cfg: dict) -> list[str]:
    serving = cfg["serving"]
    command = [str(SERVE_PYTHON), "-m", "vllm.entrypoints.openai.api_server",
               "--model", str(source), "--served-model-name", model["model"],
               "--host", "127.0.0.1", "--port", str(serving["port"]),
               "--dtype", serving["dtype"], "--max-model-len", str(serving["max_model_len"]),
               "--max-num-seqs", str(serving["max_num_seqs"]),
               "--gpu-memory-utilization", str(serving["gpu_memory_utilization"]),
               "--generation-config", "vllm"]
    if model["model"].startswith("google/gemma-4-"):
        command += ["--language-model-only"]
    if serving.get("chat_template"):
        command += ["--chat-template", str(ROOT / serving["chat_template"])]
    return command


def check_budget(read_spend, ceiling: float) -> float:
    try:
        spend = read_spend()
    except Exception:
        raise BudgetPause("proxy budget lookup failed") from None
    if spend >= ceiling:
        raise BudgetPause(f"proxy spend ${spend:.2f} reached ${ceiling:.2f} ceiling")
    return spend


def gpu_memory_used(gpu: int) -> int:
    usage = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    return int(usage.splitlines()[gpu])


def wait_for_gpu(campaign, retire: dict) -> None:
    """Hand off GPU memory without abandoning a slow server shutdown.

    A retired frontend may finish CPU cleanup after its GPU engine is gone.
    The new server uses a different port; GPU availability is the relevant gate.
    Only the specifically recorded previous frontend receives a signal.
    """
    if active_process(retire):
        os.kill(retire["pid"], signal.SIGTERM)
    previous = None
    while True:
        used = gpu_memory_used(campaign.cfg["serving"]["gpu"])
        if used <= 1500:
            return
        reason = "waiting for previous server cleanup or other GPU work"
        if reason != previous:
            campaign.status("waiting_for_gpu", reason=reason, memory_used_mib=used)
            previous = reason
        time.sleep(10)


def freeze_skill(source: Path, target: Path) -> Path:
    raw = (source / "SKILL.md").read_bytes()
    bind_config(target / "source.json", {"source": str(source), "sha256": digest(raw)})
    path = target / "SKILL.md"
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Frozen artifact changed: {path}")
    path.write_bytes(raw)
    return target


def seed_loop(target: Path, source: Path) -> None:
    if (target / "state.json").exists():
        return
    old = json.loads((source / "state.json").read_text())
    seed = old["spec"]["seed_skill"]
    # Reuse only prompt-derived spec and discovered banks, never an accepted
    # skill, train/validation outcomes, or optimization history from another model.
    write_json(target / "state.json", {
        "round": 0, "spec": old["spec"], "banks": old["banks"], "skill": seed,
        "train": [], "frozen_val": [], "accepted": [], "cursors": {}, "history": [],
    })
    (target / "seed_skill").mkdir(exist_ok=True)
    (target / "seed_skill/SKILL.md").write_text("---\nname: skill\ndescription: seed\n---\n" + seed)


class Campaign:
    def __init__(self, cfg: dict, out: Path = OUT, result_out: Path | None = None,
                 execution_scope: str | None = None):
        self.cfg, self.out = cfg, out
        self.execution_scope = execution_scope
        self.result_out = result_out if result_out is not None else out
        endpoint_env = cfg["serving"].get("base_url_env")
        self.base = (os.environ[endpoint_env].rstrip("/") if endpoint_env
                     else f"http://127.0.0.1:{cfg['serving']['port']}/v1")
        self.server = None
        self.read_spend = None
        self.paused = False
        for model in cfg["models"]:
            SOLVERS[model["solver"]] = model["name"], model["model"], self.base

    def status(self, status: str, **fields) -> None:
        row = {"status": status, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
        write_json(self.out / "status.json", row)
        print(json.dumps(row), flush=True)

    def run_command(self, command: list[str], label: str, env: dict | None = None,
                    billed: bool = False) -> None:
        ensure_experiments_enabled(self.execution_scope)
        if billed:
            if self.read_spend is None:
                try:
                    self.read_spend = proxy_reader()
                except ValueError:
                    raise BudgetPause("proxy credential is not configured") from None
            check_budget(self.read_spend, self.cfg["proxy_ceiling_usd"])
        logs = self.out / "logs"
        logs.mkdir(exist_ok=True)
        with (logs / f"{label}.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            write_json(self.out / "current-child.json", {"pid": child.pid, "command": command, "billed": billed})
            while child.poll() is None:
                time.sleep(5)
                if billed and child.poll() is None:
                    try:
                        spend = check_budget(self.read_spend, self.cfg["proxy_ceiling_usd"])
                        write_json(self.out / "proxy-budget.json", {"spend_usd": spend, "ceiling_usd": self.cfg["proxy_ceiling_usd"]})
                    except BudgetPause:
                        # Own newly created process group only; retain partial
                        # state and leave the server alive for its paused client.
                        os.killpg(child.pid, signal.SIGSTOP)
                        self.paused = True
                        raise
            if child.returncode:
                raise RuntimeError(f"{label} exited {child.returncode}; see its log")

    def stop_server(self) -> None:
        if self.server is not None and self.server.poll() is None and not self.paused:
            os.killpg(self.server.pid, signal.SIGTERM)
            try:
                self.server.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.server.pid, signal.SIGKILL)
                self.server.wait()
        self.server = None

    def start_server(self, model: dict) -> None:
        ensure_experiments_enabled(self.execution_scope)
        snapshot = cached_snapshot(model)
        if snapshot is None:
            snapshot = cached_snapshot(model, self.out / "model-cache")
        if snapshot is None and self.result_out != self.out:
            snapshot = cached_snapshot(model, self.result_out / "model-cache")
        if snapshot is None:
            # Download only standard checkpoint files, at the frozen revision.
            # Hugging Face enforces repository access; there are no mirror fallbacks.
            cache = self.out / "model-cache"
            code = ("from huggingface_hub import snapshot_download; "
                    "snapshot_download(repo_id=" + repr(model["model"]) +
                    ", revision=" + repr(model["revision"]) + ", cache_dir=" + repr(str(cache)) +
                    ", allow_patterns=['*.json','*.jinja','*.safetensors'])")
            self.run_command([str(SERVE_PYTHON), "-c", code], model["solver"] + "-download")
            snapshot = cached_snapshot(model, cache)
        if snapshot is None:
            raise RuntimeError("model checkpoint is incomplete")
        command = server_command(model, snapshot, self.cfg)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.cfg["serving"]["gpu"])}
        with (self.out / f"{model['solver']}-server.log").open("a") as log:
            self.server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
        write_json(self.out / "server-process.json", {"pid": self.server.pid, "command": command})
        for _ in range(180):
            if self.server.poll() is not None:
                raise RuntimeError("model server exited; see its log")
            try:
                preflight(self.base, model["model"])
                # Synthetic transport/template check only; no benchmark data.
                body = {"model": model["model"], "messages": [{"role": "system", "content": "Reply briefly."},
                        {"role": "user", "content": "What is two plus two?"}], "max_tokens": 32,
                        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=90) as response:
                    answer = json.load(response)
                if not answer["choices"][0]["message"].get("content"):
                    raise RuntimeError("empty model response in template check")
                write_json(self.out / f"{model['solver']}-smoke.json", {"model": model, "request": body, "response": answer})
                return
            except (OSError, RuntimeError):
                time.sleep(10)
        raise RuntimeError("model server/template check timed out")

    def p2s_skill(self, model: dict, benchmark: str, rep: int) -> Path:
        spec = self.cfg["p2s"][benchmark]
        if "selected_artifact" in spec:
            return freeze_skill(ROOT / spec["selected_artifact"], self.out / "skills/p2s/spreadsheet")
        work = self.out / "loops" / model["solver"] / benchmark / f"r{rep}"
        if not (work / "loop.complete.json").exists():
            if "seed_from" in spec:
                seed_loop(work, ROOT / spec["seed_from"])
            proxy = os.environ.get("P2S_AGENT_BASE_URL") or os.environ.get("P2S_DATA_AGENT_BASE_URL")
            if not proxy:
                raise BudgetPause("reflector endpoint not configured")
            command = [str(EVAL_PYTHON), "-u", str(ROOT / "scripts" / spec["script"]), str(work),
                       "--rounds", str(spec["rounds"]), "--cands", str(spec["cands"]),
                       "--solver-base-url", self.base, "--solver-model", model["model"],
                       "--reflector-base-url", proxy, "--reflector-model", self.cfg["reflector_model"]]
            if spec.get("diagnose_mode"):
                command.append("--diagnose-mode")
            if spec.get("initial_seed"):
                command += ["--seed-skill", str(ROOT / spec["initial_seed"])]
            for option in ("prompt", "exclude_datasets", "exclude_questions"):
                if option in spec:
                    command += ["--" + option.replace("_", "-"), spec[option]]
            bind_config(work / "optimization.config.json", {
                "model": model, "recipe": spec, "command": command,
                "campaign_sha256": json_digest(self.cfg),
                "optimizer_sha256": digest((ROOT / "scripts" / spec["script"]).read_bytes()),
            })
            env = {**os.environ, "P2S_AGENT_MODEL": self.cfg["reflector_model"],
                   "P2S_DATA_AGENT_MODEL": self.cfg["reflector_model"], "P2S_LOCAL_CONC": "16"}
            self.run_command(command, f"{model['solver']}-{benchmark}-p2s-r{rep}", env, billed=True)
            raw = (work / "final_skill/SKILL.md").read_bytes()
            write_json(work / "loop.complete.json", {"skill_sha256": digest(raw), "command": command})
        receipt = json.loads((work / "loop.complete.json").read_text())
        if digest((work / "final_skill/SKILL.md").read_bytes()) != receipt["skill_sha256"]:
            raise ValueError("P2S skill differs from its completed optimization")
        return work / "final_skill"

    def evaluate(self, model: dict, benchmark: str, condition: str, rep: int) -> None:
        result = result_path(benchmark, model["solver"], condition, rep, self.result_out)
        result.parent.mkdir(parents=True, exist_ok=True)
        with result.with_suffix(".runner.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if completed_score(result) is not None:
                return
            skill = None
            if condition in {"off-the-shelf", "llm-generated"}:
                skill = prepare_skill(condition, BENCHMARKS[benchmark]["domain"])
            elif condition == "p2s":
                skill = self.p2s_skill(model, benchmark, rep)
            elif benchmark in {"aime", "spreadsheet"}:
                source = ROOT / ("runs/math-evals/direct-skill" if benchmark == "aime" else "runs/sb-test-evals/direct-emptyskill")
                skill = freeze_skill(source, self.out / "skills/direct" / benchmark)
            concurrency = self.cfg["spreadsheet_concurrency" if benchmark == "spreadsheet" else "text_concurrency"]
            command, env = command_for(benchmark, model["solver"], skill or Path("unused"), result, self.base, concurrency)
            command[0] = str(EVAL_PYTHON)
            if skill is None:
                index = command.index("--skill")
                del command[index:index + 2]
            conf = {"model": model, "benchmark": benchmark, "condition": condition, "replicate": rep,
                    "expected_n": expected_n(benchmark), "command": command, "serving": self.cfg["serving"],
                    "concurrency": concurrency, "campaign_sha256": json_digest(self.cfg),
                    "skill_sha256": digest((skill / "SKILL.md").read_bytes()) if skill else None,
                    "evaluator_sha256": digest((ROOT / "scripts" / BENCHMARKS[benchmark]["script"]).read_bytes())}
            if result.exists() and not result.with_suffix(".config.json").exists():
                raise ValueError("Unbound pre-existing summary")
            bind_config(result.with_suffix(".config.json"), conf)
            if benchmark == "spreadsheet":
                bind_config(result.parent / "agentic/split.json", spreadsheet_split())
            self.status("running", model=model["model"], benchmark=benchmark, condition=condition, replicate=rep)
            self.run_command(command, f"{benchmark}-{result.stem}", env,
                             billed=not local_endpoint(self.base))
            if benchmark == "spreadsheet":
                finalize_spreadsheet_result(result)
            else:
                validated_score(result, conf["expected_n"])
                write_json(result.with_suffix(".complete.json"), {
                    "summary_sha256": digest(result.read_bytes()), "config_sha256": json_digest(conf)})

    def update_table(self) -> None:
        from scripts.make_main_table import render, table_rows
        rows = []
        names = {"direct": "Direct", "off-the-shelf": "Off-the-shelf", "llm-generated": "LLM-generated", "p2s": r"\methodshort"}
        completed = 0
        for model in self.cfg["models"]:
            for condition in self.cfg["conditions"]:
                cells = []
                for benchmark in self.cfg["benchmarks"]:
                    scores = [completed_score(result_path(benchmark, model["solver"], condition, rep, self.out))
                              for rep in range(1, self.cfg["repeats"] + 1)]
                    values = [s for s in scores if s is not None]
                    completed += len(values)
                    cells.append(values)
                rows.append((model["name"], names[condition], cells))
        write_json(self.out / "progress.json", {"completed": completed, "expected": 240})
        (self.out / "table.md").write_text(render(rows, markdown=True))
        if completed:
            all_rows = table_rows() + rows
            for suffix in ("md", "tex"):
                (ROOT / "paper" / f"main_table.{suffix}").write_text(render(all_rows, markdown=suffix == "md"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Wait for this round, then execute the extension")
    args = parser.parse_args()
    if args.watch:
        ensure_experiments_enabled()
    cfg = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_config(OUT / "campaign.json", cfg)
        campaign = Campaign(cfg)
        campaign.update_table()
        if not args.watch:
            campaign.status("prepared", models=[m["model"] for m in cfg["models"]], expected_evaluations=240)
            return
        # An earlier budget pause leaves a live child and server. Starting a
        # second supervisor would duplicate work and remove its budget guard.
        child_record = OUT / "current-child.json"
        if child_record.exists() and active_process(json.loads(child_record.read_text())):
            campaign.status("blocked", reason="previous child still exists; resume or stop it before restarting the queue")
            return
        previous = None
        while True:
            progress = json.loads((RUNS / "progress.json").read_text())
            records = [json.loads(p.read_text()) for p in RUNS.glob("*-process.json")]
            records = [r for r in records if "scripts/domain_skill_baselines.py" in r.get("command", [])]
            ready, reason = prerequisites(progress, records)
            if ready:
                break
            if reason != previous:
                campaign.status("waiting_for_current_round", reason=reason)
                previous = reason
            time.sleep(30)
        # Only retire the exact previous Qwen8B server recorded at queue setup.
        retire = json.loads((OUT / "prior-server.json").read_text())
        wait_for_gpu(campaign, retire)
        errors = []
        try:
            for model in scheduled_models(cfg, OUT):
                if model_complete(cfg, model, OUT):
                    continue
                campaign.status("starting_model", model=model["model"])
                campaign.start_server(model)
                # Obtain fixed-baseline coverage before paid P2S optimization.
                for condition in cfg["conditions"]:
                    for rep in range(1, cfg["repeats"] + 1):
                        for benchmark in cfg["benchmarks"]:
                            try:
                                campaign.evaluate(model, benchmark, condition, rep)
                            except BudgetPause:
                                raise
                            except (OSError, ValueError, RuntimeError) as exc:
                                errors.append({"solver": model["solver"], "benchmark": benchmark,
                                               "condition": condition, "replicate": rep,
                                               "error": type(exc).__name__, "detail": str(exc)})
                                write_json(OUT / "failures.json", errors)
                            campaign.update_table()
                campaign.stop_server()
        except BudgetPause as exc:
            campaign.status("paused_for_budget", reason=str(exc))
            return
        except Exception as exc:
            campaign.status("blocked", reason=type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            campaign.stop_server()
        campaign.update_table()
        completed = json.loads((OUT / "progress.json").read_text())["completed"]
        campaign.status("complete" if completed == 240 else "incomplete", completed=completed, expected=240, failed_cells=len(errors))


if __name__ == "__main__":
    main()
