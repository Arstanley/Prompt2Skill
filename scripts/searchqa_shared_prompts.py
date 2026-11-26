"""Two isolated, single-run SearchQA reconstructions using generic text prompts.

The campaign freezes and executes its source snapshot, records rendered model
requests, and never overwrites the historical main table. Credentials stay in
the launch environment. The supervisor guards both paid process groups.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time
import uuid

SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", SOURCE))
sys.path[:0] = [str(SOURCE), str(SOURCE / "scripts")]
OUT = ROOT / "runs/searchqa-shared-prompts"
CONFIG = ROOT / "configs/searchqa_shared_prompts.json"
PYTHON = "/mnt/localssd/bni-venv-serve/bin/python"
DEPS = "/tmp/autoskill-searchqa-shared-deps"
SCOPE = "searchqa-shared-prompts-v1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def freeze(path, obj):
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError(f"Frozen configuration differs: {path}")
    write(path, obj)


def status(solver, phase, **fields):
    row = dict(phase=phase, updated_at=time.time(), **fields)
    write(OUT / solver / "status.json", row)
    print(json.dumps(dict(solver=solver, **row)), flush=True)


def validate_config(cfg):
    if (cfg["scope"] != SCOPE or cfg["repeats"] != 1
            or [m["solver"] for m in cfg["models"]] != ["qwen8b", "gpt55"]
            or cfg["editing_mode"] != "direct"):
        raise ValueError("Campaign must contain exactly the two authorized single runs")


def prepare():
    cfg = json.loads(CONFIG.read_text())
    validate_config(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "config.json", cfg)
    if (OUT / "source-manifest.json").exists():
        verify_snapshot()
        return
    sources = list((ROOT / "scripts").glob("*.py"))
    sources += list((ROOT / "prompt2skill").rglob("*.py"))
    sources += [ROOT / "configs/qwen3_nothink.jinja"]
    manifest = {}
    for source in sources:
        rel = source.relative_to(ROOT)
        raw = source.read_bytes()
        original_hash = digest(raw)
        if str(rel) == "scripts/closedloop_auto.py":
            # Generic isolation fix, applied only to this frozen copy. The
            # synthesis prompt body remains identical to the shared template.
            old = b'pool = (self.state["train"][-200:] or self.state["frozen_val"])'
            if raw.count(old) != 1:
                raise ValueError("Unexpected synthesis implementation")
            raw = raw.replace(old, b'pool = self.state["train"][-200:]')
        if str(rel) == "prompt2skill/agents/tools.py":
            old = b'''if "'temperature'" in s and "temperature" in kwargs:'''
            if raw.count(old) != 1:
                raise ValueError("Unexpected tool API compatibility implementation")
            raw = raw.replace(old, b'''if "temperature" in s and "temperature" in kwargs:''')
        destination = OUT / "source" / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        manifest[str(rel)] = {"original_sha256": original_hash, "sha256": digest(raw)}
    # Evaluation adapter needs the materialized benchmark files, not copied
    # labels in the optimizer. Their bytes are bound separately below.
    (OUT / "source/third_party").symlink_to(ROOT / "third_party", target_is_directory=True)
    (OUT / "source/runs").symlink_to(ROOT / "runs", target_is_directory=True)
    split = ROOT / "third_party/skillopt_data/searchqa_split/test/items.json"
    raw = split.read_bytes()
    rows = json.loads(raw)
    write(OUT / "test-contract.json", {"path": str(split), "sha256": digest(raw),
          "n": cfg["test_n"], "scorer": "question-only normalized containment"})
    # Only questions are made available to construction for overlap exclusion.
    write(OUT / "exclude-questions.json", [{"question": r["question"]} for r in rows])
    tree = ast.parse((OUT / "source/scripts/closedloop_auto.py").read_text())
    templates = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"SPEC_PROMPT", "REFLECT", "DIAGNOSE", "REPHRASE", "SYNTH"}:
                    templates[target.id] = node.value.value
    write(OUT / "shared-templates.json", templates)
    from prompt2skill.agents.text_setup import ANSWER_CONTRACT, SETUP_REVIEW
    write(OUT / "setup-v2-templates.json", {"answer_contract": ANSWER_CONTRACT,
          "setup_review": SETUP_REVIEW,
          "effective_spec_prompt": templates["SPEC_PROMPT"] + "\n\n" + ANSWER_CONTRACT,
          "effective_synthesis_prompt": templates["SYNTH"] + "\n\n" + ANSWER_CONTRACT})
    write(OUT / "source-manifest.json", manifest)


def verify_snapshot():
    manifest = json.loads((OUT / "source-manifest.json").read_text())
    for rel, hashes in manifest.items():
        if digest((OUT / "source" / rel).read_bytes()) != hashes["sha256"]:
            raise ValueError(f"Frozen source changed: {rel}")
    if json.loads((OUT / "config.json").read_text()) != json.loads(CONFIG.read_text()):
        raise ValueError("Campaign config changed")


def install_request_recording(directory):
    """Record successful and failed requests without headers or credentials."""
    from openai.resources.chat.completions import Completions
    original = Completions.create
    lock = threading.Lock()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "requests.jsonl"
    source_hash = digest((OUT / "source-manifest.json").read_bytes())

    def record(client, *args, **kwargs):
        row = {"id": uuid.uuid4().hex, "started_at": time.time(), "source_manifest_sha256": source_hash,
               "request": {k: kwargs[k] for k in ("model", "messages", "temperature", "max_tokens", "extra_body") if k in kwargs}}
        try:
            response = original(client, *args, **kwargs)
            row["response"] = response.model_dump()
            return response
        except Exception as exc:
            row["error_type"] = type(exc).__name__
            raise
        finally:
            row["finished_at"] = time.time()
            with lock, path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    Completions.create = record


def checked_count(items, expected, stage):
    if len(items) != expected:
        raise RuntimeError(f"Insufficient {stage} items: {len(items)}/{expected}; refusing empty/undersized optimization")
    return items


def worker(cfg, solver):
    verify_snapshot()
    from scripts.model_extension import ensure_experiments_enabled
    ensure_experiments_enabled(SCOPE)
    import closedloop_auto as shared
    from prompt2skill.agents.text_setup import ANSWER_CONTRACT, SETUP_REVIEW, reviewed_spec
    # Identical application and setup instructions for both solvers. These
    # contain no task names, dataset names, or domain-specific strategies.
    shared.SPEC_PROMPT += "\n\n" + ANSWER_CONTRACT
    shared.SYNTH += "\n\n" + ANSWER_CONTRACT
    model = next(m for m in cfg["models"] if m["solver"] == solver)
    base = (f"http://127.0.0.1:{cfg['serving']['port']}/v1" if solver == "qwen8b"
            else os.environ["P2S_AGENT_BASE_URL"])
    directory = OUT / solver
    install_request_recording(directory)
    os.environ["P2S_ROLLOUT_MAXTOK"] = str(cfg["rollout_max_tokens"])
    os.environ["P2S_LOCAL_CONC"] = str(cfg["local_concurrency"])
    exclusions = {shared._norm(r["question"]) for r in json.loads((OUT / "exclude-questions.json").read_text())}

    class CheckedLoop(shared.AutoLoop):
        def derive_spec(self):
            super().derive_spec()
            if self.state.get("setup_review_complete"):
                return
            from prompt2skill.agents.tools import _rightmost_json
            candidate = self.state["spec"]
            write(self.wd / "proposed-spec.json", candidate)
            for attempt in range(3):
                raw = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": SETUP_REVIEW.format(
                        request=self.prompt, contract=ANSWER_CONTRACT,
                        candidate=json.dumps(candidate, ensure_ascii=False))}],
                    kind="operator_llm", temperature=0, seed=attempt,
                    max_tokens=2400)
                result = _rightmost_json(raw)
                write(self.wd / f"setup-review-{attempt}.json", {"response": result})
                try:
                    spec = reviewed_spec(result)
                except ValueError:
                    continue
                spec["seed_skill"] = spec["seed_skill"].rstrip() + "\n\n" + ANSWER_CONTRACT
                self.state["spec"] = spec
                self.state["skill"] = spec["seed_skill"]
                self.state["setup_review_complete"] = True
                self.save()
                (self.wd / "seed_skill/SKILL.md").write_text(
                    "---\nname: skill\ndescription: reviewed generic setup\n---\n" + spec["seed_skill"])
                print("[setup review]", json.dumps({k: spec[k] for k in
                      ("match_mode", "expected_answer_style", "task_type")}), flush=True)
                return
            raise RuntimeError("Shared setup consistency review failed")

        def clean_fetch(self, n):
            return checked_count(super().clean_fetch(n), n, "retrieved")

        def synthesize_items(self, n, diagnosis):
            # The original method emits at most 90 items per call. Accumulate
            # to the requested size with a fixed attempt cap and deduplication.
            out = []
            seen = {shared._norm(i["input"])[:120] for i in self.state.get("all_synthetic", [])}
            for _ in range(12):
                if len(out) >= n:
                    break
                for item in super().synthesize_items(n - len(out), diagnosis):
                    key = shared._norm(item["input"])[:120]
                    if key not in seen:
                        seen.add(key)
                        out.append(item)
                        if len(out) == n:
                            break
            checked_count(out, n, "generated")
            self.state.setdefault("all_synthetic", []).extend(out)
            self.save()
            return out

    loop = CheckedLoop(directory / "loop", cfg["prompt"], base, model["model"],
                       cfg["exclude_datasets"], exclusions,
                       reflector_base_url=os.environ["P2S_AGENT_BASE_URL"],
                       reflector_model=cfg["reflector_model"])
    loop.diagnose_mode = False
    loop.difficulty_filter = False
    loop.curriculum = False
    # Record the actual query expansion and dataset tool outputs, not only
    # the LLM's proposed phrases. This makes a failed search diagnosable.
    from prompt2skill.agents import tools as data_tools
    from prompt2skill.agents.text_setup import search_dataset_candidates
    from huggingface_hub import HfApi
    def searched(query):
        def record(row):
            with (directory / "search-queries.jsonl").open("a") as f:
                f.write(json.dumps({"at": time.time(), "original_query": query, **row}) + "\n")
        try:
            rows = search_dataset_candidates(HfApi(), query, record)
            return "\n".join(f"{r.id} (downloads={r.downloads or 0})" for r in rows)
        except Exception as exc:
            return f"error: {type(exc).__name__}"
    data_tools.search_hf_datasets = searched
    if not (directory / "optimization.complete.json").exists():
        status(solver, "deriving_spec")
        loop.derive_spec()
        if not loop.state.get("discovery_complete"):
            status(solver, "discovering_sources")
            loop.discover_banks()
            loop.state["discovery_complete"] = True
            loop.save()
        generated = not loop.state["banks"]
        if generated and not loop.state["frozen_val"]:
            status(solver, "generating_bootstrap")
            items = loop.synthesize_items(cfg["initial_items"], "")
            random.Random(0).shuffle(items)
            loop.state["frozen_val"] = items[:cfg["selection_items"]]
            loop.state["train"] = items[cfg["selection_items"]:]
            loop.save()
        misses = 0
        for record in reversed(loop.state["history"]):
            if record["accepted"]:
                break
            misses += 1
        while loop.state["round"] < cfg["rounds"] and misses < 3:
            status(solver, "optimizing", round=loop.state["round"], generated=generated,
                   sources=[b["id"] for b in loop.state["banks"]])
            ensure_experiments_enabled(SCOPE)
            record = (loop.sipdo_round if generated else loop.round)(loop.state["round"], cfg["candidates"])
            misses = 0 if record["accepted"] else misses + 1
        checked_count(loop.state["frozen_val"], cfg["selection_items"], "terminal selection")
        status(solver, "selecting_skill")
        loop.finalize()
        skill = directory / "loop/final_skill/SKILL.md"
        write(directory / "optimization.complete.json", {
            "skill_sha256": digest(skill.read_bytes()), "rounds": loop.state["round"],
            "sources": loop.state["banks"], "generated": generated,
            "finished_at": time.time(), "source_manifest_sha256": digest((OUT / "source-manifest.json").read_bytes())})
    evaluate(cfg, solver, base, model)


def evaluate(cfg, solver, base, model):
    directory = OUT / solver
    skill = directory / "loop/final_skill/SKILL.md"
    receipt = json.loads((directory / "optimization.complete.json").read_text())
    if digest(skill.read_bytes()) != receipt["skill_sha256"]:
        raise ValueError("Selected skill changed after optimization")
    contract = json.loads((OUT / "test-contract.json").read_text())
    if digest(Path(contract["path"]).read_bytes()) != contract["sha256"]:
        raise ValueError("Evaluation data changed")
    if (directory / "result.json").exists():
        return
    status(solver, "evaluating", n=cfg["test_n"])
    import test_eval_qa_qonly as evaluator
    concurrency = cfg["local_concurrency"] if solver == "qwen8b" else cfg["proxy_concurrency"]
    sys.argv = ["test_eval_qa_qonly.py", str(directory / "eval"), solver,
                "--skill", str(skill.parent), "--n", str(cfg["test_n"]),
                "--concurrency", str(concurrency), "--llm-base-url", base,
                "--llm-model", model["model"]]
    evaluator.main()
    records = directory / "eval" / (solver + "-records.jsonl")
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    by_id = {r["task_id"]: r for r in rows}
    expected_ids = sorted(str(r["id"]) for r in json.loads(Path(contract["path"]).read_text()))[:cfg["test_n"]]
    if set(by_id) != set(expected_ids) or len(rows) != len(by_id):
        raise ValueError("Evaluation item coverage mismatch")
    summary = json.loads((directory / "eval" / (solver + ".json")).read_text())
    score = sum(r["passed"] for r in by_id.values()) / len(by_id)
    if summary["n"] != cfg["test_n"] or abs(summary["test_pass_rate"] - score) > 1e-12:
        raise ValueError("Evaluation score mismatch")
    write(directory / "result.json", {"solver": solver, "score": score,
          "n": len(rows), "replicates": 1, "skill_sha256": digest(skill.read_bytes()),
          "records_sha256": digest(records.read_bytes()), "completed_at": time.time(),
          "protocol": cfg["protocol_version"], "validated": True})
    status(solver, "complete", score=score, n=len(rows))


def report(cfg):
    rows = []
    lines = ["# SearchQA rerun with shared framework prompts", "",
             "One new construction/optimization run per solver; n=1,400, question-only containment. No across-run standard deviation.", "",
             "| Solver | Corrected P2S | Status |", "|---|---:|---|"]
    for model in cfg["models"]:
        directory = OUT / model["solver"]
        result = json.loads((directory / "result.json").read_text()) if (directory / "result.json").exists() else None
        state = json.loads((directory / "status.json").read_text()) if (directory / "status.json").exists() else {"phase": "pending"}
        rows.append({"solver": model["solver"], "result": result, "status": state})
        score = f"{result['score']:.3f}" if result else "—"
        lines.append(f"| {model['name']} | {score} | {state['phase']} |")
    lines += ["", "Protocol version: " + cfg["protocol_version"] + ". Uses a shared answer contract, setup-consistency review, keyword search fallback, and generic direct editing. Historical main-table and seed-ablation scores remain separate.",
              "Construction starts from the task request, without the former fixed SearchQA bank or seed. Source discovery may choose a different bank or use generation.", "",
              "Protocol: `paper/searchqa_shared_prompts_protocol.md`. Live artifacts: `runs/searchqa-shared-prompts/`.", ""]
    budget_path = OUT / "proxy-budget.json"
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        lines += ["Budget status: " + budget["status"] + "; account spending ceiling: $" + f"{budget['ceiling_usd']:.2f}.", ""]
    write(OUT / "progress.json", {"completed": sum(r["result"] is not None for r in rows), "expected": 2, "rows": rows})
    target = ROOT / "paper/searchqa_shared_prompts_table.md"
    target.write_text("\n".join(lines))


def supervise(cfg):
    from scripts.model_extension import Campaign, ensure_experiments_enabled, gpu_memory_used
    from scripts.proxy_budget_guard import proxy_reader
    ensure_experiments_enabled(SCOPE)
    validate_config(cfg)
    verify_snapshot()
    read_spend = proxy_reader()
    initial = read_spend()
    budget_file = OUT / "budget-contract.json"
    if not budget_file.exists():
        freeze(budget_file, {"initial_spend": initial,
               "ceiling": min(cfg["proxy_ceiling_usd"], initial + cfg["campaign_allowance_usd"]),
               "at": time.time()})
    ceiling = json.loads(budget_file.read_text())["ceiling"]
    if initial >= ceiling:
        raise RuntimeError("Campaign spending ceiling already reached")
    env = {**os.environ, "P2S_PROJECT_ROOT": str(ROOT),
           "PYTHONPATH": DEPS, "P2S_AGENT_MODEL": cfg["reflector_model"],
           "P2S_WORKER_PYTHON": PYTHON, "TOKENIZERS_PARALLELISM": "false"}
    script = OUT / "source/scripts/searchqa_shared_prompts.py"
    children = {}
    paused = set()
    campaign = Campaign(cfg, OUT / "qwen8b", result_out=ROOT / "runs/optional-examples", execution_scope=SCOPE)
    def launch(solver):
        from scripts.monitor_domain_baselines import active_process
        directory = OUT / solver
        directory.mkdir(parents=True, exist_ok=True)
        command = [PYTHON, "-u", str(script), "worker", "--solver", solver]
        receipt = directory / "process.json"
        if receipt.exists() and active_process(json.loads(receipt.read_text())):
            raise RuntimeError(f"Existing {solver} worker is still live; refusing duplicate")
        with (directory / "worker.log").open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(directory / "process.json", {"pid": child.pid, "command": command})
        children[solver] = child
    def pending(solver):
        return not (OUT / solver / "result.json").exists()
    if pending("gpt55"):
        launch("gpt55")
    server_result = {}
    def start_local():
        try:
            from scripts.monitor_domain_baselines import active_process
            from scripts.model_extension_single_text import RecordedProcess
            from scripts.model_extension import server_command
            from scripts.domain_skill_baselines import preflight
            receipt = OUT / "qwen8b/server-process.json"
            if receipt.exists():
                record = json.loads(receipt.read_text())
                if active_process(record):
                    command = record["command"]
                    snapshot = Path(command[command.index("--model") + 1])
                    if command != server_command(cfg["models"][0], snapshot, cfg):
                        raise RuntimeError("Recorded live server does not match the frozen model")
                    preflight(campaign.base, cfg["models"][0]["model"])
                    campaign.server = RecordedProcess(record)
                    server_result["ready"] = True
                    return
            # Small completed-training students may later evaluate on GPU1.
            # Qwen reserves only 40% of the device, leaving most memory free.
            while gpu_memory_used(cfg["serving"]["gpu"]) > 40000:
                status("qwen8b", "waiting_for_gpu")
                time.sleep(15)
            status("qwen8b", "starting_model")
            campaign.start_server(cfg["models"][0])
            server_result["ready"] = True
        except BaseException as exc:
            server_result["error"] = type(exc).__name__
    local_thread = None
    if pending("qwen8b"):
        local_thread = threading.Thread(target=start_local, daemon=True)
        local_thread.start()
    try:
        while children or local_thread is not None:
            ensure_experiments_enabled(SCOPE)
            try:
                spend = read_spend()
                safe = spend < ceiling
                reason = "below_ceiling" if safe else "paused_at_ceiling"
            except Exception:
                spend, safe, reason = None, False, "paused_budget_lookup_failed"
            write(OUT / "proxy-budget.json", {"spend_usd": spend, "ceiling_usd": ceiling,
                  "status": reason, "updated_at": time.time()})
            if local_thread is not None and not local_thread.is_alive():
                local_thread = None
                if server_result.get("ready"):
                    launch("qwen8b")
                else:
                    status("qwen8b", "failed", error=server_result.get("error", "server startup failed"))
            for solver, child in list(children.items()):
                if child.poll() is not None:
                    if child.returncode or pending(solver):
                        status(solver, "failed", returncode=child.returncode, reason="Inspect worker.log; historical results unchanged")
                    del children[solver]
                    paused.discard(solver)
                    if solver == "qwen8b":
                        campaign.stop_server()
                    continue
                if not safe and solver not in paused:
                    os.killpg(child.pid, signal.SIGSTOP)
                    paused.add(solver)
                elif safe and solver in paused:
                    os.killpg(child.pid, signal.SIGCONT)
                    paused.remove(solver)
            report(cfg)
            write(OUT / "supervisor-status.json", {"phase": reason if paused else "running",
                  "children": {s: c.pid for s, c in children.items()}, "paused": sorted(paused),
                  "updated_at": time.time()})
            time.sleep(5)
    finally:
        # Any exceptional supervisor exit must not leave unguarded paid work.
        for child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGSTOP)
        if not children:
            campaign.stop_server()
    report(cfg)
    progress = json.loads((OUT / "progress.json").read_text())
    write(OUT / "supervisor-status.json", {"phase": "complete" if progress["completed"] == 2 else "needs_attention",
          "completed": progress["completed"], "updated_at": time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "worker", "report"])
    parser.add_argument("--solver", choices=["qwen8b", "gpt55"])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return
    cfg = json.loads((OUT / "config.json").read_text())
    if args.action == "worker":
        worker(cfg, args.solver)
    elif args.action == "report":
        report(cfg)
    else:
        with (OUT / ".run.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(cfg)


if __name__ == "__main__":
    main()
