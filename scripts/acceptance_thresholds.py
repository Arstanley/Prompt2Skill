"""Matched-data, one-seed Qwen3-32B acceptance-threshold sensitivity study."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import paper_ablations as paper
from prompt2skill.ablation import digest, read_json, write_json
from reviewer_components import last_incumbent, selection_order
from run_component_ablations_parallel import Experiment as ParallelExperiment
from proxy_rate import limited

CONFIG = ROOT / "configs/acceptance_thresholds.json"
OUT = ROOT / "runs/acceptance-thresholds-20261110"
SCOPE = "acceptance-thresholds-20261110-v1"
STOP = threading.Event()


def enabled(out=OUT):
    control = read_json(ROOT / "runs/EXPERIMENTS_STOPPED.json")
    if SCOPE not in control.get("allowed_campaigns", []):
        raise paper.BudgetPause("acceptance-threshold campaign is not authorized")
    if (out / "STOP").exists() or STOP.is_set():
        raise paper.BudgetPause("acceptance-threshold campaign is stopped")


def plan(cfg):
    return [{"task": task, "seed": seed, "arm": arm}
            for seed in cfg["seeds"] for task in cfg["tasks"] for arm in cfg["arms"]]


def arm_config(cfg, arm):
    if arm not in cfg["arms"]:
        raise ValueError("acceptance arm is not in the frozen schedule")
    if arm == "heuristic":
        return {**cfg, "acceptance_test": "z"}
    alpha = cfg["family_alpha"]
    if arm == "bonferroni":
        alpha /= cfg["rounds"] * cfg["candidates"]
    return {**cfg, "acceptance_test": "exact", "acceptance_alpha": alpha}


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"frozen artifact changed: {path}")
    else:
        write_json(path, value)
    return value


def prepare(out, cfg):
    enabled(out)
    for task in cfg["tasks"]:
        source = ROOT / cfg["source_campaign"] / task / "artifacts" / task / "rep0"
        spec = read_json(source / "k0/spec.json")
        split = read_json(source / "split-full.json")
        blocks = [split["train"], split["validation"], *split["acceptance"]]
        expected_train = cfg["initial_train"] + (cfg["rounds"]-1)*cfg["grow_train"]
        if ([len(block) for block in blocks] !=
                [expected_train, cfg["validation_size"],
                 *[cfg["acceptance_size"]]*cfg["rounds"]]):
            raise ValueError("source partitions do not match the authorized budget")
        ids = [row["id"] for block in blocks for row in block]
        if len(set(ids)) != len(ids) or split["audit"]:
            raise ValueError("source partitions overlap or contain an unexpected audit")
        folder = out / "data" / task
        freeze(folder / "spec.json", spec)
        freeze(folder / "split.json", split)
        freeze(folder / "provenance.json", {
            "source": str(source.relative_to(ROOT)), "spec_hash": digest(spec),
            "split_hash": digest(split), "independent_acquisition": False,
            "reuse": "Frozen proxy data and seed only; no previous trajectory or predictions",
        })


def freeze_contract(out, cfg):
    files = [CONFIG, Path(__file__), ROOT / "scripts/paper_ablations.py",
             ROOT / "scripts/run_component_ablations_parallel.py",
             ROOT / "scripts/reviewer_components.py",
             ROOT / "scripts/finish_paper_ablations.py",
             ROOT / "scripts/closedloop_auto.py", ROOT / "scripts/closedloop_qa_v2.py",
             ROOT / "scripts/proxy_rate.py", ROOT / "prompt2skill/ablation.py",
             ROOT / "prompt2skill/llm_bridge.py", ROOT / "prompt2skill/budget.py"]
    contract = {
        "config": cfg, "plan": plan(cfg),
        "code": {str(path.relative_to(ROOT)): digest(path.read_text()) for path in files},
        "data": {task: read_json(out / "data" / task / "provenance.json")
                 for task in cfg["tasks"]},
        "correction_family": "25 planned candidate comparisons per optimization trajectory",
        "target_evaluation_barrier": "All six selections must freeze before any target evaluation",
        "authorization": "User confirmed exact and Bonferroni tests, one seed, no incremental spend limit",
    }
    return freeze(out / "execution-contract.json", contract)


class Experiment(paper.Experiment):
    def __init__(self, out, cfg, task, seed, arm):
        self.campaign = out
        self.task, self.seed, self.arm = task, seed, arm
        super().__init__(out / "workers" / task / f"rep{seed}" / arm, arm_config(cfg, arm))
        completions = self.session.author._client.chat.completions
        completions.create = limited(completions.create)
        original_chat = self.session.chat

        def guarded_chat(*args, **kwargs):
            enabled(self.campaign)
            return original_chat(*args, **kwargs)

        self.session.chat = guarded_chat

    @property
    def folder(self):
        return self.out / "runs" / self.task / f"rep{self.seed}" / self.arm

    def propose(self, task, seed, arm, rnd, spec, skill, train, scores):
        inputs = {"task": task, "seed": seed, "round": rnd, "spec": spec,
                  "skill": skill, "train": train, "scores": scores}
        folder = self.campaign / "paired-proposals" / task
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (digest(inputs) + ".json")
        # Share fresh proposals while histories match, including nondeterministic
        # remote authors. Divergent incumbent/feedback hashes get separate calls.
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            enabled(self.campaign)
            if path.exists():
                record = read_json(path)
                if record["inputs"] != inputs:
                    raise RuntimeError("paired proposal cache mismatch")
                return record["candidates"]
            candidates = ParallelExperiment.propose(
                self, task, seed, arm, rnd, spec, skill, train, scores)
            write_json(path, {"inputs": inputs, "candidates": candidates, "authoring_arm": arm})
            return candidates

    def construct(self):
        enabled(self.campaign)
        spec = read_json(self.campaign / "data" / self.task / "spec.json")
        split = read_json(self.campaign / "data" / self.task / "split.json")
        summary = self.optimize(self.task, self.seed, self.arm, spec, split)
        records = [read_json(self.folder / "rounds" / f"{rnd}.json")
                   for rnd in range(self.cfg["rounds"])]
        final = last_incumbent(records)
        values = {row["skill"]: row["score"] for row in summary["checkpoints"]}
        ordered = selection_order(summary, final)
        chosen = max(ordered, key=values.__getitem__)
        summary.update(skill=chosen, last_incumbent=final,
                       validation_score=values[chosen],
                       selection_rule="Direct, seed, last incumbent, earlier accepted skills",
                       checkpoints=[{"skill": text, "score": values[text]} for text in ordered],
                       selected_index=ordered.index(chosen),
                       accepted_edits=sum(row["chosen"] is not None for row in records),
                       missing_proposals=sum(stat.get("missing_proposal", False)
                                             for row in records for stat in row["stats"]))
        write_json(self.folder / "selection.json", summary)
        (self.folder / "SKILL.md").write_text(chosen + "\n")
        return summary

    def evaluate_frozen(self):
        verify_barrier(self.campaign, self.cfg)
        summary = read_json(self.folder / "selection.json")
        tc = self.cfg["tasks_config"][self.task]
        items = paper.test_items(self.task, tc["test_n"])
        if len(items) != tc["test_n"]:
            raise ValueError("target item count differs from the frozen protocol")
        skills = {"direct": self.cfg["tasks_config"][self.task]["prompt"] +
                  " Put the final answer inside <answer></answer> tags.",
                  "seed": summary["seed_skill"], "selected": summary["skill"],
                  "last_incumbent": summary["last_incumbent"]}
        results, cached = {}, {}
        for label, skill in skills.items():
            self.progress(stage="target_evaluation", task=self.task, arm=self.arm, role=label)
            hashed = digest(skill)
            if hashed not in cached:
                cached[hashed] = self.session.evaluate(skill, items,
                    f"target/{self.task}/{hashed}", mode=tc["test_metric"],
                    max_tokens=tc["test_max_tokens"])
            predictions = cached[hashed]
            write_json(self.folder / f"target-{label}.json", predictions)
            results[label] = {"n": len(predictions),
                             "correct": sum(row["ok"] for row in predictions),
                             "score": sum(row["ok"] for row in predictions)/len(predictions),
                             "skill_hash": hashed}
        write_json(self.folder / "evaluation.json", results)
        return results


def experiments(out, cfg):
    return [Experiment(out, cfg, **row) for row in plan(cfg)]


def selection_manifest(workers):
    return {f"{exp.task}/{exp.seed}/{exp.arm}":
            digest(read_json(exp.folder / "selection.json")) for exp in workers}


def verify_barrier(out, cfg):
    path = out / "optimization.complete.json"
    if not path.exists():
        raise RuntimeError("target evaluation requires the global optimization barrier")
    frozen = read_json(path)["selections"]
    actual = {}
    for row in plan(cfg):
        key = f"{row['task']}/{row['seed']}/{row['arm']}"
        path = (out / "workers" / row["task"] / f"rep{row['seed']}" / row["arm"] /
                "runs" / row["task"] / f"rep{row['seed']}" / row["arm"] / "selection.json")
        if not path.exists():
            raise RuntimeError("all optimization runs must finish before target evaluation")
        actual[key] = digest(read_json(path))
    if actual != frozen:
        raise RuntimeError("a selection changed after the optimization barrier")


def run_phase(workers, method):
    def one(exp):
        try:
            return getattr(exp, method)()
        except Exception:
            STOP.set()
            raise

    with ThreadPoolExecutor(len(workers)) as executor:
        return list(executor.map(one, workers))


def paired_interval(a, b, *, seed=20261110, samples=10000):
    if [row["id"] for row in a] != [row["id"] for row in b] or not a:
        raise ValueError("paired target predictions must have identical nonempty item orders")
    deltas = [int(x["ok"])-int(y["ok"]) for x, y in zip(a, b)]
    # Sampling the three outcome counts is equivalent to resampling the items.
    import numpy as np
    counts = [deltas.count(value) for value in (-1, 0, 1)]
    draws = np.random.default_rng(seed).multinomial(len(a), np.array(counts)/len(a), samples)
    values = (draws[:, 2]-draws[:, 0])/len(a)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {"gain": sum(deltas)/len(a), "ci95": [float(lo), float(hi)],
            "unit": "test item, conditional on one optimization run", "samples": samples}


def report(out, cfg, workers):
    verify_barrier(out, cfg)
    result = {}
    lines = ["# Acceptance-threshold sensitivity", "",
             "One optimization seed per task and criterion; reused frozen proxy data.",
             "CIs are paired item-bootstrap intervals, not across-run uncertainty.", "",
             "| Task | Gate | Accepted / 5 | Selected test (%) | Last incumbent (%) | Delta vs heuristic (pp; 95% CI) |",
             "|---|---|---:|---:|---:|---|"]
    for task in cfg["tasks"]:
        baseline = next(exp for exp in workers if exp.task == task and exp.arm == "heuristic")
        reference = read_json(baseline.folder / "target-selected.json")
        for exp in (exp for exp in workers if exp.task == task):
            summary = read_json(exp.folder / "selection.json")
            evaluation = read_json(exp.folder / "evaluation.json")
            paired = paired_interval(read_json(exp.folder / "target-selected.json"), reference)
            row = {"accepted_edits": summary["accepted_edits"],
                   "missing_proposals": summary["missing_proposals"],
                   "evaluation": evaluation, "paired_vs_heuristic": paired,
                   "selection": summary}
            result[f"{task}/{exp.seed}/{exp.arm}"] = row
            gain, (lo, hi) = paired["gain"], paired["ci95"]
            lines.append(f"| {task} | {exp.arm} | {summary['accepted_edits']} | "
                         f"{100*evaluation['selected']['score']:.2f} | "
                         f"{100*evaluation['last_incumbent']['score']:.2f} | "
                         f"{100*gain:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines.extend(["", "The original z >= 1 gate is a heuristic screen, not a 5% significance test.",
                  "Exact tests are one-sided binomial tests of paired discordances.",
                  "Bonferroni uses alpha=0.05/25=0.002 per planned comparison, within each trajectory.",
                  "Its family-wise interpretation requires valid conditional paired-test assumptions;",
                  "fresh disjoint batches and lexical deduplication do not prove these assumptions.",
                  "Correction is not across all study arms/tasks, and target CIs are unadjusted diagnostics.",
                  "A single-seed sensitivity result cannot establish equivalence or run-to-run robustness.", ""])
    write_json(out / "results.json", result)
    (out / "REPORT.md").write_text("\n".join(lines))
    return result


def serve_command(cfg):
    return [str(ROOT / cfg["serving_python"]), "-m", "vllm.entrypoints.cli.main",
            "serve", cfg["solver_model"], "--revision", cfg["solver_revision"],
            "--served-model-name", cfg["solver_model"], "--host", "127.0.0.1",
            "--port", "8060", "--dtype", "bfloat16",
            "--tensor-parallel-size", str(cfg["tensor_parallel_size"]),
            "--data-parallel-size", str(cfg["data_parallel_size"]),
            "--data-parallel-backend", "mp",
            "--max-model-len", str(cfg["max_model_len"]),
            "--gpu-memory-utilization", "0.9", "--max-num-seqs", "128",
            "--enable-prefix-caching", "--generation-config", "vllm",
            "--enforce-eager", "--disable-log-stats"]


def launch(out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        enabled(out)
        if (out / "status.json").exists() and read_json(out / "status.json")["stage"] == "complete":
            print("The frozen threshold campaign is already complete.", flush=True)
            return
        gpu_count = cfg["tensor_parallel_size"] * cfg["data_parallel_size"]
        gpus = [int(value) for value in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True).splitlines()]
        occupied = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if len(gpus) != gpu_count or occupied:
            raise RuntimeError("expected eight idle GPUs; refusing to interrupt existing jobs")
        prepare(out, cfg)
        freeze_contract(out, cfg)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        command = serve_command(cfg)
        with (out / "solver.log").open("a") as log:
            server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(out / "launch.json", {"at": time.time(), "supervisor_pid": os.getpid(),
                   "server_pid": server.pid, "gpus": gpus, "server_command": command,
                   "tensor_parallel_size": cfg["tensor_parallel_size"],
                   "data_parallel_size": cfg["data_parallel_size"]})
        worker = None
        try:
            write_json(out / "status.json", {"stage": "starting_solver", "at": time.time()})
            deadline = time.monotonic() + 1800
            while True:
                enabled(out)
                if server.poll() is not None:
                    raise RuntimeError(f"solver exited during startup: {server.returncode}")
                try:
                    models = paper.endpoint_health(cfg["solver_base_url"])
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("solver readiness deadline exceeded") from None
                    time.sleep(5)
                    continue
                if cfg["solver_model"] not in models:
                    raise RuntimeError("unexpected model on the solver port")
                break
            with (out / "worker.log").open("a") as log:
                worker = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "run"],
                                          env=env, stdout=log, stderr=subprocess.STDOUT)
            write_json(out / "ready.json", {"at": time.time(), "server_pid": server.pid,
                       "worker_pid": worker.pid, "models": models, "gpus": gpus})
            while worker.poll() is None:
                enabled(out)
                if server.poll() is not None:
                    raise RuntimeError("solver exited while the study was running")
                time.sleep(5)
            if worker.returncode:
                raise RuntimeError(f"study worker exited: {worker.returncode}")
        except Exception as exc:
            write_json(out / "status.json", {
                "stage": "paused" if isinstance(exc, paper.BudgetPause) else "failed",
                "error_type": type(exc).__name__, "at": time.time()})
            raise
        finally:
            for process in (worker, server):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            write_json(out / "shutdown.json", {"at": time.time(), "server_exit": server.returncode})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "preflight", "run", "launch", "status"])
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    if args.command == "launch":
        launch(OUT, cfg)
        return
    if args.command == "status":
        paths = list((OUT / "workers").glob("*/rep*/*/progress.json"))
        print(json.dumps({"campaign": read_json(OUT / "status.json")
                          if (OUT / "status.json").exists() else None,
                          "workers": {str(path.relative_to(OUT)): read_json(path) for path in paths}}))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(OUT, cfg)
        freeze_contract(OUT, cfg)
        if args.command == "prepare":
            print(json.dumps({"prepared": True, "runs": len(plan(cfg))}))
            return
        workers = experiments(OUT, cfg)
        for exp in workers:
            exp.session.guard()
        if cfg["solver_model"] not in paper.endpoint_health(cfg["solver_base_url"]):
            raise RuntimeError("configured solver endpoint does not serve Qwen3-32B")
        if args.command == "preflight":
            print(json.dumps({"preflight": "passed", "runs": len(workers)}))
            return
        try:
            if not (OUT / "optimization.complete.json").exists():
                write_json(OUT / "status.json", {"stage": "optimization", "at": time.time()})
                run_phase(workers, "construct")
                freeze(OUT / "optimization.complete.json",
                       {"selections": selection_manifest(workers)})
            verify_barrier(OUT, cfg)
            write_json(OUT / "status.json", {"stage": "target_evaluation", "at": time.time()})
            run_phase(workers, "evaluate_frozen")
            report(OUT, cfg, workers)
            write_json(OUT / "status.json", {"stage": "complete", "at": time.time()})
        except Exception as exc:
            write_json(OUT / "status.json", {
                "stage": "paused" if isinstance(exc, paper.BudgetPause) else "failed",
                "error_type": type(exc).__name__, "at": time.time()})
            raise


if __name__ == "__main__":
    main()
