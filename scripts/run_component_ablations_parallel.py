"""Two-GPU scheduler for the frozen component-ablation continuation."""
from __future__ import annotations

import concurrent.futures as futures
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import finish_paper_ablations as continuation
import paper_ablations as paper
from prompt2skill.ablation import digest, read_json, write_json
from component_ablation_scope import plan, status

OUT = continuation.OUT
STOP = threading.Event()


class Experiment(continuation.Experiment):
    def __init__(self, out, cfg, port, task):
        super().__init__(out, cfg)
        self.task = task
        self.scheduled_seeds = list(dict.fromkeys(r["seed"] for r in plan(cfg, out) if r["task"] == task))
        self.session.cfg = {**cfg, "concurrency": 48}
        self.session.solver = paper.LLMBridge(paper.solver_config(
            f"http://127.0.0.1:{port}/v1", cfg["solver_model"]), self.session.ledger)
        chat = self.session.chat
        def checked_chat(*args, **kwargs):
            if STOP.is_set():
                raise paper.BudgetPause("another worker paused; no new requests")
            return chat(*args, **kwargs)
        self.session.chat = checked_chat

    def progress(self, **fields):
        write_json(self.out/f"progress-{self.task}.json", {"updated_at": time.time(), **fields})
        print(json.dumps(fields), flush=True)

    def propose(self, task, seed, arm, rnd, spec, skill, train, scores):
        # Identical requests and candidate order to paper.Experiment.propose;
        # candidate generation is independent within a round.
        tc = self.cfg["tasks_config"][task]
        failures = [dict(it, got=p["prediction"]) for it, p in zip(train, scores) if not p["ok"]]
        def one(k):
            sample = list(failures)
            random.Random(seed*100000+rnd*100+k).shuffle(sample)
            shown = "\n".join(f"- input: {f['input'][:200]!r}\n  correct: "
                              f"{f['answers'][0]!r}; model said: {f['got'][:60]!r}"
                              for f in sample[:8])
            fields = dict(prompt=tc["prompt"], input_desc=spec["input_desc"], skill=skill,
                          score=sum(p["ok"] for p in scores)/len(scores), failures=shown)
            key = f"propose/{task}/{seed}/{arm}/{rnd}/{k}"
            if tc["diagnose"]:
                diagnosis = self.session.chat(key+"/diagnosis", [{"role": "user",
                    "content": paper.DIAGNOSE.format(**fields)}], actor="author", temperature=.9,
                    seed=seed*100000+rnd*100+k, max_tokens=6000)
                text = self.session.chat(key+"/rewrite", [{"role": "user",
                    "content": paper.REPHRASE.format(skill=skill, diagnosis=diagnosis)}],
                    temperature=.9, seed=seed*100000+rnd*100+k, max_tokens=1500)
            else:
                text = self.session.chat(key, [{"role": "user", "content": paper.REFLECT.format(**fields)}],
                    actor="author", temperature=.9, seed=seed*100000+rnd*100+k, max_tokens=6000)
            return text.strip() if len(text.strip())>40 else None
        with futures.ThreadPoolExecutor(self.cfg["candidates"]) as executor:
            return list(executor.map(one, range(self.cfg["candidates"])))

    def optimize_task(self):
        task = self.task
        for seed in self.scheduled_seeds:
            self.progress(stage="prepare", task=task, seed=seed)
            failure = self.out/"failures"/f"{task}-{seed}-prepare.json"
            try:
                base, demos, spec, full = self.prepare(task, seed)
            except paper.AcquisitionFailure as exc:
                write_json(failure, {"stage": "prepare", "reason": str(exc)})
                continue
            if failure.exists():
                shutil.move(str(failure), str(failure.with_suffix(".resolved")))
            for arm in continuation.ARMS:
                try:
                    arm_spec, split = self.arm_data(task, seed, arm, base, demos, spec, full)
                    self.optimize(task, seed, arm, arm_spec, split)
                except paper.AcquisitionFailure as exc:
                    write_json(self.out/"failures"/f"{task}-{seed}-{arm}.json",
                               {"stage": "acquisition", "reason": str(exc)})
        self.progress(stage="optimization_done", task=task)

    def evaluate_task(self):
        for seed in self.scheduled_seeds:
            for arm in continuation.ARMS:
                self.progress(stage="audit_and_test", task=self.task, seed=seed, arm=arm)
                self.terminal(self.task, seed, arm)
                self.quality_audit(self.task, seed, arm)
        self.progress(stage="evaluation_done", task=self.task)


def run_phase(experiments, method):
    def one(exp):
        try:
            return getattr(exp, method)()
        except Exception:
            STOP.set()
            raise
    with futures.ThreadPoolExecutor(len(experiments)) as executor:
        jobs = [executor.submit(one, exp) for exp in experiments]
        for job in futures.as_completed(jobs):
            job.result()


def main():
    cfg = read_json(ROOT/"configs/paper_ablations.json")
    lock = (OUT/"runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    old = read_json(OUT/"manifest.json")
    continued = read_json(OUT/"continuation-manifest.json")
    if (old["config"] != cfg or any(digest((ROOT/p).read_text()) != h for p, h in old["code"].items())
            or digest((ROOT/"scripts/finish_paper_ablations.py").read_text()) != continued["continuation_code"]):
        raise RuntimeError("frozen experiment code or configuration changed")
    schedule = read_json(OUT/"component-schedule.json")
    manifest = {"continuation": continued, "scheduler_code": digest(Path(__file__).read_text()),
                "scope_code": digest((ROOT/"scripts/component_ablation_scope.py").read_text()),
                "schedule": schedule,
                "task_ports": {t:p for t,p in {"squad":8001,"searchqa":8005}.items()
                               if t in schedule["tasks"]}, "solver_concurrency": 48,
                "parallel_candidates": cfg["candidates"], "global_optimization_barrier": True,
                "shared_proxy_guard": "individual calls, $10 existing headroom"}
    path = OUT/"parallel-manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise RuntimeError("parallel scheduler changed after freeze")
    write_json(path, manifest)
    experiments = [Experiment(OUT, cfg, port, task) for task, port in manifest["task_ports"].items()]
    def progress(stage, **fields):
        write_json(OUT/"progress.json", {"updated_at": time.time(), "stage": stage,
                                       **status(OUT, cfg), **fields})
    try:
        for exp in experiments:
            exp.session.guard()
            if cfg["solver_model"] not in paper.endpoint_health(exp.session.solver.cfg.base_url):
                raise RuntimeError("wrong solver endpoint")
        progress("optimization")
        run_phase(experiments, "optimize_task")
        # No task may inspect its target test while any optimizer is running.
        progress("terminal_evaluation")
        run_phase(experiments, "evaluate_task")
        import report_component_ablations as report
        report.main()
        result = status(OUT, cfg)
        progress("complete_with_acquisition_failures" if result["acquisition_failures"] else "complete")
    except paper.BudgetPause as exc:
        progress("paused_budget", reason=str(exc))
        raise SystemExit(75)
    except Exception as exc:
        import traceback
        progress("failed", error_type=type(exc).__name__)
        print(json.dumps({"error_type": type(exc).__name__, "frames": [
            {"file": f.filename, "line": f.lineno, "function": f.name}
            for f in traceback.extract_tb(exc.__traceback__)]}), flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
