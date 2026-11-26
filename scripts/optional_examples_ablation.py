"""One-run Qwen3-8B ablation: 0/1/4 examples, P2S and direct few-shot.

Reuses the paper-ablation primitives, not its broad experiment scheduler.
The queue takes GPU0 after the Qwen8B seed-initialization campaign finishes.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from scripts import paper_ablations as paper
from prompt2skill.ablation import OverlapIndex, digest, read_json, split_pool, write_json
from prompt2skill.baselines.domain_skills import bind_config
from scripts.model_extension import Campaign, wait_for_gpu
from scripts.monitor_domain_baselines import active_process

CONFIG = ROOT / "configs/optional_examples.json"
OUT = ROOT / "runs/optional-examples"


def validate_config(cfg):
    if (cfg["tasks"] != ["searchqa", "squad"] or cfg["seeds"] != [0]
            or cfg["example_counts"] != [0, 1, 4]
            or cfg["solver_model"] != "Qwen/Qwen3-8B"
            or cfg["audit_size"] != 0 or cfg["quality_audit_size"] != 0):
        raise ValueError("Configuration exceeds the authorized single-run example ablation")
    if cfg["proxy_spend_ceiling_usd"] > 1450:
        raise ValueError("The existing proxy budget ceiling must be preserved")


def plan(cfg):
    validate_config(cfg)
    return [{"task": task, "seed": 0, "examples": k,
             "arm": "full" if k == 0 else f"examples_{k}"}
            for task in cfg["tasks"] for k in cfg["example_counts"]]


def validate_demos(task, demos):
    if len(demos) != 4:
        raise ValueError("Exactly four frozen demonstrations are required")
    blocked = OverlapIndex(paper.test_inputs(task))
    for demo in demos:
        if (not demo.get("input") or not demo.get("answers")
                or not all(isinstance(a, str) and a.strip() for a in demo["answers"])
                or not demo.get("source", "").endswith("/train")
                or blocked.overlaps(demo)):
            raise ValueError("Invalid, duplicate, or test-overlapping demonstration")
        if task == "squad" and (not demo.get("context") or
                not all(a in demo["context"] for a in demo["answers"])):
            raise ValueError("SQuAD demonstration answer must occur in its full passage")
        blocked.add(demo)


def freeze_inputs(cfg, out):
    """Reuse only previously sampled train examples, with explicit provenance."""
    validate_config(cfg)
    out.mkdir(parents=True, exist_ok=True)
    bind_config(out / "campaign.json", cfg)
    for task, source in cfg["demonstrations"].items():
        rows = read_json(ROOT / source["path"])
        if digest(rows) != source["sha256"]:
            raise ValueError("Frozen demonstration source changed")
        demos = rows[:4]
        validate_demos(task, demos)
        folder = out / "artifacts" / task / "rep0"
        bind_config(folder / "demonstration-source.json", source)
        path = folder / "demonstrations.json"
        if path.exists() and read_json(path) != demos:
            raise ValueError("Existing demonstration records changed")
        write_json(path, demos)
    files = [Path(__file__).resolve(), ROOT / "scripts/paper_ablations.py",
             ROOT / "prompt2skill/ablation.py", ROOT / "scripts/closedloop_auto.py",
             ROOT / "prompt2skill/llm_bridge.py"]
    benchmarks = [ROOT / "data/squad-test.json",
                  ROOT / "third_party/skillopt_data/searchqa_split/test/items.json"]
    bind_config(out / "manifest.json", {
        "config": cfg, "code": {str(p.relative_to(ROOT)): digest(p.read_text()) for p in files},
        "test_input_artifacts": {str(p.relative_to(ROOT)): digest(read_json(p)) for p in benchmarks},
        "reused_artifacts": "Only the first four previously sampled train demonstrations; no old specifications, pools, or optimized skills.",
    })


def status(cfg, out):
    rows = plan(cfg)
    optimized = sum((out / "runs" / r["task"] / "rep0" / r["arm"] / "selection.json").exists() for r in rows)
    evaluated = sum((out / "runs" / r["task"] / "rep0" / r["arm"] / "evaluation.json").exists() for r in rows)
    fewshot = sum((out / "fewshot" / r["task"] / "rep0" / f"k{r['examples']}.json").exists() for r in rows)
    return {"optimized": optimized, "optimization_total": 6, "p2s_evaluated": evaluated,
            "direct_evaluated": fewshot, "completed": evaluated + fewshot, "expected": 12}


def report(cfg, out):
    rows = []
    for r in plan(cfg):
        for method, path in [
            ("P2S", out / "runs" / r["task"] / "rep0" / r["arm"] / "evaluation.json"),
            ("Direct", out / "fewshot" / r["task"] / "rep0" / f"k{r['examples']}.json")]:
            value = read_json(path) if path.exists() else None
            costs = [read_json(p) for p in (out / "costs" / r["task"] / method / f"k{r['examples']}").glob("*.json")
                     if not p.name.endswith(".start.json")]
            rows.append({**r, "method": method, "score": value["score"] if value else None,
                         "n": value["n"] if value else None,
                         "input_tokens": sum(c["input_tokens"] for c in costs),
                         "output_tokens": sum(c["output_tokens"] for c in costs),
                         "ledger_usd": sum(c["ledger_usd"] for c in costs)})
    write_json(out / "results.json", rows)
    write_json(out / "progress.json", status(cfg, out))
    lines = ["| Benchmark | Examples | Direct | P2S |", "|---|---:|---:|---:|"]
    for r in plan(cfg):
        values = [next(x["score"] for x in rows if x["task"] == r["task"]
                       and x["examples"] == r["examples"] and x["method"] == m)
                  for m in ("Direct", "P2S")]
        cells = ["—" if v is None else f"{100*v:.1f}%" for v in values]
        lines.append(f"| {r['task']} | {r['examples']} | " + " | ".join(cells) + " |")
    lines += ["", "Qwen3-8B; one run per condition. No across-run standard deviation.",
              "P2S receives examples during specification and skill construction; its target evaluation adds no demonstration block.",
              "Direct prompting receives the same nested training examples at inference. Missing cells are pending or failed; see run status.",
              "", "| Benchmark | Examples | Method | Input tokens¹ | Output tokens¹ |",
              "|---|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['examples']} | {r['method']} | {r['input_tokens']:,} | {r['output_tokens']:,} |")
    lines += ["", "¹ Completed stages only. P2S totals include acquisition, optimization, and inference; direct totals are inference only.",
              "Stage-specific costs and raw model calls are archived under runs/optional-examples/.", ""]
    (ROOT / "paper/optional_examples_table.md").write_text("\n".join(lines))
    if any(r["score"] is not None for r in rows):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
        for ax, task in zip(axes, cfg["tasks"]):
            for method in ("Direct", "P2S"):
                points = [r for r in rows if r["task"] == task and r["method"] == method and r["score"] is not None]
                if points:
                    ax.plot([r["examples"] for r in points], [100*r["score"] for r in points], marker="o", label=method)
            ax.set(title={"searchqa": "SearchQA", "squad": "SQuAD"}[task], xlabel="Input–output examples", ylabel="Accuracy (%)", xticks=[0, 1, 4])
            if ax.lines:
                ax.legend(frameon=False)
        fig.tight_layout()
        folder = ROOT / "figures/optional_examples"
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"example_count.{ext}", dpi=200)
        plt.close(fig)
    return status(cfg, out)


class ExampleExperiment(paper.Experiment):
    def progress(self, **values):
        write_json(self.out / "status.json", {"status": "running", "updated_at": time.time(), **values})
        print(json.dumps(values), flush=True)

    def measured(self, task, method, k, stage, function):
        path = self.out / "costs" / task / method / f"k{k}" / f"{stage}.json"
        start = path.with_name(stage + ".start.json")
        ledger = self.session.ledger.path
        if not start.exists():
            write_json(start, {"ledger_offset": ledger.stat().st_size if ledger.exists() else 0})
        value = function()
        if not path.exists():
            with ledger.open("rb") as handle:
                handle.seek(read_json(start)["ledger_offset"])
                events = [json.loads(line) for line in handle if line.strip()]
            write_json(path, {"input_tokens": sum(e.get("in_tok", 0) for e in events),
                             "output_tokens": sum(e.get("out_tok", 0) for e in events),
                             "ledger_usd": sum(e.get("usd", 0) for e in events), "calls": len(events)})
        return value

    def fewshot(self, task, seed, k):
        path = self.out / "fewshot" / task / "rep0" / f"k{k}.json"
        if path.exists():
            return read_json(path)
        demos = self.demos(task, seed)[:k]
        tc = self.cfg["tasks_config"][task]
        prompt = tc["prompt"] + " Put the final answer inside <answer></answer> tags."
        preds = self.session.evaluate(prompt, paper.test_items(task, tc["test_n"]),
            f"fewshot/{task}/{digest(demos)}", mode=tc["test_metric"],
            max_tokens=tc["test_max_tokens"], demos=demos)
        result = {"task": task, "examples": k, "demo_hash": digest(demos),
                  "score": sum(p["ok"] for p in preds)/len(preds), "n": len(preds), "predictions": preds}
        write_json(path, result)
        return result

    def terminal(self, task, seed, arm):
        folder = self.out / "runs" / task / "rep0" / arm
        path = folder / "evaluation.json"
        if path.exists():
            return read_json(path)
        selection = read_json(folder / "selection.json")
        tc = self.cfg["tasks_config"][task]
        preds = self.session.evaluate(selection["skill"], paper.test_items(task, tc["test_n"]),
            f"test/{task}/{arm}/{digest(selection['skill'])}", mode=tc["test_metric"],
            max_tokens=tc["test_max_tokens"])
        result = {"task": task, "arm": arm, "skill_sha256": digest(selection["skill"]),
                  "score": sum(p["ok"] for p in preds)/len(preds), "n": len(preds),
                  "demonstration_block_at_inference": False, "predictions": preds}
        write_json(path, result)
        return result

    def acquire(self, task, k, arm):
        demos = self.demos(task, 0)
        spec = self.specification(task, 0, k, demos)
        path = self.out / "artifacts" / task / "rep0" / f"split-{arm}.json"
        if not path.exists():
            items = self.retrieval(task, 0, k, spec, demos)
            write_json(path, split_pool(items, self.cfg, 1700))
        return spec, read_json(path)

    def run(self):
        # Freeze all skills before reading target labels. Baseline scores and
        # test outcomes never influence examples, acquisition, or selection.
        for row in plan(self.cfg):
            task, k, arm = row["task"], row["examples"], row["arm"]
            try:
                self.progress(stage="acquisition", task=task, examples=k)
                spec, split = self.measured(task, "P2S", k, "acquisition", lambda: self.acquire(task, k, arm))
                self.measured(task, "P2S", k, "optimization", lambda: self.optimize(task, 0, arm, spec, split))
            except paper.AcquisitionFailure as exc:
                write_json(self.out / "failures" / f"{task}-k{k}.json", {"reason": str(exc)})
            report(self.cfg, self.out)
        for row in plan(self.cfg):
            task, k, arm = row["task"], row["examples"], row["arm"]
            if (self.out / "runs" / task / "rep0" / arm / "selection.json").exists():
                self.progress(stage="p2s_evaluation", task=task, examples=k)
                self.measured(task, "P2S", k, "inference", lambda: self.terminal(task, 0, arm))
            self.progress(stage="direct_evaluation", task=task, examples=k)
            self.measured(task, "Direct", k, "inference", lambda: self.fewshot(task, 0, k))
            report(self.cfg, self.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cfg, out = read_json(args.config), args.out.resolve()
    if args.report:
        print(json.dumps(report(cfg, out)))
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_inputs(cfg, out)
        report(cfg, out)
        server = Campaign(cfg, out)
        if not args.watch:
            server.status("prepared", **status(cfg, out))
            return
        previous = ROOT / cfg["start_after_campaign"]
        server.status("waiting_for_campaign", campaign=str(previous))
        while True:
            path = previous / "status.json"
            state = read_json(path) if path.exists() else {}
            if state.get("status") == "complete":
                break
            if state.get("status") in {"incomplete", "paused_for_budget"}:
                server.status("blocked", reason="prerequisite campaign did not complete")
                return
            time.sleep(15)
        prior = read_json(previous / "server-process.json")
        bind_config(out / "prior-server.json", prior)
        own = out / "server-process.json"
        if own.exists() and active_process(read_json(own)):
            server.status("blocked", reason="previous optional-examples server is still active")
            return
        try:
            wait_for_gpu(server, prior)
            server.status("starting_model", model=cfg["solver_model"])
            server.start_server(cfg["models"][0])
            experiment = ExampleExperiment(out, cfg)
            experiment.session.guard()
            experiment.run()
            progress = report(cfg, out)
            server.status("complete" if progress["completed"] == 12 else "incomplete", **progress)
        except paper.BudgetPause as exc:
            server.status("paused_for_budget", reason=str(exc))
        except Exception as exc:
            server.status("blocked", reason=type(exc).__name__)
            raise
        finally:
            server.stop_server()


if __name__ == "__main__":
    main()
