"""Official SkillOpt v0.2.0 on the frozen reviewer-pilot proxy pools.

Only the dataset/rollout adapter and API transport are supplied here. The
native trainer, reflection, merging, edit ranking, patching and gate are
unchanged. All solver adaptation calls share a 7,400-evaluation ceiling.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PILOT = ROOT / "runs/reviewer-seed-envelope-repair"
OUT = ROOT / "runs/reviewer-skillopt"
sys.path[:0] = [str(OUT / "upstream"), str(ROOT / "runs/reviewer-comparisons/source")]
from scripts import reviewer_comparisons as base
from skillopt.config import flatten_config, load_config
from skillopt.datasets.base import SplitDataLoader
from skillopt.envs.base import EnvAdapter
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.model import azure_openai as transport

base.ROOT, base.OUT = ROOT, OUT


class SolverBudgetReached(BaseException):
    pass


class CampaignHalt(BaseException):
    pass


def prepare():
    cfg = base.read(PILOT / "config.json")
    cfg.update(protocol="official-skillopt-matched-solver-budget-v1", max_solver_evaluations=7400,
               max_hours=3, skillopt_version="0.2.0",
               upstream_commit="e4ea6a6771e797ef820cdd8bfea64c57e0481065",
               budget_matching="7,400 solver evaluations per task; editor tokens and dollars reported separately")
    base.freeze(OUT / "config.json", cfg)
    for task in cfg["tasks"]:
        split = base.read(PILOT / "data" / task / "proxy/split.json")
        validation = [row for batch in split["acceptance"] for row in batch] + split["validation"]
        for name, items in [("train", split["train"]), ("val", validation), ("test", [])]:
            base.freeze(OUT / "data" / task / name / "items.json", items)
        base.freeze(OUT / "data" / task / "manifest.json", {
            "original_split_sha256": base.digest(split), "train_n": 850, "validation_n": 750,
            "training_ids": [r["id"] for r in split["train"]], "validation_ids": [r["id"] for r in validation],
            "target_labels_in_trainer": False, "same_pool_as_native_gepa": True})
        seed = base.read(PILOT / "skills" / task / "gpt55_one_shot.json")["skill"]
        seed_path = OUT / "seeds" / (task + ".md")
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        if seed_path.exists():
            assert seed_path.read_text() == seed
        else:
            seed_path.write_text(seed)
        native = flatten_config(load_config(str(OUT / "upstream/configs/searchqa/default.yaml")))
        native.update(env="reviewer_qa", skill_init=str(seed_path), out_root=str(OUT / "optimization" / task),
                      split_dir=str(OUT / "data" / task), split_mode="split_dir", train_size=850,
                      seed=0, split_seed=0, optimizer_model=cfg["author_model"], target_model=cfg["solver_model"],
                      sel_env_num=750, eval_test=False, analyst_workers=4,
                      reasoning_effort="", max_solver_evaluations=cfg["max_solver_evaluations"])
        base.freeze(OUT / "native-configs" / (task + ".json"), native)
    base.freeze(OUT / "protocol.json", {
        "user_instruction": "Compare SkillOpt; match solver evaluations and report editor tokens and cost separately.",
        "solver_cap_per_task": 7400, "cap_includes": "training, native selection, slow/meta rollouts; target test reported separately",
        "native_defaults": "batch 40, reflection minibatch 8, merge batch 8, patch updates, cosine edit budget 4 to 2, strict hard-score gate, up to four epochs; stop before a step cannot fit training plus full validation",
        "pool": "850 reflection/train plus all 750 non-training proxy items for native validation",
        "final_skill": "official trainer's saved best_skill.md; no external terminal selector or Direct fallback",
        "transport": "same GPT-5.5 editor and omitted reasoning_effort as reviewer pilot; official per-stage completion limits retained; all requests/tokens/cost headers cached",
        "seed_limitation": "Reuses the same normalized one-shot seed, including its known output-format weakness, for comparability with the existing pilot.",
        "author_workers": 4, "target_tests_after_all_skills_frozen": True,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return cfg


def verify_sources():
    for path, expected in base.read(OUT / "upstream-manifest.json")["files"].items():
        assert hashlib.sha256((OUT / "upstream" / path).read_bytes()).hexdigest() == expected, path
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == base.read(OUT / "protocol.json")["driver_sha256"]


class EditorTransport:
    def __init__(self, session, task):
        self.session, self.task = session, task

    def __call__(self, system, user, max_completion_tokens=16384, retries=5,
                 stage="optimizer", reasoning_effort=None, timeout=None):
        from openai import BadRequestError, RateLimitError
        request = {"model": self.session.cfg["author_model"], "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_completion_tokens, "reasoning_effort": None,
            "stage": stage, "task": self.task}
        path = OUT / "editor-calls" / (base.digest(request) + ".json")
        if path.exists():
            record = base.read(path)
            assert record["request"] == request
            usage = record["usage"]
            transport.tracker.record(stage, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            return record["response"], usage
        field = "max_completion_tokens"
        for attempt in range(20):
            base.enabled()
            try:
                self.session.guard()
            except base.BudgetPause as exc:
                raise CampaignHalt(str(exc)) from None
            try:
                response = self.session.author.chat.completions.with_raw_response.create(
                    model=request["model"], messages=request["messages"], **{field: max_completion_tokens})
                parsed = response.parse()
                usage = parsed.usage.model_dump() if parsed.usage else {}
                cost = response.headers.get("x-litellm-response-cost")
                try:
                    cost = float(cost) if cost is not None else None
                except ValueError:
                    cost = None
                record = {"request": request, "response": parsed.choices[0].message.content or "", "usage": usage,
                          "reported_cost_usd": cost, "finish_reason": parsed.choices[0].finish_reason, "at": time.time()}
                base.write(path, record)
                transport.tracker.record(stage, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
                return record["response"], usage
            except RateLimitError as exc:
                delay = base.rate_limit_delay(getattr(getattr(exc, "response", None), "headers", {}), attempt)
                base.write(OUT / "retry-status.json", {"task": self.task, "stage": stage, "request_hash": path.stem,
                    "attempt": attempt + 1, "delay_seconds": delay, "retry_at": time.time() + delay})
                if attempt == 19:
                    raise CampaignHalt("Persistent editor rate limit") from None
                base.interruptible_delay(delay)
            except BadRequestError as exc:
                if field == "max_completion_tokens" and "max_completion_tokens" in str(exc):
                    field = "max_tokens"
                    continue
                raise CampaignHalt("Editor request rejected; hash " + path.stem) from None
            except Exception as exc:
                if attempt == 19:
                    raise CampaignHalt("Editor transport failed: " + type(exc).__name__) from None
                base.interruptible_delay(min(60, 2 ** (attempt + 1)))
        raise CampaignHalt("Editor retry limit")


class PilotAdapter(EnvAdapter):
    def __init__(self, task, session, cfg, root=None):
        self.task, self.session, self.native = task, session, cfg
        self.root = Path(root or cfg["out_root"])
        self.analyst_workers, self.failure_only = cfg["analyst_workers"], cfg["failure_only"]
        self.minibatch_size, self.edit_budget = cfg["minibatch_size"], cfg["edit_budget"]
        self.loader = SplitDataLoader(split_dir=cfg["split_dir"], split_mode="split_dir", seed=cfg["seed"])
        self.ledger_path = self.root / "solver-ledger.json"
        self.ledger = base.read(self.ledger_path) if self.ledger_path.exists() else {}

    @property
    def used(self):
        return sum(x["n"] for x in self.ledger.values())

    @property
    def _env_name(self):
        return "searchqa" if self.task == "searchqa" else ""

    def setup(self, cfg):
        super().setup(cfg)
        self.loader.setup(cfg)

    def get_dataloader(self):
        return self.loader

    def build_env_from_batch(self, batch, **kwargs):
        if batch.split not in ["train", "val", "valid_seen", "selection"]:
            raise CampaignHalt("Target split forbidden inside optimizer")
        return list(batch.payload or [])

    def build_train_env(self, batch_size, seed, **kwargs):
        return self.build_env_from_batch(self.loader.build_train_batch(batch_size, seed))

    def build_eval_env(self, env_num, split, seed, **kwargs):
        return self.build_env_from_batch(self.loader.build_eval_batch(env_num, split, seed))

    def get_task_types(self):
        return [self.task]

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        items = list(env_manager)
        key = str(Path(out_dir).relative_to(self.root))
        reservation = {"n": len(items), "skill_hash": base.digest(skill_content), "ids": [x["id"] for x in items]}
        path = Path(out_dir) / "reviewer-results.json"
        if key in self.ledger:
            assert self.ledger[key] == reservation
        else:
            extra = self.native["sel_env_num"] if kwargs.get("use_eval_feedback") else 0
            if self.used + len(items) + extra > self.native["max_solver_evaluations"]:
                raise SolverBudgetReached()
            self.ledger[key] = reservation
            base.write(self.ledger_path, self.ledger)
        if path.exists():
            return base.read(path)["results"]
        base.status("skillopt_rollout", task=self.task, native_path=key,
                    solver_evaluations_reserved=self.used, cap=self.native["max_solver_evaluations"])
        preds = self.session.evaluate(self.task, skill_content, items, f"skillopt/{self.task}/{key}")
        results = []
        for item, pred in zip(items, preds):
            result = {"id": item["id"], "hard": int(pred["ok"]), "soft": pred["f1"],
                "task_type": self.task, "task_description": item["input"], "n_turns": 1,
                "reference_text": "Accepted answers: " + json.dumps(item["answers"]),
                "fail_reason": "" if pred["ok"] else "Answer did not satisfy the task scorer."}
            conversation = [{"role": "user", "content": item["input"]}, {"role": "assistant", "content": pred["response"]}]
            base.write(Path(out_dir) / "predictions" / item["id"] / "conversation.json", conversation)
            results.append(result)
        base.freeze(path, {"results": results, "predictions": preds, "reservation": reservation})
        return results


def optimize(session, task):
    path = OUT / "skills" / task / "skillopt_proxy.json"
    if path.exists():
        return
    cfg = base.read(OUT / "native-configs" / (task + ".json"))
    adapter = PilotAdapter(task, session, cfg)
    transport.chat_optimizer = EditorTransport(session, task)
    reason = "native_training_complete"
    try:
        ReflACTTrainer(dict(cfg), adapter).train()
    except SolverBudgetReached:
        reason = "solver_budget"
    root = Path(cfg["out_root"])
    best = root / "best_skill.md"
    if not best.exists():
        raise RuntimeError("Native trainer has not saved a best skill; refusing external fallback")
    base.freeze(path, {"skill": best.read_text(), "selection_policy": "official_skillopt_best_skill",
        "native_best_path": str(best.relative_to(ROOT)), "solver_evaluations": adapter.used,
        "solver_cap": cfg["max_solver_evaluations"], "stop_reason": reason,
        "external_selection_rollouts": 0, "upstream_commit": session.cfg["upstream_commit"]})
    assert adapter.used <= cfg["max_solver_evaluations"]


def terminal(session, task, cfg):
    assert all((OUT / "skills" / t / "skillopt_proxy.json").exists() for t in cfg["tasks"])
    path = OUT / "evaluations" / task / "skillopt_proxy.json"
    if path.exists():
        return
    base.status("terminal_evaluation", task=task, arm="skillopt_proxy")
    source = ROOT / ("data/squad-test.json" if task == "squad" else "third_party/skillopt_data/searchqa_split/test/items.json")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == base.read(PILOT / "evaluations" / task / "p2s_proxy.json")["test_sha256"]
    items = []
    for row in base.read(source):
        item = base.convert(row, task, {"split": "test"})
        item["id"] = item["benchmark_id"] = str(row["id"])
        items.append(item)
    skill = base.read(OUT / "skills" / task / "skillopt_proxy.json")["skill"]
    preds = session.evaluate(task, skill, items, f"test/{task}/skillopt_proxy", test=True)
    base.freeze(path, {"task": task, "arm": "skillopt_proxy", "n": len(items), "predictions": preds,
        "em": sum(p["ok"] for p in preds) / len(preds), "f1": sum(p["f1"] for p in preds) / len(preds),
        "test_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "skill_sha256": base.digest(skill),
        "config_sha256": base.digest(cfg)})


def report(cfg):
    calls = [base.read(p) for p in (OUT / "editor-calls").glob("*.json")]
    accounting = {}
    for task in cfg["tasks"]:
        records = [c for c in calls if c["request"]["task"] == task]
        costs = [c["reported_cost_usd"] for c in records if c.get("reported_cost_usd") is not None]
        accounting[task] = {"calls": len(records), "prompt_tokens": sum(c["usage"].get("prompt_tokens", 0) for c in records),
            "completion_tokens": sum(c["usage"].get("completion_tokens", 0) for c in records),
            "reported_cost_usd": sum(costs) if len(costs) == len(records) and records else None,
            "cost_header_coverage": len(costs), "unique_successful_requests_only": True}
    base.write(OUT / "editor-accounting.json", accounting)
    lines = ["# SkillOpt with matched solver-evaluation budget", "",
        "Qwen3-8B, GPT-5.5 editor, one run per task. All methods have a maximum 7,400 adaptation solver evaluations per task; editor tokens and dollars are reported separately. Test inference is outside the adaptation allowance for every method.", "",
        "Official SkillOpt v0.2.0 is pinned to e4ea6a6771e797ef820cdd8bfea64c57e0481065. It uses the same normalized initial skill and the same 1,600 proxy items, split into 850 train and 750 native validation items. Its native trainer exports best_skill.md, with no additional selector. The known one-shot seed-format weakness remains shared with the existing pilot.", "",
        "| Method | SearchQA EM (%) | SQuAD EM (%) | SQuAD F1 (%) |", "|---|---:|---:|---:|"]
    for arm, label in [("p2s_proxy", "P2S/proxy, original pilot"), ("p2s_tie", "P2S/proxy, standalone tie order"), ("gepa_proxy", "Native GEPA/proxy"), ("skillopt_proxy", "Native SkillOpt/proxy")]:
        cells = []
        for task, metric in [("searchqa", "em"), ("squad", "em"), ("squad", "f1")]:
            if arm == "p2s_tie":
                p = (ROOT / "runs/reviewer-tie-order-control/evaluations/squad/p2s_proxy.json") if task == "squad" else PILOT / "evaluations/searchqa/p2s_proxy.json"
            else:
                p = (OUT if arm == "skillopt_proxy" else PILOT) / "evaluations" / task / (arm + ".json")
            cells.append(f"{100 * base.read(p)[metric]:.2f}" if p.exists() else "pending")
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += ["", "| SkillOpt task | Adaptation solver evaluations | Editor input tokens | Editor output tokens | Reported editor cost ($) |", "|---|---:|---:|---:|---:|"]
    for task in cfg["tasks"]:
        path = OUT / "skills" / task / "skillopt_proxy.json"
        n = base.read(path)["solver_evaluations"] if path.exists() else "pending"
        a = accounting[task]; cost = f"{a['reported_cost_usd']:.4f}" if a["reported_cost_usd"] is not None else "unavailable/pending"
        lines.append(f"| {task} | {n} | {a['prompt_tokens']} | {a['completion_tokens']} | {cost} |")
    lines += ["", "Equal maximum allocation does not imply equal actual use. The guard reserves a complete training batch and validation call before starting a step. Native cache hits and unchanged edits can reduce validation usage. Native epoch-level slow/meta features remain enabled, but may not be reached before the budget ends. Cost is taken from the proxy's response-cost header when available; missing headers are not replaced by invented prices.", ""]
    (ROOT / "paper/reviewer_skillopt.md").write_text("\n".join(lines))


def run(cfg):
    with (OUT / ".worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server = None
        try:
            base.enabled()
            settings = base.read(PILOT / "server-process.json")
            env = os.environ.copy()
            for key in list(env):
                if key.endswith("API_KEY"):
                    env.pop(key)
            env.update(CUDA_VISIBLE_DEVICES=str(settings["gpu"]), HF_HUB_OFFLINE="1")
            with (OUT / "server.log").open("a") as log:
                server = subprocess.Popen(settings["command"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            base.write(OUT / "server-process.json", {"pid": server.pid, "command": settings["command"], "gpu": settings["gpu"], "owns_server": True})
            base.status("server_starting")
            for _ in range(90):
                base.enabled()
                if server.poll() is not None:
                    raise RuntimeError("Local solver server exited")
                try:
                    with urllib.request.urlopen(cfg["solver_url"] + "/models", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("Local solver readiness timed out")
            session = base.Session(cfg)
            for task in cfg["tasks"]:
                session.guard()
                base.write(OUT / (task + "-spend-start.json"), base.read(OUT / "spend-check.json"))
                optimize(session, task)
                report(cfg)
            base.freeze(OUT / "optimization.complete.json", {"tasks": cfg["tasks"], "skills": {
                t: base.digest(base.read(OUT / "skills" / t / "skillopt_proxy.json")) for t in cfg["tasks"]}})
            for task in cfg["tasks"]:
                terminal(session, task, cfg)
                report(cfg)
            base.status("complete", evaluations=2)
        except (CampaignHalt, base.BudgetPause) as exc:
            base.status("paused", reason=str(exc))
        except BaseException as exc:
            base.status("failed", error_type=type(exc).__name__)
            raise
        finally:
            report(cfg)
            if server is not None and server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "report"])
    args = parser.parse_args()
    config = prepare()
    verify_sources()
    if args.command == "run":
        run(config)
    else:
        report(config)
        print(json.dumps({"prepared": True, "tasks": config["tasks"], "solver_cap_per_task": 7400}))
