"""Official SkillOpt v0.2.0 on archived P2S proxy pools for AIME and SpreadsheetBench.

Extends the Table 2 matched-budget comparison (scripts/reviewer_skillopt.py).
Only the data/rollout adapter and editor transport are supplied here; the native
trainer, reflection, merging, ranking, patching and gate are unchanged.

Each run reuses one archived P2S run: its retained reflection and frozen
validation pools, its initial skill, its solver call settings, and a cap equal to
the solver rollouts that P2S run recorded. Test evaluation uses the unchanged
evaluators behind the main-table P2S rows.

Usage:
  reviewer_skillopt_extend.py prepare
  reviewer_skillopt_extend.py optimize <run>   # aime-r1 | aime-r2 | aime-r3 | sb
  reviewer_skillopt_extend.py test <run> [--rep N]
  reviewer_skillopt_extend.py report
Environment: P2S_AGENT_BASE_URL/P2S_AGENT_API_KEY (editor), AIME_SOLVER_URL,
SB_SOLVER_URL. Credentials are never serialized.
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/reviewer-skillopt-extend"
UPSTREAM_CAMPAIGN = ROOT / "runs/reviewer-skillopt"
UPSTREAM = UPSTREAM_CAMPAIGN / "upstream"
SCOPE = "reviewer-skillopt-extend-v1"
PY = sys.executable
sys.path[:0] = [str(UPSTREAM), str(ROOT), str(ROOT / "scripts"),
                str(ROOT / "third_party/Trace2Skill"), str(ROOT / "third_party/Trace2Skill/src")]

EDITOR_MODEL = "gpt-5.5"
SKILLOPT_VERSION = "0.2.0"
UPSTREAM_COMMIT = "e4ea6a6771e797ef820cdd8bfea64c57e0481065"
AIME_MAX_TOKENS = 7000  # closedloop_auto.solve in numeric mode
SB_MAX_TURNS = 40       # closedloop_sb.eval_sb and test_eval_skill.py
RUNS = {
    "aime-r1": {"task": "aime", "source": "work/loop-math-8b-rgpt", "seed": 0,
                "p2s_eval": "runs/math-evals/math-autoloop-8b-rgpt.json"},
    "aime-r2": {"task": "aime", "source": "work/loop-math-8b-rgpt-rep2", "seed": 1,
                "p2s_eval": "runs/math-evals/math-autoloop-8b-rgpt-r2.json"},
    "aime-r3": {"task": "aime", "source": "work/loop-math-8b-rgpt-rep3", "seed": 2,
                "p2s_eval": "runs/math-evals/math-autoloop-8b-rgpt-r3.json"},
    "sb": {"task": "sb", "source": "work/loop-sb0", "seed": 0,
           "p2s_eval": "runs/sb-test-evals/test_eval/sb-draft.json"},
}
SOLVER = {"aime": "Qwen/Qwen3-8B", "sb": "Qwen/Qwen3-32B"}
NATIVE_CONFIG = {"aime": "configs/livemathematicianbench/default.yaml",
                 "sb": "configs/spreadsheetbench/default.yaml"}
P2S_SB_EVALS = ["runs/sb-test-evals/test_eval/sb-draft.json",
                "runs/sb-test-evals/test_eval/sb-draft-r2.json",
                "runs/sb-test-evals/test_eval/sb-draft-r3.json"]
# The comparator cannot parse this task's answer range ("b2b"); every P2S spreadsheet
# evaluation reports it as the single error, and the paper scores the other 279 tasks.
SB_KNOWN_UNSCORABLE = {"130-9"}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def freeze(path, obj):
    if Path(path).exists():
        if read(path) != obj:
            raise RuntimeError(f"Frozen artifact changed: {path}")
    else:
        write(path, obj)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enabled():
    stop = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if stop.exists() and SCOPE not in read(stop).get("allowed_campaigns", []):
        raise RuntimeError("Campaign is not enabled in runs/EXPERIMENTS_STOPPED.json")
    if (OUT / "STOP").exists():
        raise RuntimeError("STOP file present")


def status(run, phase, **details):
    write(OUT / "runs" / run / "status.json", {"phase": phase, "at": time.time(), **details})
    print(json.dumps({"run": run, "phase": phase, **details}), flush=True)


def skill_body(path):
    from prompt2skill.operators.gepa_op import _split_frontmatter
    return _split_frontmatter(Path(path).read_text(encoding="utf-8"))[1]


def p2s_solver_rollouts(source):
    rows = [json.loads(line) for line in (ROOT / source / "budget.jsonl").read_text().splitlines() if line.strip()]
    return sum(1 for row in rows if row.get("kind") == "rollout")


# ---------- preparation ----------

def prepare_run(run):
    spec = RUNS[run]
    task, source = spec["task"], ROOT / spec["source"]
    state = read(source / "state.json")
    rdir = OUT / "runs" / run
    if task == "aime":
        assert state["spec"]["match_mode"] == "numeric"
        seed = state["spec"]["seed_skill"]
        assert seed.strip() == skill_body(source / "seed_skill/SKILL.md").strip()
        train = [{"id": f"train-{i:04d}", "input": r["input"], "answers": r["answers"], "task_type": "aime"}
                 for i, r in enumerate(state["train"])]
        val = [{"id": f"val-{i:03d}", "input": r["input"], "answers": r["answers"], "task_type": "aime"}
               for i, r in enumerate(state["frozen_val"])]
        seed_note = "P2S initial skill (spec-derived seed); identical across the three archived P2S runs"
    else:
        # P2S's loop starts from the data-informed draft; the paper's P2S row ships that draft.
        seed = state["skill"]
        assert not state["accepted"]
        assert seed.strip() == skill_body(source / "skills/fsel-draft/SKILL.md").strip()
        tasks = {d["id"]: d for d in read(source / "pool/dataset.json")}
        convert = lambda tid: {"id": tid, "input": tasks[tid]["instruction"],
                               "instruction": tasks[tid]["instruction"], "task_type": "other"}
        train, val = [convert(t) for t in state["train"]], [convert(t) for t in state["frozen_val"]]
        seed_note = "P2S loop's initial incumbent (data-informed draft), which P2S ships"
    assert not {r["input"] for r in train} & {r["input"] for r in val}
    for name, items in [("train", train), ("val", val), ("test", [])]:
        freeze(rdir / "data" / name / "items.json", items)
    seed_path = rdir / "seed.md"
    if seed_path.exists():
        assert seed_path.read_text() == seed
    else:
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        seed_path.write_text(seed)
    cap = p2s_solver_rollouts(spec["source"])
    from skillopt.config import flatten_config, load_config
    native = flatten_config(load_config(str(UPSTREAM / NATIVE_CONFIG[task])))
    native.update(env="spreadsheetbench" if task == "sb" else "reviewer_aime",
                  skill_init=str(seed_path), out_root=str(rdir / "optimization"),
                  split_dir=str(rdir / "data"), split_mode="split_dir", train_size=len(train),
                  seed=spec["seed"], split_seed=0, optimizer_model=EDITOR_MODEL,
                  target_model=SOLVER[task], sel_env_num=len(val), eval_test=False,
                  analyst_workers=8, reasoning_effort="", max_solver_evaluations=cap)
    freeze(rdir / "native-config.json", native)
    freeze(rdir / "manifest.json", {
        "run": run, "task": task, "p2s_source": spec["source"],
        "p2s_state_sha256": file_sha256(source / "state.json"),
        "p2s_budget_sha256": file_sha256(source / "budget.jsonl"),
        "p2s_solver_rollouts": cap, "solver_cap": cap, "solver_model": SOLVER[task],
        "editor_model": EDITOR_MODEL, "skillopt_seed": spec["seed"],
        "train_n": len(train), "validation_n": len(val), "initial_skill": seed_note,
        "initial_skill_sha256": hashlib.sha256(seed.encode()).hexdigest(),
        "native_config": NATIVE_CONFIG[task], "target_labels_in_trainer": False,
        "solver_settings": ({"system": "skill", "temperature": 0.0, "seed": 0, "max_tokens": AIME_MAX_TOKENS,
                             "thinking": False, "scorer": "closedloop_auto.matches(numeric)"}
                            if task == "aime" else
                            {"harness": "T2SLocalExecutor", "max_turns": SB_MAX_TURNS, "temperature": 0.7,
                             "thinking": False, "scorer": "spreadsheetbench_support.compare_workbooks"}),
        "p2s_eval": spec["p2s_eval"]})


def prepare():
    manifest = read(UPSTREAM_CAMPAIGN / "upstream-manifest.json")
    for path, expected in manifest["files"].items():
        assert file_sha256(UPSTREAM / path) == expected, path
    freeze(OUT / "protocol.json", {
        "scope": SCOPE, "skillopt_version": SKILLOPT_VERSION, "upstream_commit": UPSTREAM_COMMIT,
        "upstream_manifest_sha256": file_sha256(UPSTREAM_CAMPAIGN / "upstream-manifest.json"),
        "user_instruction": "Extend the Table 2 matched-budget SkillOpt comparison to AIME and SpreadsheetBench; run only SkillOpt, reusing archived P2S runs.",
        "budget_matching": "Per run, SkillOpt solver evaluations are capped at the solver rollouts recorded by the paired P2S run (training, native validation, slow/meta rollouts). Editor tokens and reported dollars are reported separately; no dollar cap.",
        "final_skill": "official trainer's best_skill.md; no external selector or fallback",
        "editor_transport": "GPT-5.5 via the same proxy, reasoning_effort omitted, official per-stage completion limits",
        "aime": "Qwen3-8B; three runs paired with the three archived P2S runs (identical pools and seed skill; SkillOpt seeds 0/1/2; separate editor caches); generic analyst prompts because the native math prompts target multiple-choice theorem questions",
        "sb": "Qwen3-32B (the only solver with a P2S SpreadsheetBench optimization run); native SpreadsheetBench analyst prompts; rollouts through the P2S T2S harness rather than SkillOpt's codegen harness",
        "tests": "test_eval_math.py and test_eval_skill.py unchanged; run only after each skill is frozen"})
    for run in RUNS:
        prepare_run(run)


# ---------- editor transport ----------

class CampaignHalt(BaseException):
    pass


class SolverBudgetReached(BaseException):
    pass


def rate_limit_delay(headers, attempt):
    import email.utils
    value = headers.get("retry-after", "") if headers else ""
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, AttributeError):
            delay = min(300, 60 * (attempt + 1))
    return max(1, min(900, delay))


class EditorTransport:
    def __init__(self, run):
        from openai import OpenAI
        from skillopt.model import azure_openai as transport
        self.run, self.transport = run, transport
        self.client = OpenAI(base_url=os.environ["P2S_AGENT_BASE_URL"], api_key=os.environ["P2S_AGENT_API_KEY"],
                             timeout=600, max_retries=0)
        self.cache = OUT / "runs" / run / "editor-calls"

    def __call__(self, system, user, max_completion_tokens=16384, retries=5,
                 stage="optimizer", reasoning_effort=None, timeout=None):
        from openai import BadRequestError, RateLimitError
        request = {"model": EDITOR_MODEL, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_completion_tokens, "reasoning_effort": None,
            "stage": stage, "run": self.run}
        path = self.cache / (digest(request) + ".json")
        if path.exists():
            record = read(path)
            assert record["request"] == request
            usage = record["usage"]
            self.transport.tracker.record(stage, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            return record["response"], usage
        field = "max_completion_tokens"
        for attempt in range(20):
            enabled()
            try:
                response = self.client.chat.completions.with_raw_response.create(
                    model=EDITOR_MODEL, messages=request["messages"], **{field: max_completion_tokens})
                parsed = response.parse()
                usage = parsed.usage.model_dump() if parsed.usage else {}
                cost = response.headers.get("x-litellm-response-cost")
                try:
                    cost = float(cost) if cost is not None else None
                except ValueError:
                    cost = None
                record = {"request": request, "response": parsed.choices[0].message.content or "", "usage": usage,
                          "reported_cost_usd": cost, "finish_reason": parsed.choices[0].finish_reason, "at": time.time()}
                write(path, record)
                self.transport.tracker.record(stage, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
                return record["response"], usage
            except RateLimitError as exc:
                if attempt == 19:
                    raise CampaignHalt("Persistent editor rate limit") from None
                time.sleep(rate_limit_delay(getattr(getattr(exc, "response", None), "headers", {}), attempt))
            except BadRequestError as exc:
                if field == "max_completion_tokens" and "max_completion_tokens" in str(exc):
                    field = "max_tokens"
                    continue
                raise CampaignHalt("Editor request rejected; hash " + path.stem) from None
            except Exception as exc:
                if attempt == 19:
                    raise CampaignHalt("Editor transport failed: " + type(exc).__name__) from None
                time.sleep(min(120, 2 ** (attempt + 1)))
        raise CampaignHalt("Editor retries exhausted")


# ---------- rollout adapters ----------

def make_adapter(run, cfg):
    from skillopt.datasets.base import SplitDataLoader
    from skillopt.envs.base import EnvAdapter

    class BudgetedAdapter(EnvAdapter):
        def __init__(self):
            self.run, self.native = run, cfg
            self.task = RUNS[run]["task"]
            self.root = Path(cfg["out_root"])
            self.analyst_workers, self.failure_only = cfg["analyst_workers"], cfg["failure_only"]
            self.minibatch_size, self.edit_budget = cfg["minibatch_size"], cfg["edit_budget"]
            self.loader = SplitDataLoader(split_dir=cfg["split_dir"], split_mode="split_dir", seed=cfg["seed"])
            self.ledger_path = self.root / "solver-ledger.json"
            self.ledger = read(self.ledger_path) if self.ledger_path.exists() else {}
            self.solver = AimeSolver(run) if self.task == "aime" else SpreadsheetSolver(run)

        @property
        def used(self):
            return sum(x["n"] for x in self.ledger.values())

        @property
        def _env_name(self):
            return "spreadsheetbench" if self.task == "sb" else ""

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
            return ["aime"] if self.task == "aime" else ["other"]

        def rollout(self, env_manager, skill_content, out_dir, **kwargs):
            enabled()
            items = list(env_manager)
            self.root.mkdir(parents=True, exist_ok=True)
            key = str(Path(out_dir).resolve().relative_to(self.root.resolve()))
            reservation = {"n": len(items), "skill_hash": digest(skill_content), "ids": [x["id"] for x in items]}
            path = Path(out_dir) / "reviewer-results.json"
            if key in self.ledger:
                assert self.ledger[key] == reservation
            else:
                extra = self.native["sel_env_num"] if kwargs.get("use_eval_feedback") else 0
                if self.used + len(items) + extra > self.native["max_solver_evaluations"]:
                    raise SolverBudgetReached()
                self.ledger[key] = reservation
                write(self.ledger_path, self.ledger)
            if path.exists():
                return read(path)["results"]
            status(self.run, "skillopt_rollout", native_path=key, n=len(items),
                   solver_evaluations_reserved=self.used, cap=self.native["max_solver_evaluations"])
            results, conversations = self.solver(skill_content, items, Path(out_dir), key)
            for result, conversation in zip(results, conversations):
                write(Path(out_dir) / "predictions" / result["id"] / "conversation.json", conversation)
            write(path, {"results": results, "reservation": reservation})
            return results

    return BudgetedAdapter()


class AimeSolver:
    def __init__(self, run):
        from closedloop_auto import matches
        from closedloop_qa_v2 import solver_config
        from prompt2skill.budget import BudgetLedger
        from prompt2skill.llm_bridge import LLMBridge
        url = os.environ.get("AIME_SOLVER_URL", "http://127.0.0.1:8001/v1")
        self.bridge = LLMBridge(solver_config(url, SOLVER["aime"]),
                                BudgetLedger(OUT / "runs" / run / "solver-budget.jsonl"))
        self.matches = matches
        self.workers = int(os.environ.get("AIME_ROLLOUT_CONCURRENCY", "48"))

    def one(self, skill, item):
        matches = self.matches
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill}, {"role": "user", "content": item["input"]}],
                kind="rollout", temperature=0.0, seed=0, max_tokens=AIME_MAX_TOKENS)
        except Exception as e:
            if "content filter" in str(e).lower() or "400" in str(e)[:40]:
                resp = "[blocked]"
            else:
                raise
        found = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = (found[-1] if found else resp).strip()
        ok = resp != "[blocked]" and matches("numeric", item["answers"], got)
        result = {"id": item["id"], "hard": int(ok), "soft": float(ok), "task_type": "aime",
                  "task_description": item["input"], "n_turns": 1,
                  "reference_text": "Accepted answers: " + json.dumps(item["answers"]),
                  "fail_reason": "" if ok else "Final answer did not satisfy the numeric exact-match scorer.",
                  "prediction": got[-200:]}
        return result, [{"role": "user", "content": item["input"]}, {"role": "assistant", "content": resp}]

    def __call__(self, skill, items, out_dir, key):
        with ThreadPoolExecutor(self.workers) as ex:
            pairs = list(ex.map(lambda item: self.one(skill, item), items))
        return [p[0] for p in pairs], [p[1] for p in pairs]


def flagging_bridge(cfg, ledger):
    """LLMBridge that counts infrastructure failures.

    The T2S agent converts every client exception into an ordinary task failure,
    so a vanished server would otherwise look like a failed spreadsheet edit.
    Request rejections (e.g. context length) remain task failures, as in P2S.
    """
    import threading
    import openai
    from prompt2skill.llm_bridge import LLMBridge

    class FlaggingBridge(LLMBridge):
        def __init__(self):
            super().__init__(cfg, ledger)
            self.infra_failures, self.last_infra_error = 0, ""
            self._flag_lock = threading.Lock()

        def chat(self, *args, **kwargs):
            try:
                return super().chat(*args, **kwargs)
            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                    openai.InternalServerError) as exc:
                with self._flag_lock:
                    self.infra_failures += 1
                    self.last_infra_error = type(exc).__name__
                raise
            except openai.APIStatusError as exc:
                if exc.status_code >= 500:
                    with self._flag_lock:
                        self.infra_failures += 1
                        self.last_infra_error = type(exc).__name__
                raise

    return FlaggingBridge()


class SpreadsheetSolver:
    def __init__(self, run):
        from closedloop_qa_v2 import solver_config
        from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter
        from prompt2skill.budget import BudgetLedger
        self.run = run
        self.pool = ROOT / RUNS[run]["source"] / "pool"
        url = os.environ.get("SB_SOLVER_URL", "http://127.0.0.1:8000/v1")
        self.ledger = BudgetLedger(OUT / "runs" / run / "solver-budget.jsonl")
        self.bridge = flagging_bridge(solver_config(url, SOLVER["sb"]), self.ledger)
        self.adapter = SpreadsheetBenchAdapter(self.pool)
        self.tasks = {t.task_id: t for t in self.adapter.discover()}
        self.concurrency = int(os.environ.get("SB_ROLLOUT_CONCURRENCY", "8"))

    def __call__(self, skill, items, out_dir, key):
        from prompt2skill.ids import rollout_id as make_rollout_id
        from prompt2skill.rollout.base import RolloutRequest
        from prompt2skill.rollout.t2s_local import T2SLocalExecutor
        tag = "so-" + hashlib.sha256((self.run + "/" + key).encode()).hexdigest()[:12]
        skill_dir = out_dir / "skill"
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text("---\nname: skill\ndescription: skillopt candidate\n---\n" + skill,
                                            encoding="utf-8")
        executor = T2SLocalExecutor(self.ledger, self.bridge, t2s_repo=ROOT / "third_party/Trace2Skill",
                                    adapter=self.adapter, max_concurrent=self.concurrency,
                                    max_turns=SB_MAX_TURNS, work_root=OUT / "runs" / self.run / "scratch" / tag)

        async def go():
            reqs = [RolloutRequest(rollout_id=make_rollout_id(tag, item["id"], 0), node_id=tag,
                                   skill_dir=skill_dir, task=self.tasks[item["id"]], replicate=0,
                                   traces_dir=out_dir / "traces", split="train") for item in items]
            return await asyncio.gather(*(executor.run(r) for r in reqs))

        records = asyncio.run(go())
        if self.bridge.infra_failures:
            # Do not cache the batch: the reservation is kept and the batch reruns on resume.
            raise CampaignHalt(f"Solver infrastructure failure ({self.bridge.last_infra_error}); batch {key} discarded")
        results, conversations = [], []
        for item, rec in zip(items, records):
            assert rec.task_id == item["id"]
            ok = bool(rec.passed)
            conversation = []
            if rec.trace_path and Path(rec.trace_path).exists():
                with gzip.open(rec.trace_path, "rt", encoding="utf-8") as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if row.get("type") == "message" and row.get("role") in ("user", "assistant"):
                            conversation.append({"role": row["role"], "content": row.get("content", "")})
            if rec.passed is None:
                reason = "harness-error: " + (rec.error or "unknown")[:300]
            else:
                reason = "" if ok else "eval-mismatch: " + (rec.verifier_output_tail or "")[:300]
            conversation.append({"role": "system", "content": "[POST-EXECUTION VERIFICATION]\n\n"
                                 + ("PASS" if ok else "FAIL\n" + (rec.verifier_output_tail or rec.error or ""))})
            results.append({"id": item["id"], "hard": int(ok), "soft": float(ok), "task_type": "other",
                            "task_description": item["input"], "n_turns": sum(m["role"] == "assistant" for m in conversation),
                            "fail_reason": reason, "infra_error": rec.passed is None,
                            "duration_s": rec.duration_s})
            conversations.append(conversation)
        return results, conversations


# ---------- optimization ----------

def optimize(run):
    import fcntl
    enabled()
    rdir = OUT / "runs" / run
    path = rdir / "skillopt.json"
    if path.exists():
        print(f"{run}: already optimized")
        return
    with (rdir / ".optimize.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from skillopt.engine.trainer import ReflACTTrainer
        from skillopt.model import azure_openai as transport
        cfg = read(rdir / "native-config.json")
        adapter = make_adapter(run, cfg)
        transport.chat_optimizer = EditorTransport(run)
        reason = "native_training_complete"
        status(run, "optimizing", cap=cfg["max_solver_evaluations"])
        try:
            ReflACTTrainer(dict(cfg), adapter).train()
        except SolverBudgetReached:
            reason = "solver_budget"
        except CampaignHalt as exc:
            status(run, "paused", reason=str(exc))
            raise
        best = Path(cfg["out_root"]) / "best_skill.md"
        if not best.exists():
            raise RuntimeError("Native trainer has not saved a best skill; refusing external fallback")
        assert adapter.used <= cfg["max_solver_evaluations"]
        skill = best.read_text()
        freeze(path, {"skill": skill, "selection_policy": "official_skillopt_best_skill",
                      "native_best_path": str(best.relative_to(ROOT)), "solver_evaluations": adapter.used,
                      "solver_cap": cfg["max_solver_evaluations"], "stop_reason": reason,
                      "external_selection_rollouts": 0, "upstream_commit": UPSTREAM_COMMIT,
                      "skill_sha256": hashlib.sha256(skill.encode()).hexdigest(),
                      "unchanged_from_initial": skill.strip() == (rdir / "seed.md").read_text().strip()})
        skill_dir = rdir / "skill"
        skill_dir.mkdir(exist_ok=True)
        (skill_dir / "SKILL.md").write_text("---\nname: skill\ndescription: skillopt best skill\n---\n" + skill,
                                            encoding="utf-8")
        status(run, "optimized", solver_evaluations=adapter.used, stop_reason=reason)


# ---------- test evaluation (unchanged evaluators) ----------

def test_label(run, rep):
    base = ("math-skillopt-8b-" + run) if RUNS[run]["task"] == "aime" else "sb-skillopt-32b"
    return base if rep == 1 else f"{base}-r{rep}"


def test(run, rep):
    enabled()
    rdir = OUT / "runs" / run
    record = read(rdir / "skillopt.json")
    skill_dir = rdir / "skill"
    assert skill_body(skill_dir / "SKILL.md").strip() == record["skill"].strip()
    label = test_label(run, rep)
    env = os.environ.copy()
    for key in list(env):
        if key.endswith("API_KEY"):
            env.pop(key)
    if RUNS[run]["task"] == "aime":
        out = OUT / "test-evals/math"
        cmd = [PY, "scripts/test_eval_math.py", str(out), label, "--skill", str(skill_dir),
               "--concurrency", os.environ.get("AIME_TEST_CONCURRENCY", "32"),
               "--llm-base-url", os.environ.get("AIME_SOLVER_URL", "http://127.0.0.1:8001/v1"),
               "--llm-model", SOLVER["aime"]]
    else:
        out = OUT / "test-evals/sb"
        out.mkdir(parents=True, exist_ok=True)
        split = ROOT / "runs/sb-test-evals/split.json"
        if (out / "split.json").exists():
            assert (out / "split.json").read_bytes() == split.read_bytes()
        else:
            shutil.copyfile(split, out / "split.json")
        env.update(P2S_LLM_BASE_URL=os.environ.get("SB_SOLVER_URL", "http://127.0.0.1:8000/v1"),
                   P2S_LLM_MODEL=SOLVER["sb"], P2S_EVAL_CONCURRENCY=os.environ.get("SB_TEST_CONCURRENCY", "8"))
        cmd = [PY, "scripts/test_eval_skill.py", str(out), str(skill_dir), label, "1"]
    status(run, "testing", label=label)
    import threading
    import urllib.request
    url = (env["P2S_LLM_BASE_URL"] if RUNS[run]["task"] == "sb" else
           os.environ.get("AIME_SOLVER_URL", "http://127.0.0.1:8001/v1"))
    outages, done = [], threading.Event()

    def monitor():
        # The SB harness records a vanished server as ordinary task failures.
        while not done.wait(20):
            try:
                with urllib.request.urlopen(url + "/models", timeout=20) as r:
                    if r.status != 200:
                        outages.append(time.time())
            except Exception:
                outages.append(time.time())

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    finally:
        done.set()
        watcher.join()
    # test_eval_skill.py writes under <out>/test_eval/; test_eval_math.py writes to <out>/.
    results_dir = out / "test_eval" if RUNS[run]["task"] == "sb" else out
    summary = read(results_dir / (label + ".json"))
    errored = set()
    if RUNS[run]["task"] == "sb":
        for line in (results_dir / (label + "-records.jsonl")).read_text().splitlines():
            row = json.loads(line) if line.strip() else {}
            if row and row.get("passed") is None:
                errored.add(row["task_id"])
    aime_errors = summary.get("errors", 0) if RUNS[run]["task"] == "aime" else 0
    if outages or aime_errors or (errored - SB_KNOWN_UNSCORABLE):
        bad = results_dir / (label + f".invalid-{int(time.time())}")
        bad.mkdir()
        for name in (label + ".json", label + "-records.jsonl", label + "-budget.jsonl", label + ".lock"):
            if (results_dir / name).exists():
                shutil.move(str(results_dir / name), bad / name)
        raise RuntimeError(f"{label}: solver outages={len(outages)} aime_errors={aime_errors} errored={sorted(errored)}; outputs moved to {bad}")
    status(run, "tested", label=label, test_pass_rate=summary["test_pass_rate"], n=summary["n"])


# ---------- report ----------

def report():
    import statistics

    def rate(path):
        path = ROOT / path
        return read(path)["test_pass_rate"] if path.exists() else None

    def fmt(values):
        values = [v for v in values if v is not None]
        if not values:
            return "pending"
        if len(values) == 1:
            return f"{100 * values[0]:.1f} (r=1)"
        return f"{100 * statistics.mean(values):.1f} ± {100 * statistics.stdev(values):.1f} (r={len(values)})"

    rows, budget_rows = [], []
    aime_runs = [r for r in RUNS if RUNS[r]["task"] == "aime"]
    p2s_aime = [rate(RUNS[r]["p2s_eval"]) for r in aime_runs]
    so_aime = [rate(OUT.relative_to(ROOT) / "test-evals/math" / (test_label(r, 1) + ".json")) for r in aime_runs]
    p2s_sb = [rate(p) for p in P2S_SB_EVALS]
    so_sb = [rate(OUT.relative_to(ROOT) / "test-evals/sb/test_eval" / (test_label("sb", k) + ".json")) for k in (1, 2, 3)]
    rows.append(f"| P2S | {fmt(p2s_aime)} | {fmt(p2s_sb)} |")
    rows.append(f"| SkillOpt | {fmt(so_aime)} | {fmt(so_sb)} |")
    for run in RUNS:
        rdir = OUT / "runs" / run
        if not (rdir / "manifest.json").exists():
            continue
        manifest = read(rdir / "manifest.json")
        rec = read(rdir / "skillopt.json") if (rdir / "skillopt.json").exists() else {}
        calls = [read(p) for p in (rdir / "editor-calls").glob("*.json")] if (rdir / "editor-calls").exists() else []
        costs = [c["reported_cost_usd"] for c in calls if c.get("reported_cost_usd") is not None]
        cost = f"{sum(costs):.2f}" if calls and len(costs) == len(calls) else ("unavailable" if calls else "0.00")
        budget_rows.append(
            f"| {run} | {manifest['solver_model'].split('/')[-1]} | {manifest['p2s_solver_rollouts']} | "
            f"{rec.get('solver_evaluations', 'pending')} | {rec.get('stop_reason', 'pending')} | "
            f"{sum(c['usage'].get('prompt_tokens', 0) for c in calls)} | "
            f"{sum(c['usage'].get('completion_tokens', 0) for c in calls)} | {cost} |")
    lines = [
        "# SkillOpt matched-budget extension: AIME and SpreadsheetBench", "",
        "Official SkillOpt v0.2.0 (pinned commit e4ea6a6) with the GPT-5.5 editor. Each SkillOpt run reuses an "
        "archived P2S run's retained proxy pools and initial skill, and is capped at the solver rollouts that P2S run "
        "recorded. Test evaluation uses the evaluators behind the main-table P2S rows. P2S numbers are the archived "
        "main-table evaluations; no P2S run was repeated.", "",
        "| Method | AIME (Qwen3-8B, %) | SpreadsheetBench (Qwen3-32B, %) |", "|---|---:|---:|", *rows, "",
        "AIME: mean ± sample standard deviation over three independent optimization runs (one test evaluation each). "
        "SpreadsheetBench: one optimization run per method; ± is over repeated test evaluations of the same skill "
        "(stochastic agent rollouts), not over optimization runs.", "",
        "| Run | Solver | P2S solver rollouts (cap) | SkillOpt solver evaluations | Stop reason | Editor input tokens | "
        "Editor output tokens | Reported editor cost ($) |", "|---|---|---:|---:|---|---:|---:|---:|", *budget_rows, "",
        "Equal caps do not imply equal use: the guard reserves a full training batch plus native validation before a "
        "step. P2S counts include all solver calls recorded by its loop, including data-gating calls. AIME P2S "
        "additionally drew fresh acceptance batches from the same sources that were not archived; SkillOpt receives "
        "the retained 700 reflection and 150 frozen-validation items. SpreadsheetBench: SkillOpt starts from the "
        "draft that the P2S loop started from and shipped, with the 339 rollouts used by that loop.", ""]
    (ROOT / "paper/reviewer_skillopt_extend.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "optimize", "test", "report"])
    parser.add_argument("run", nargs="?", choices=list(RUNS))
    parser.add_argument("--rep", type=int, default=1)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "optimize":
        optimize(args.run)
    elif args.command == "test":
        test(args.run, args.rep)
    else:
        report()


if __name__ == "__main__":
    main()
