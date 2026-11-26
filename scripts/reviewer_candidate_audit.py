"""Exploratory, local-only audit of every frozen reviewer-pilot candidate.

This does not optimize skills, select a new test submission, or score target
labels. It diagnoses proposals and selection using unused proxy-source rows.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
import urllib.request

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PILOT = ROOT / "runs/reviewer-seed-envelope-repair"
OUT = ROOT / "runs/reviewer-candidate-audit"
sys.path.insert(0, str(ROOT / "runs/reviewer-comparisons/source"))
from scripts import reviewer_comparisons as base
base.ROOT = ROOT


def pool_items(split):
    return split["train"] + split["validation"] + [x for b in split["acceptance"] for x in b] + split.get("audit", [])


def prepare():
    cfg = base.read(PILOT / "config.json")
    cfg["protocol"] = "exploratory-frozen-candidate-audit-v1"
    cfg["paid_calls_allowed"] = False
    cfg["audit_n"] = 200
    cfg["audit_seed"] = 92501
    cfg["target_evaluation_allowed"] = False
    cfg["interpretation"] = "Post-hoc development diagnostic; never a confirmatory test result or a replacement pilot score."
    base.freeze(OUT / "config.json", cfg)
    base.freeze(OUT / "deadline.json", base.read(PILOT / "deadline.json"))
    for task in cfg["tasks"]:
        data_path = OUT / "data" / task / "audit.json"
        if not data_path.exists():
            targets = base.target_inputs(task)  # Only target inputs retained for exclusion.
            used = []
            for kind in ["proxy", "oracle"]:
                used.extend(pool_items(base.read(PILOT / "data" / task / kind / "split.json")))
            blocked = base.OverlapIndex(used + targets)
            strict = base.TextIndex(targets)
            raw_path = PILOT / "data" / task / "proxy/raw.json"
            raw = base.read(raw_path)
            source = {k: v for k, v in raw.items() if k != "rows"}
            indexed = list(enumerate(raw["rows"]))
            random.Random(cfg["audit_seed"]).shuffle(indexed)
            chosen, rejected = [], Counter()
            for offset, row in indexed:
                item = base.convert(row, task, source)
                item["source_row_offset"] = offset
                reason = None
                if not item["question"].strip() or not item["answers"] or (task == "squad" and not item["context"].strip()):
                    reason = "missing_input_or_reference"
                elif task == "squad" and not any(base.squad_norm(a) in base.squad_norm(item["context"]) for a in item["answers"]):
                    reason = "reference_not_in_passage"
                elif blocked.overlaps(item):
                    reason = "prior_pool_target_or_audit_overlap"
                elif strict.check(item):
                    reason = "target_input_overlap"
                if reason:
                    rejected[reason] += 1
                    continue
                chosen.append(item)
                blocked.add(item)
                if len(chosen) == cfg["audit_n"]:
                    break
            if len(chosen) != cfg["audit_n"]:
                raise RuntimeError("Insufficient unused proxy data: " + task)
            base.freeze(data_path, chosen)
            base.freeze(data_path.with_name("manifest.json"), {
                "source": source, "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "selected": len(chosen), "rejected": dict(rejected), "audit_sha256": base.digest(chosen),
                "excluded_prior_pool_items": len(used), "seed": cfg["audit_seed"],
                "limitation": "Unused in this pilot, not certified unseen in all historical experiments or model pretraining; lexical exclusion only."})
        candidates = {}
        def add(skill, label):
            key = base.digest(skill)
            record = candidates.setdefault(key, {"id": key, "skill": skill, "origins": []})
            record["origins"].append(label)
        add(cfg["tasks_config"][task]["contract"], "format_only_direct")
        seed = base.read(PILOT / "skills" / task / "gpt55_one_shot.json")["skill"]
        add(seed, "one_shot")
        add(seed + "\n\nOutput contract: Return exactly <answer>YOUR ANSWER</answer>, using these literal tags and no text outside them.", "one_shot_literal_format_probe")
        for f in sorted((PILOT / "optimization" / task / "p2s_proxy").glob("round-*.json")):
            record = base.read(f)
            for i, skill in enumerate(record["candidates"]):
                add(skill, f"p2s/{f.stem}/candidate-{i}/" + ("accepted" if record["chosen"] == i else "not_accepted"))
        gepa = base.read(PILOT / "optimization" / task / "gepa_proxy/result.json")
        for i, candidate in enumerate(gepa["candidates"]):
            add(candidate["SKILL.md"], f"gepa/candidate-{i}")
        for arm in ["p2s_proxy", "gepa_proxy"]:
            add(base.read(PILOT / "skills" / task / (arm + ".json"))["skill"], arm + "/final")
        base.freeze(OUT / "candidates" / (task + ".json"), list(candidates.values()))
    base.freeze(OUT / "protocol.json", {
        "purpose": "Separate candidate quality, acceptance, and final-selection behavior using all frozen candidates.",
        "designed_after_test_inspection": True, "new_test_evaluations": 0, "paid_editor_calls": 0,
        "candidate_policy": "All 25 P2S proposals and all returned GEPA candidates, deduplicated by exact skill text, plus Direct, seed, and a separately labeled literal-format probe.",
        "no_new_test_selection": True, "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return cfg


class LocalSession(base.Session):
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.local = OpenAI(base_url=cfg["solver_url"], api_key="EMPTY", timeout=180, max_retries=0)
        self.author = None
        self.lock = threading.Lock()

    def chat(self, messages, *, author=False, **kwargs):
        if author:
            raise RuntimeError("Paid author calls are disabled in this audit")
        return super().chat(messages, author=False, **kwargs)


def report(cfg):
    lines = ["# Frozen candidate audit (exploratory)", "",
             "This diagnostic was designed after inspecting the pilot. It uses 200 unused proxy-source items per task and no new target-test scores. It does not replace the pilot results or establish superiority. All candidates and data were frozen before this audit ran. No paid editor calls are permitted.", ""]
    for task in cfg["tasks"]:
        lines += ["## " + task, "", "| Candidate origins | Proxy audit EM (%) |", "|---|---:|"]
        for c in base.read(OUT / "candidates" / (task + ".json")):
            p = OUT / "evaluations" / task / (c["id"] + ".json")
            score = f"{100 * base.read(p)['em']:.2f}" if p.exists() else "pending"
            lines.append("| " + ", ".join(c["origins"]) + " | " + score + " |")
        lines.append("")
    (ROOT / "paper/reviewer_candidate_audit.md").write_text("\n".join(lines))


def run(cfg):
    base.ROOT, base.OUT = ROOT, OUT
    with (OUT / ".worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        server = None
        try:
            base.enabled()
            server_cfg = base.read(PILOT / "server-process.json")
            cmd = server_cfg["command"]
            env = os.environ.copy()
            for key in list(env):
                if key.endswith("API_KEY"):
                    env.pop(key)
            env["CUDA_VISIBLE_DEVICES"] = str(server_cfg["gpu"])
            env["HF_HUB_OFFLINE"] = "1"
            with (OUT / "server.log").open("a") as log:
                server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            base.write(OUT / "server-process.json", {"pid": server.pid, "command": cmd, "gpu": server_cfg["gpu"], "owns_server": True})
            base.status("server_starting", pid=server.pid)
            ready = False
            for _ in range(90):
                base.enabled()
                if server.poll() is not None:
                    raise RuntimeError("Audit server exited before readiness")
                try:
                    with urllib.request.urlopen(cfg["solver_url"] + "/models", timeout=2) as r:
                        ready = r.status == 200
                    if ready:
                        break
                except Exception:
                    pass
                time.sleep(2)
            if not ready:
                raise RuntimeError("Audit server readiness timed out")
            session = LocalSession(cfg)
            for task in cfg["tasks"]:
                items = base.read(OUT / "data" / task / "audit.json")
                candidates = base.read(OUT / "candidates" / (task + ".json"))
                for i, c in enumerate(candidates):
                    path = OUT / "evaluations" / task / (c["id"] + ".json")
                    if path.exists():
                        continue
                    base.status("proxy_candidate_audit", task=task, candidate=i + 1, total=len(candidates), origins=c["origins"])
                    preds = session.evaluate(task, c["skill"], items, f"audit/{task}/{c['id']}", test=False)
                    base.freeze(path, {"task": task, "origins": c["origins"], "n": len(items),
                        "em": sum(p["ok"] for p in preds) / len(preds), "f1": sum(p["f1"] for p in preds) / len(preds),
                        "predictions": preds, "skill_sha256": c["id"], "audit_sha256": base.digest(items)})
                    report(cfg)
            base.status("complete", evaluations=sum(len(base.read(OUT / "candidates" / (t + ".json"))) for t in cfg["tasks"]))
        except BaseException as exc:
            base.status("stopped", error_type=type(exc).__name__)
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
    parser.add_argument("command", choices=["prepare", "run"])
    args = parser.parse_args()
    config = prepare()
    if args.command == "run":
        run(config)
    else:
        report(config)
        print(json.dumps({"prepared": True, "counts": {t: len(base.read(OUT / "candidates" / (t + ".json"))) for t in config["tasks"]}}))
