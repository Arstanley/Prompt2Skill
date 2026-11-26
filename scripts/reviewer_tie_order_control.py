"""Replay frozen selection scores with the standalone P2S tie order.

No optimization, new validation scores, or paid calls. This separate follow-up
is disclosed as designed after inspecting the pilot and proxy candidate audit.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import time
import urllib.request

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PILOT = ROOT / "runs/reviewer-seed-envelope-repair"
OUT = ROOT / "runs/reviewer-tie-order-control"
os.environ["P2S_PROJECT_ROOT"] = str(ROOT)
audit = runpy.run_path(str(ROOT / "runs/reviewer-candidate-audit/driver.py"))
base, LocalSession = audit["base"], audit["LocalSession"]
base.ROOT, base.OUT = ROOT, OUT


def prepare():
    cfg = base.read(PILOT / "config.json")
    cfg.update(protocol="standalone-tie-order-control-v1", paid_calls_allowed=False)
    base.freeze(OUT / "config.json", cfg)
    base.freeze(OUT / "deadline.json", base.read(PILOT / "deadline.json"))
    source = ROOT / "runs/reviewer-comparisons/source/scripts/closedloop_auto.py"
    text = source.read_text()
    node = next(n for cls in ast.parse(text).body if isinstance(cls, ast.ClassDef)
                for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "finalize")
    finalizer = ast.get_source_segment(text, node)
    assert '"final": st["skill"]' in finalizer
    assert 'for a in st["accepted"]:' in finalizer
    assert 'k == "prompt"' in finalizer and 'k == "seed"' in finalizer
    changes = []
    for task in cfg["tasks"]:
        for arm in ["p2s_proxy", "p2s_benchmark_train"]:
            original = base.read(PILOT / "skills" / task / (arm + ".json"))
            rounds = [base.read(f) for f in sorted((PILOT / "optimization" / task / arm).glob("round-*.json"))]
            accepted = [r["candidates"][r["chosen"]] for r in rounds if r["chosen"] is not None]
            seed = base.read(PILOT / "skills" / task / "gpt55_one_shot.json")["skill"]
            final = accepted[-1] if accepted else seed
            choices = list(dict.fromkeys([cfg["tasks_config"][task]["contract"], seed, final, *accepted]))
            assert set(choices) == set(original["choices"])
            values = dict(zip(original["choices"], original["selection_scores"]))
            winner = max(choices, key=values.__getitem__)
            record = {"task": task, "arm": arm, "skill": winner, "changed": winner != original["skill"],
                      "old_choice_index": original["selected_index"], "new_choice_index": original["choices"].index(winner),
                      "ordered_skill_hashes": [base.digest(s) for s in choices],
                      "selection_scores": [values[s] for s in choices], "new_selection_evaluations": 0}
            base.freeze(OUT / "skills" / task / (arm + ".json"), record)
            changes.append({k: v for k, v in record.items() if k != "skill"})
    base.freeze(OUT / "protocol.json", {"designed_after_pilot_and_proxy_audit": True,
        "change": "Only tie priority: Direct, seed, final incumbent, accepted checkpoints in chronological order. Reuse frozen validation scores; preserve all skill texts.",
        "canonical_source": str(source.relative_to(ROOT)),
        "canonical_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "canonical_finalizer_sha256": hashlib.sha256(finalizer.encode()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_four_p2s_conditions": changes, "paid_calls": 0, "new_optimization_calls": 0,
        "reporting_rule": "Report the outcome regardless of direction. Keep the initial pilot; do not claim new methodology from restoring tie priority."})
    return cfg


def report(cfg):
    lines = ["# Standalone P2S tie-order control", "",
        "This follow-up replays the existing validation scores with the standalone driver's priority: Direct, seed, final incumbent, then earlier accepted checkpoints. All skill texts, data, solver settings, and native GEPA selections remain unchanged. It was designed after inspecting the pilot and candidate audit, and is reported separately regardless of outcome. This is a tie-order control, not a full rerun of the standalone driver or evidence of a new method.", "",
        "| Method | SearchQA EM (%) | SQuAD EM (%) | SQuAD F1 (%) |", "|---|---:|---:|---:|"]
    for arm, label, control in [("p2s_proxy", "P2S/proxy, original pilot", False), ("p2s_proxy", "P2S/proxy, standalone tie order", True), ("gepa_proxy", "Native GEPA/proxy", False), ("p2s_benchmark_train", "P2S/benchmark train, standalone tie order", True)]:
        scores = []
        for task, metric in [("searchqa", "em"), ("squad", "em"), ("squad", "f1")]:
            path = PILOT / "evaluations" / task / (arm + ".json")
            if control and base.read(OUT / "skills" / task / (arm + ".json"))["changed"]:
                path = OUT / "evaluations" / task / (arm + ".json")
            scores.append(f"{100 * base.read(path)[metric]:.2f}" if path.exists() else "pending")
        lines.append("| " + label + " | " + " | ".join(scores) + " |")
    (ROOT / "paper/reviewer_tie_order_control.md").write_text("\n".join(lines) + "\n")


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
            base.write(OUT / "server-process.json", {"pid": server.pid, "command": settings["command"], "owns_server": True})
            base.status("server_starting")
            for _ in range(90):
                base.enabled()
                if server.poll() is not None:
                    raise RuntimeError("Local server exited")
                try:
                    with urllib.request.urlopen(cfg["solver_url"] + "/models", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError("Local server readiness timeout")
            session = LocalSession(cfg)
            for task in cfg["tasks"]:
                for arm in ["p2s_proxy", "p2s_benchmark_train"]:
                    choice = base.read(OUT / "skills" / task / (arm + ".json"))
                    path = OUT / "evaluations" / task / (arm + ".json")
                    if not choice["changed"] or path.exists():
                        continue
                    base.status("test_evaluation", task=task, arm=arm)
                    source = ROOT / ("data/squad-test.json" if task == "squad" else "third_party/skillopt_data/searchqa_split/test/items.json")
                    old = base.read(PILOT / "evaluations" / task / (arm + ".json"))
                    assert hashlib.sha256(source.read_bytes()).hexdigest() == old["test_sha256"]
                    items = []
                    for row in base.read(source):
                        item = base.convert(row, task, {"split": "test"})
                        item["id"] = item["benchmark_id"] = str(row["id"])
                        items.append(item)
                    assert len(items) == cfg["tasks_config"][task]["test_n"]
                    preds = session.evaluate(task, choice["skill"], items, f"tie-control/{task}/{arm}", test=True)
                    base.freeze(path, {"task": task, "arm": arm, "n": len(items), "predictions": preds,
                        "em": sum(p["ok"] for p in preds) / len(preds), "f1": sum(p["f1"] for p in preds) / len(preds),
                        "test_sha256": old["test_sha256"], "skill_sha256": base.digest(choice["skill"]),
                        "config_sha256": base.digest(cfg), "selection_protocol": "standalone_tie_order_on_frozen_scores"})
                    report(cfg)
            base.status("complete")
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
        print(json.dumps({"prepared": True, "changed_conditions": [x for x in base.read(OUT / "protocol.json")["all_four_p2s_conditions"] if x["changed"]]}))
