"""Correct seed envelopes and restore native GEPA result selection.

Both generated seeds arrived as one <answer>...</answer> block around the
whole skill. The body belongs in the solver system message; the author-response
envelope does not. Retain the first pilot; rerun from the normalized common
seed without changing its words or the account cap. Per the user's subsequent
instruction, GEPA uses its own development-set best candidate with no added
terminal selector; the same total data and evaluation allowance are retained.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
ORIGINAL = ROOT / "runs/reviewer-comparisons"
OUT = ROOT / "runs/reviewer-seed-envelope-repair"
sys.path[:0] = [str(ORIGINAL / "source"), "/tmp/autoskill-reviewer-gepa"]
from scripts import reviewer_comparisons as experiment


def normalize_seed(text):
    text = text.strip()
    if not (text.startswith("<answer>") and text.endswith("</answer>")):
        raise ValueError("Expected the archived single outer author-response envelope")
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        raise ValueError("Ambiguous nested answer tags; no automatic correction")
    body = text[len("<answer>"):-len("</answer>")].strip()
    if len(body) < 40:
        raise ValueError("Empty seed body")
    return body


def seed_skill(session, task, cfg):
    source = ORIGINAL / "skills" / task / "gpt55_one_shot.json"
    original = experiment.read(source)
    skill = normalize_seed(original["skill"])
    experiment.freeze(OUT / "skills" / task / "gpt55_one_shot.json", {
        "skill": skill, "author": cfg["author_model"],
        "data_access": "same archived task-only author response; no new author call",
        "original_artifact": str(source.relative_to(ROOT)),
        "original_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "transformation": "remove exactly one outer <answer>...</answer> envelope; preserve body"})
    return skill


def gepa_native_run(session, task, seed, split, cfg):
    path = OUT / "skills" / task / "gepa_proxy.json"
    if path.exists():
        previous = experiment.read(path)
        if previous.get("selection_policy") != "gepa_native_development_best":
            raise RuntimeError("Refusing to reuse an augmented GEPA selection as native GEPA")
        return previous
    import gepa
    folder = OUT / "optimization" / task / "gepa_proxy"
    result_path = folder / "result.json"
    settings = cfg["gepa"]
    cap = settings["max_optimization_rollouts"]
    # GEPA may use all non-reflection proxy items in its native development set.
    # None of these items is held back for an additional selection stage.
    development = [row for batch in split["acceptance"] for row in batch] + split["validation"]
    if result_path.exists():
        data = experiment.read(result_path)
        if data.get("selection_policy") != "gepa_native_development_best":
            raise RuntimeError("GEPA result uses the superseded selection protocol")
    else:
        experiment.status("gepa_optimization", task=task, selection="native_development_best")
        def reflect(prompt):
            messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            return session.chat(messages, author=True, max_tokens=6000, key="gepa-reflect/" + task)
        worst_iteration = 2 * settings["reflection_minibatch_size"] + len(development)
        def stopper(state):
            experiment.enabled()
            return state.i >= settings["max_iterations"] - 1 or state.total_num_evals + worst_iteration > cap
        result = gepa.optimize(seed_candidate={"SKILL.md": seed}, trainset=split["train"],
            valset=development, adapter=experiment.GepaAdapter(session, task, folder),
            reflection_lm=reflect, candidate_selection_strategy="pareto",
            reflection_minibatch_size=settings["reflection_minibatch_size"],
            max_metric_calls=cap, stop_callbacks=stopper, use_merge=False,
            seed=cfg["seed"], run_dir=str(folder / "state"), cache_evaluation=False,
            raise_on_exception=True, display_progress_bar=False)
        data = {"candidates": result.candidates, "scores": result.val_aggregate_scores,
                "best_idx": result.best_idx, "best_candidate": result.best_candidate,
                "total_metric_calls": result.total_metric_calls,
                "package": "gepa==0.1.4", "selection_policy": "gepa_native_development_best",
                "development_ids": [r["id"] for r in development], "selection_rollouts": 0}
        if data["total_metric_calls"] > cap:
            raise RuntimeError("GEPA exceeded the frozen solver-call allowance")
        experiment.freeze(result_path, data)
    # Use the official return value directly. No Direct fallback or reranking.
    selected = {"skill": data["best_candidate"]["SKILL.md"],
                "selected_index": data["best_idx"], "selection_policy": "gepa_native_development_best",
                "development_score": data["scores"][data["best_idx"]],
                "selection_rollouts": 0, "split_hash": experiment.digest(split)}
    experiment.freeze(path, selected)
    return selected


def report(cfg):
    arms = experiment.ARMS
    lines = ["# Reviewer pilot with normalized seed envelopes", "",
             "Qwen3-8B, one seed. This is a documented implementation correction, designed after the first pilot was inspected. The first pilot remains under runs/reviewer-comparisons/.", "",
             "The outer author-response answer tags are removed from each archived initial skill. Both optimizers and the one-shot baseline use the identical preserved body. No task instructions or optimizer prompts are rewritten. All four data pools and solver settings are unchanged. Exact previously completed requests may be reused from the deterministic request cache.", "",
             "Per the user's correction, GEPA returns the official optimizer's best candidate on its native development set. It receives 850 reflection and 750 development items, with no extra final selector or Direct fallback. P2S uses the same 1,600 items as 850 reflection, 600 fresh acceptance, and 150 final-selection items. Each method has a maximum total allocation of 7,400 solver evaluations; GEPA can use its allowance entirely within optimization. Actual counts are reported separately and need not be equal.", "",
             "| Condition | SearchQA EM | SQuAD EM | SQuAD token F1 |", "|---|---:|---:|---:|"]
    for arm in arms:
        cells = []
        for task, metric in [("searchqa", "em"), ("squad", "em"), ("squad", "f1")]:
            path = OUT / "evaluations" / task / (arm + ".json")
            cells.append(f"{100 * experiment.read(path)[metric]:.2f}" if path.exists() else "pending")
        lines.append("| " + arm + " | " + " | ".join(cells) + " |")
    state = experiment.read(OUT / "status.json") if (OUT / "status.json").exists() else {"phase": "prepared"}
    lines += ["", "Current state: " + json.dumps(state), "",
              "The original account ceiling and deadline are preserved. No target labels are opened until all corrected skills are frozen. These runs replace the affected pilot for interpretation; they are not additional standard-deviation replicates. The source-family and single-seed limitations of the first pilot remain.", ""]
    (ROOT / "paper/reviewer_seed_envelope_repair.md").write_text("\n".join(lines))
    (OUT / "MORNING_REPORT.md").write_text("\n".join(lines))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = experiment.read(ORIGINAL / "config.json")
    cfg["protocol"] += "-seed-envelope-correction-native-gepa"
    cfg["gepa"].update(max_optimization_rollouts=7400,
        final_selection="official GEPAResult.best_candidate; no external terminal selection",
        development_pool="600 acceptance items plus the 150 items reserved for P2S terminal selection",
        development_items=750, external_selection_rollouts=0)
    experiment.freeze(OUT / "config.json", cfg)
    for filename in ["budget-contract.json", "deadline.json", "source-manifest.json", "versions.json"]:
        experiment.freeze(OUT / filename, experiment.read(ORIGINAL / filename))
    for task in cfg["tasks"]:
        target = OUT / "data" / task
        if not target.exists():
            shutil.copytree(ORIGINAL / "data" / task, target)
    if not (OUT / "calls").exists():
        (OUT / "calls").symlink_to(ORIGINAL / "calls", target_is_directory=True)
    experiment.freeze(OUT / "repair-manifest.json", {
        "reason": "The author wrapped each whole seed in answer tags; those envelopes were passed literally as solver instructions.",
        "scope": "deterministic seed-envelope normalization plus user-requested native GEPA selection",
        "selection_instruction": "gepa shouldn't have the independent terminal-selection stage though.",
        "gepa_total_solver_allocation": 7400,
        "gepa_external_selection_rollouts": 0,
        "original_results_preserved": True, "designed_after_initial_pilot": True,
        "additional_replicates_for_variance": False,
        "source_manifest_sha256": hashlib.sha256((ORIGINAL / "source-manifest.json").read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "original_deadline_and_budget_preserved": True})
    return cfg


def verify_sources():
    for name, expected in experiment.read(OUT / "source-manifest.json").items():
        if hashlib.sha256((ORIGINAL / "source" / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Frozen implementation changed: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "report"])
    args = parser.parse_args()
    cfg = prepare()
    experiment.ROOT = ROOT
    experiment.OUT = OUT
    experiment.seed_skill = seed_skill
    experiment.gepa_run = gepa_native_run
    experiment.report = report
    if args.command == "report":
        return report(cfg)
    verify_sources()
    if args.command == "prepare":
        experiment.prepare(cfg)
        hashes = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (OUT / "data").rglob("*.json")}
        experiment.freeze(OUT / "data-integrity.json", hashes)
        return report(cfg)
    with (OUT / ".worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for attempt in range(3):
                experiment.enabled()
                try:
                    experiment.run(cfg)
                    break
                except experiment.BudgetPause as exc:
                    experiment.status("paused_budget", error=str(exc))
                    break
                except Exception as exc:
                    experiment.status("retrying" if attempt < 2 else "failed",
                                      attempt=attempt + 1, error=str(exc))
                    report(cfg)
                    if attempt < 2:
                        experiment.interruptible_delay(60)
        except BaseException as exc:
            experiment.status("stopped", error=str(exc))
            raise
        finally:
            report(cfg)
            path = OUT / "server-process.json"
            if path.exists():
                server = experiment.read(path)
                try:
                    actual = Path(f"/proc/{server['pid']}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
                    if actual == server["command"] and os.getpgid(server["pid"]) == server["pid"]:
                        os.killpg(server["pid"], signal.SIGTERM)
                except (FileNotFoundError, ProcessLookupError):
                    pass


if __name__ == "__main__":
    main()
