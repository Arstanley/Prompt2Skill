"""Use free GPU0 for the already scheduled Gemma-E4B static text baselines.

No extra repetitions, optimization, or remote inference. Result files retain
the actual GPU0 serving configuration and enter the original 240-cell table.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import bind_config, completed_score, result_path, write_json
from scripts.model_extension import CONFIG, OUT as RESULTS, Campaign, gpu_memory_used
from scripts.monitor_domain_baselines import active_process

OUT = ROOT / "runs/model-extension-gpu0"


def work_plan(cfg):
    model = next(m for m in cfg["models"] if m["solver"] == "gemma4e4b")
    return [(model, benchmark, condition, rep)
            for condition in ("direct", "off-the-shelf", "llm-generated")
            for rep in range(1, cfg["repeats"] + 1)
            for benchmark in ("searchqa", "squad", "aime")]


def primary_is_elsewhere(state):
    # Yield before scheduling another cell once the primary finishes Gemma31B.
    # Existing per-result locks prevent simultaneous writes even at handoff.
    return state.get("status") == "running" and state.get("model") == "google/gemma-4-31B-it"


def refresh(cfg):
    Campaign(cfg, RESULTS).update_table()
    done = sum(completed_score(result_path(b, m["solver"], c, r, RESULTS)) is not None
               for m, b, c, r in work_plan(cfg))
    write_json(OUT / "progress.json", {"completed": done, "expected": 27,
               "subset_of_original_240": True})
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    original = json.loads(CONFIG.read_text())
    cfg = copy.deepcopy(original)
    cfg["serving"].update(gpu=0, port=8005)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_config(OUT / "campaign.json", cfg)
        bind_config(OUT / "assignment.json", {"solver": "gemma4e4b", "benchmarks": ["searchqa", "squad", "aime"],
            "conditions": ["direct", "off-the-shelf", "llm-generated"], "repeats": original["repeats"],
            "result_root": str(RESULTS), "reason": "Use idle GPU0 for existing local text evaluations while GPU1 runs Gemma31B."})
        campaign = Campaign(cfg, OUT, result_out=RESULTS)
        completed = refresh(original)
        if not args.watch:
            campaign.status("prepared", completed=completed, expected=27)
            return
        for path in (OUT / "server-process.json", OUT / "current-child.json"):
            if path.exists() and active_process(json.loads(path.read_text())):
                campaign.status("blocked", reason="Previous dependent process is still active")
                return
        if completed == 27:
            campaign.status("complete", completed=27, expected=27)
            return
        campaign.status("waiting_for_gpu")
        while gpu_memory_used(0) > 1500:
            time.sleep(15)
        if not primary_is_elsewhere(json.loads((RESULTS / "status.json").read_text())):
            campaign.status("incomplete", reason="Primary queue has moved on; leave remaining cells to it")
            return
        try:
            model = work_plan(cfg)[0][0]
            campaign.status("starting_model", model=model["model"])
            campaign.start_server(model)
            for model, benchmark, condition, rep in work_plan(cfg):
                if not primary_is_elsewhere(json.loads((RESULTS / "status.json").read_text())):
                    campaign.status("incomplete", reason="Primary queue moved on; GPU0 worker yielded")
                    return
                path = result_path(benchmark, model["solver"], condition, rep, RESULTS)
                if completed_score(path) is not None:
                    continue
                # Never change configuration of a partially started cell.
                # Let its owner finish it under its original bound settings.
                conf = path.with_suffix(".config.json")
                if conf.exists() and json.loads(conf.read_text())["serving"] != cfg["serving"]:
                    continue
                try:
                    campaign.evaluate(model, benchmark, condition, rep)
                except BlockingIOError:
                    continue
                refresh(original)
            done = refresh(original)
            campaign.status("complete" if done == 27 else "incomplete", completed=done, expected=27)
        except Exception as exc:
            campaign.status("blocked", reason=type(exc).__name__)
            raise
        finally:
            campaign.stop_server()


if __name__ == "__main__":
    main()
