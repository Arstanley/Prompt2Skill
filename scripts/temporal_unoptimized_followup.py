"""Temporal follow-up: test score of the UNOPTIMIZED choices of the reported
NLP-AutoML P2S run (paper/automl_full_prompt2model_section.tex).

Scores, on the same 400 Temporal test items, with the same system-prompt
construction, answer extraction, 512-token cap, thinking-disabled decoding
and corpus ChrF++ as the reported P2S cells:
  - "prompt": the task prompt with its demonstrations and no skill text,
  - "seed":   the shared initial skill all three P2S seeds started from.
A 50-item replay of the reported seed-0 skill checks that the serving
endpoint reproduces the archived predictions before comparing scores.

Writes only under runs/temporal-unoptimized-followup/; the original run is
read-only. Usage:
  .venv/bin/python scripts/temporal_unoptimized_followup.py --url http://127.0.0.1:8041/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import automl_budget_sweep as shared  # noqa: E402

SOURCE = ROOT / "runs/automl-full-prompt2model"
FIXED = ROOT / "runs/automl-full-prompt2model-minlength-correction/results.json"
OUT = ROOT / "runs/temporal-unoptimized-followup"
TASK = "temporal"
REPLAY_N = 50


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    # Separately authorized follow-up scope; the stopped original campaign's
    # guard is not consulted, and nothing is written into its directory.
    shared.ensure_enabled = lambda: None
    src_cfg = json.loads((SOURCE / "config.json").read_text())
    cfg = {**src_cfg, "solver_url": args.url, "concurrency": args.concurrency}
    OUT.mkdir(parents=True, exist_ok=True)

    rows = shared.test_rows(TASK)
    gold = [r["output"] for r in rows]
    seed_skill = json.loads((SOURCE / "data" / TASK / "seed.json").read_text())["seed_skill"]
    published = [r for r in json.loads(FIXED.read_text())["results"]
                 if r["task"] == TASK and r["method"] == "p2s"]
    if {r["training"]["initial_skill_sha256"] for r in published} != {shared.digest(seed_skill)}:
        raise ValueError("Initial skill does not match the reported P2S cells")
    cell0 = SOURCE / "cells/p2s" / TASK / "s0-n1000"
    archived = json.loads((cell0 / "predictions.json").read_text())
    if [r["id"] for r in archived] != [r["id"] for r in rows]:
        raise ValueError("Test rows differ from the reported evaluation")

    client = shared.Client(OUT / "replay", cfg)
    replay = shared.infer(client, TASK, (cell0 / "SKILL.md").read_text(),
                          rows[:REPLAY_N], "replay_rollout")
    agree = sum(p == a["prediction"] for p, a in zip(replay, archived[:REPLAY_N]))
    print(f"[replay] {agree}/{REPLAY_N} predictions identical to archive", flush=True)

    results = {}
    for name, skill in (("prompt", ""), ("seed", seed_skill)):
        started = time.monotonic()
        preds = shared.infer(shared.Client(OUT / name, cfg), TASK, skill, rows,
                             "test_rollout")
        shared.write_json(OUT / name / "predictions.json",
                          [{"id": r["id"], "prediction": p, "reference": g}
                           for r, p, g in zip(rows, preds, gold)])
        results[name] = {"n": len(rows), "chrf_pp": shared.metric(preds, gold),
                         "exact_match": sum(p.strip() == g.strip() for p, g in
                                            zip(preds, gold)) / len(rows),
                         "wall_seconds": time.monotonic() - started}
        print(f"[{name}] ChrF++={results[name]['chrf_pp']:.2f}", flush=True)
    archived_em = sum(r["prediction"].strip() == r["reference"].strip()
                      for r in archived) / len(archived)
    report = {
        "task": TASK, "solver": cfg["solver"], "solver_revision": cfg["solver_revision"],
        "endpoint": args.url, "concurrency": args.concurrency,
        "replay_identical": f"{agree}/{REPLAY_N}",
        "unoptimized": results,
        "reported_p2s": {f"s{r['seed']}": {"chrf_pp": r["chrf_pp"],
                                          "selected": r["training"]["selected"]}
                         for r in published},
        "reported_p2s_mean_chrf_pp": sum(r["chrf_pp"] for r in published) / len(published),
        "reported_p2s_s0_exact_match": archived_em,
        "seed_skill_sha256": shared.digest(seed_skill),
    }
    shared.write_json(OUT / "results.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
