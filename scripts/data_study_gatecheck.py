"""D1(a): would P2S's unchanged acquisition gates accept easy data for a hard request?

Two checks per target request, both using the unchanged closedloop_auto code:
  dataset level: AutoLoop.discover_banks restricted to one named HF dataset at a
                 time (schema verdict -> item-level fit gate -> answerability);
  item level:    the fit gate and answerability screen on random draws from each
                 constructed pool source, plus the seed skill's pass rate.
Requires the data-study solver (scripts/data_study.py) and GPT-5.5 credentials.
"""
from __future__ import annotations

import contextlib
import io
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import data_study as ds  # noqa: E402  (also fixes the shadowed `scripts` package)
import closedloop_auto as ca  # noqa: E402
import prompt2skill.agents.tools as tools  # noqa: E402

DGATE = "--difficulty-gate" in sys.argv   # D1(c): same checks with the opt-in difficulty-alignment gate
OUT = ds.OUT / ("gatecheck-dgate" if DGATE else "gatecheck")
CANDIDATES = {
    "aime": {"datasets": ["openai/gsm8k", "EleutherAI/hendrycks_math", "nvidia/OpenMathInstruct-2",
                          "SuperSecureHuman/competition_math_hf_dataset", "AI-MO/NuminaMath-1.5"],
             "sources": ["gsm8k", "math_l12", "omi2", "comp_math", "math_l5", "olympiad"]},
    "drop": {"datasets": ["rajpurkar/squad", "allenai/sciq"],
             "sources": ["squad_train", "sciq", "drop_train"]},
}
DRAWS, FIT_N, ANS_N, PASS_N = 5, 3, 6, 40


def loop_for(task, cfg):
    tc = cfg["tasks"][task]
    test = ds.target_inputs(task, cfg)
    excl = {ca._norm(r["question"]) for r in test}
    loop = ca.AutoLoop(OUT / task / "loop", tc["prompt"], cfg["solver_url"], cfg["solver_model"],
                       tc["exclude_dataset_terms"], excl)
    loop.difficulty_gate = DGATE
    return loop


def dataset_level(loop, did):
    tools.list_hf_datasets_by_task = lambda tag, limit=15: did
    tools.search_hf_datasets_hyde = lambda task: "CANDIDATES:\n"
    tools.search_hf_datasets = lambda q: ""
    loop.state["banks"] = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        loop.discover_banks()
    log = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[auto banks]")]
    return {"dataset": did, "accepted": [b["id"] for b in loop.state["banks"]], "log": log}


def item_level(loop, task, source, cfg):
    items = ds.screened(task, source, cfg)
    rng = random.Random(f"gate/{source}")
    draws = []
    seed = loop.state["spec"]["seed_skill"]
    for d in range(DRAWS):
        sample = rng.sample(items, ANS_N)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fit = loop.items_fit_task(source, sample[:FIT_N])
        passed = sum(ok for ok, _ in loop.eval_on(seed, sample))
        dfit = True
        if DGATE:
            with contextlib.redirect_stdout(buf):
                dfit = loop.difficulty_fits(source, rng.sample(items, 8))
        draws.append({"fit_gate": fit, "answerable": passed > 0, "seed_passed": passed, "difficulty_gate": dfit,
                      "accepted": fit and passed > 0 and dfit, "log": buf.getvalue().strip()[-600:]})
    probe = rng.sample(items, PASS_N)
    pass_rate = sum(ok for ok, _ in loop.eval_on(seed, probe)) / PASS_N
    return {"source": source, "draws": draws, "accept_rate": sum(d["accepted"] for d in draws) / DRAWS,
            "spec_seed_pass_rate": pass_rate}


def main():
    cfg = ds.load_cfg()
    ds.enabled(cfg)
    results = {}
    for task, cand in CANDIDATES.items():
        loop = loop_for(task, cfg)
        loop.derive_spec()
        path = OUT / f"{task}.json"
        res = ds.read(path) if path.exists() else {"spec": loop.state["spec"], "datasets": {}, "items": {}}
        for did in cand["datasets"]:
            if did not in res["datasets"]:
                res["datasets"][did] = dataset_level(loop, did)
                ds.write(path, res)
                print(task, did, res["datasets"][did]["accepted"], flush=True)
        for source in cand["sources"]:
            if source not in res["items"]:
                res["items"][source] = item_level(loop, task, source, cfg)
                ds.write(path, res)
                print(task, source, res["items"][source]["accept_rate"],
                      res["items"][source]["spec_seed_pass_rate"], flush=True)
        results[task] = res
    lines = ["# D1(c) acquisition-gate check with the difficulty-alignment gate" if DGATE else "# D1(a) acquisition-gate check", "",
             "Unchanged `closedloop_auto` gates; Qwen3-32B solver for spec/fit/answerability, GPT-5.5 for the schema verdict.", ""]
    for task, res in results.items():
        lines += [f"## Request: {cfg['tasks'][task]['prompt']!r}", "",
                  f"Derived spec: task_type={res['spec']['task_type']}, answer_style={res['spec']['expected_answer_style']}, "
                  f"match={res['spec']['match_mode']}", "", "| HF dataset | Accepted by unchanged pipeline | Last gate event |",
                  "|---|---|---|"]
        for did, r in res["datasets"].items():
            last = (r["log"][-1] if r["log"] else "").replace("|", "/")[:160]
            lines.append(f"| {did} | {'yes' if r['accepted'] else 'no'} | {last} |")
        lines += ["", f"| Pool source | Item-level accept rate ({DRAWS} draws) | Seed-skill pass rate (n={PASS_N}) |", "|---|---:|---:|"]
        for src, r in res["items"].items():
            lines.append(f"| {src} | {r['accept_rate']:.0%} | {r['spec_seed_pass_rate']:.0%} |")
        lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
