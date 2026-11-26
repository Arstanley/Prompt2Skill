"""E3 report: acquisition outcome and test scores per task.

Reads runs/e3-acquisition/<task>/{loop,eval}; writes
runs/e3-acquisition/results.json and paper/e3_acquisition_results.md.
Paired bootstrap (B=1000, seed 0) over test items of P2S - Direct on the
task's primary metric. MCoNaLa-ja is scored on 207 items, excluding the
three test items used as demonstrations in the request.

Usage: .venv/bin/python scripts/e3_report.py
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from e3_acquisition import OUT, TASKS  # noqa: E402

MD = ROOT / "paper/e3_acquisition_results.md"
B = 1000
PRIMARY = {"temporal": "ChrF++", "mconala": "ChrF++ (n=207)",
           "canada_tax_court_outcomes": "balanced acc.",
           "function_of_decision_section": "balanced acc.",
           "definition_extraction": "stemmed-match acc."}


def records(task: str, label: str) -> list[dict] | None:
    p = OUT / task / "eval" / f"{label}-records.jsonl"
    if not p.exists():
        return None
    recs = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        recs.setdefault(r["id"], r)
    if task == "temporal":
        order = [r["id"] for r in json.loads((ROOT / "data/temporal-test.json").read_text())]
    elif task == "mconala":
        skip = set(json.loads((ROOT / "data/mconala-pe-exclude-ids.json").read_text()))
        order = [r["id"] for r in json.loads((ROOT / "data/mconala-ja-test.json").read_text())
                 if r["id"] not in skip]
    else:
        order = [r["id"] for r in json.loads(
            (ROOT / f"data/e3/legalbench-{task}-test.json").read_text())]
    if not all(i in recs for i in order):
        return None
    return [recs[i] for i in order]


def metric(task: str):
    if task in ("temporal", "mconala"):
        import sacrebleu
        chrf = sacrebleu.CHRF(word_order=2)
        return lambda p, g: chrf.corpus_score(p, [g]).score
    from test_eval_legalbench import score
    return lambda p, g: 100 * score(task, p, g)["score"]


def acquisition(task: str) -> dict:
    d = OUT / task / "loop"
    st = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {}
    log = (OUT / task / "loop.log").read_text(errors="ignore") if (OUT / task / "loop.log").exists() else ""
    events = [ln.strip() for ln in log.splitlines() if ln.startswith("[auto banks]")]
    kinds = {"excluded": 0, "verdict": 0, "item-level gate": 0, "answerability": 0,
             "sample validation": 0, "skipped": 0, "accepted": 0}
    for e in events:
        for k in kinds:
            if k in e:
                kinds[k] += 1
                break
    final = re.findall(r"FINAL = (\S+)", log)
    saved = st.get("train", []) + st.get("frozen_val", []) + st.get("synth", [])
    return {
        "spec": {k: (st.get("spec") or {}).get(k) for k in
                 ("match_mode", "task_type", "expected_answer_style")},
        "banks": [b["id"] for b in st.get("banks", [])],
        "mode": "retrieval" if st.get("banks") else ("synthesis" if st else "not run"),
        "candidate_decisions": kinds, "decision_log": events,
        "saved_items": len(saved), "generated_items": sum(1 for i in saved if i.get("synth")),
        "accepted_edits": len(st.get("accepted", [])), "rounds": len(st.get("history", [])),
        "final_selection": final[-1] if final else None,
    }


def main() -> None:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    rng = random.Random(0)
    results = {}
    for t in TASKS:
        task = t["name"]
        row = {"acquisition": acquisition(task), "primary_metric": PRIMARY[task]}
        recs = {lab: records(task, lab) for lab in ("direct", "p2s")}
        f = metric(task)
        for lab, rs in recs.items():
            if rs:
                row[lab] = f([r["pred"] for r in rs], [r["gold"] for r in rs])
        if recs["direct"] and recs["p2s"]:
            g = [r["gold"] for r in recs["direct"]]
            pd, pp = [r["pred"] for r in recs["direct"]], [r["pred"] for r in recs["p2s"]]
            n = len(g)
            diffs = []
            for _ in range(B):
                ix = [rng.randrange(n) for _ in range(n)]
                gi = [g[i] for i in ix]
                diffs.append(f([pp[i] for i in ix], gi) - f([pd[i] for i in ix], gi))
            diffs.sort()
            row["diff"] = row["p2s"] - row["direct"]
            row["ci95"] = [diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]]
            row["n"] = n
        results[task] = row
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"
    lines = ["# E3: P2S's own data acquisition on few-demonstration tasks", "",
             "Qwen3-8B solver, GPT-5.5 reflector, main-table P2S recipe (5 rounds x 5 "
             "candidates). Each request contains the task instruction and the benchmark's "
             "demonstrations only. Benchmark-family datasets are blocked from acquisition and "
             "all test inputs are excluded. Direct uses the same request as its system prompt. "
             "One optimization run per task; CIs are paired bootstrap over test items.", "",
             "| Task | n | Metric | Direct | P2S | Δ [95% CI] | Acquisition | Banks | Saved items (generated) | Accepted edits | Selected |",
             "|---|---:|---|---:|---:|---|---|---|---|---:|---|"]
    for task, r in results.items():
        a = r["acquisition"]
        ci = (f"{r['diff']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
              if "diff" in r else "—")
        lines.append(f"| {task} | {r.get('n', '—')} | {r['primary_metric']} | "
                     f"{fmt(r.get('direct'))} | {fmt(r.get('p2s'))} | {ci} | {a['mode']} | "
                     f"{', '.join(a['banks']) or '—'} | {a['saved_items']} ({a['generated_items']}) | "
                     f"{a['accepted_edits']} | {a['final_selection'] or '—'} |")
    lines += ["", "## Acquisition decisions", ""]
    for task, r in results.items():
        a = r["acquisition"]
        lines.append(f"**{task}** — spec {a['spec']}; candidate outcomes {a['candidate_decisions']}")
        lines += [f"- `{e[:220]}`" for e in a["decision_log"]] or ["- (no discovery log)"]
        lines.append("")
    lines += ["Regenerate with `.venv/bin/python scripts/e3_report.py`."]
    MD.write_text("\n".join(lines) + "\n")
    print(json.dumps({k: {x: v.get(x) for x in ("direct", "p2s", "diff", "ci95")}
                      for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()
