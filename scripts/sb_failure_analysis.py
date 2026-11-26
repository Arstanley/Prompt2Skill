"""Why SpreadsheetBench gains vanish for frontier solvers: failure analysis.

Reads existing per-item test records + agent traces (no new rollouts):
  1. failure taxonomy per run (pass / no output file / expected cell empty /
     wrong value / other) from the comparator message;
  2. premature completion: first assistant turn is exactly
     "ACTION: TASK_COMPLETE" (no tool call yet);
  3. formula writing: whether the agent's code assigned an Excel formula
     string to a cell. openpyxl saves formulas without cached values and the
     comparator loads outputs with data_only=True, so such cells read None
     unless the agent recalculated (scorer does not);
  4. pass rate on test tasks whose instruction asks for a formula/function
     vs the rest, and the same share in the synthetic training pool;
  5. paired flips between runs of an identical skill (harness noise).

Usage: python scripts/sb_failure_analysis.py
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs/sb-test-evals/test_eval"
DATASET = (ROOT / "third_party/Trace2Skill/data/spreadsheetbench_verified/"
           "spreadsheetbench_verified_400/dataset.json")
SPLIT = ROOT / "runs/sb-test-evals/split.json"
SYNTH_POOLS = [ROOT / "work/loop-sb-haiku/pool/dataset.json",
               ROOT / "work/loop-sb-gpt55/pool/dataset.json"]

RUNS = ["sb-direct-8b", "sb-draft-8b", "sb-direct", "sb-draft",
        "sb-direct-haiku", "sb-seed-haiku", "sb-loop-haiku",
        "sb-direct-gpt55", "sb-direct-gpt55-r2", "sb-seed-gpt55", "sb-loop-gpt55"]
TRACE_RUNS = [r for r in RUNS if "haiku" in r or "gpt55" in r]
IDENTICAL_PAIRS = [("sb-seed-haiku", "sb-loop-haiku"),
                   ("sb-direct-gpt55", "sb-direct-gpt55-r2"),
                   ("sb-direct-gpt55", "sb-direct-gpt55-r3")]

FORMULA_REQUEST = re.compile(r"formula|=\s*[A-Z]+\(|\bfunction\b", re.I)
FORMULA_WRITE = re.compile(
    r"""(\]\s*=\s*f?["']=|\.value\s*=\s*f?["']=|["']=(SUM|IF|INDEX|VLOOKUP|"""
    r"""XLOOKUP|COUNTIFS?|SUMIFS?|TEXT|IFERROR|MATCH|LEFT|RIGHT|MID|CONCAT|"""
    r"""ROUND|AVERAGE|MAX|MIN|DATE|SUMPRODUCT|FILTER|UNIQUE|LOOKUP|ISNUMBER|"""
    r"""AND|OR)\()""", re.I)


def records(run: str) -> list[dict]:
    return [json.loads(line) for line in open(EVAL / f"{run}-records.jsonl")]


def category(r: dict) -> str:
    tail = r.get("verifier_output_tail") or ""
    if r.get("passed"):
        return "pass"
    if "Output file not found" in tail:
        return "no_output"
    if "got 'None'" in tail:
        return "empty_cell"
    if "Value mismatch" in tail:
        return "wrong_value"
    return "other"


def assistant_turns(r: dict) -> list[str]:
    with gzip.open(r["trace_path"], "rt") as fh:
        return [e.get("content") or "" for e in map(json.loads, fh)
                if e.get("role") == "assistant"]


def main() -> None:
    real = {str(x["id"]): x for x in json.loads(DATASET.read_text())}
    test_ids = set(map(str, json.loads(SPLIT.read_text())["test"]))
    formula_tasks = {t for t in test_ids
                     if FORMULA_REQUEST.search(real[t]["instruction"])}

    print("## 1. Failure taxonomy (n=280 per run)")
    for run in RUNS:
        c = Counter(category(r) for r in records(run))
        print(f"{run:20s} " + "  ".join(
            f"{k}={c[k]:3d}" for k in
            ("pass", "no_output", "empty_cell", "wrong_value", "other")))

    print("\n## 2-3. Premature completion and formula writing (frontier runs)")
    for run in TRACE_RUNS:
        early, early_noout, xml_noout = 0, 0, 0
        written = Counter()
        for r in records(run):
            turns = assistant_turns(r)
            cat = category(r)
            if turns and turns[0].strip() == "ACTION: TASK_COMPLETE":
                early += 1
                early_noout += cat == "no_output"
            # tool calls in Anthropic XML instead of the harness's
            # "Action: {json}" format are never executed
            joined = "".join(turns)
            if cat == "no_output" and ("<function_calls>" in joined or "<invoke" in joined):
                xml_noout += 1
            if cat in ("pass", "empty_cell"):
                wrote = bool(FORMULA_WRITE.search(joined))
                written[(cat, wrote)] += 1
        print(f"{run:20s} first-turn TASK_COMPLETE {early:3d}/280 "
              f"(no output {early_noout:3d}) | no output w/ XML tool calls {xml_noout:3d}"
              f" | empty_cell wrote formula "
              f"{written[('empty_cell', True)]:3d}/"
              f"{written[('empty_cell', True)] + written[('empty_cell', False)]:3d}"
              f" | pass wrote formula {written[('pass', True)]:2d}/"
              f"{written[('pass', True)] + written[('pass', False)]:3d}")

    print(f"\n## 4. Formula-request tasks: {len(formula_tasks)}/{len(test_ids)} "
          f"test tasks ({len(formula_tasks) / len(test_ids):.0%})")
    for pool in SYNTH_POOLS:
        ds = json.loads(pool.read_text())
        k = sum(bool(FORMULA_REQUEST.search(x["instruction"])) for x in ds)
        print(f"synthetic pool {pool.parent.parent.name}: {k}/{len(ds)} ({k / len(ds):.0%})")
    for run in RUNS:
        rs = records(run)
        a = [bool(r["passed"]) for r in rs if r["task_id"] in formula_tasks]
        b = [bool(r["passed"]) for r in rs if r["task_id"] not in formula_tasks]
        print(f"{run:20s} formula tasks {sum(a) / len(a):.3f}   "
              f"other tasks {sum(b) / len(b):.3f}   overall {(sum(a) + sum(b)) / len(rs):.3f}")

    print("\n## 5. Identical-skill replicates (harness noise)")
    for x, y in IDENTICAL_PAIRS:
        rx = {r["task_id"]: bool(r["passed"]) for r in records(x)}
        ry = {r["task_id"]: bool(r["passed"]) for r in records(y)}
        both = rx.keys() & ry.keys()
        w = sum(ry[t] and not rx[t] for t in both)
        l = sum(rx[t] and not ry[t] for t in both)
        print(f"{x} -> {y}: {sum(rx[t] for t in both) / len(both):.3f} -> "
              f"{sum(ry[t] for t in both) / len(both):.3f}  flips +{w}/-{l}")


if __name__ == "__main__":
    main()
