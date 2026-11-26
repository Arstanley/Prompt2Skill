"""Generate the main table with frozen domain baselines and explicit missing cells."""
from __future__ import annotations

import argparse
import json
import math
import sys
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import (
    BENCHMARKS, RUNS, SOLVERS, completed_score, result_path,
)


def cell(d: str, bases: list[str]) -> tuple[str, int]:
    vals = []
    for b in bases:
        p = ROOT / d / f"{b}.json"
        if p.exists():
            j = json.loads(p.read_text())
            vals.append(j.get("em", j.get("test_pass_rate")))
    if not vals:
        return "--", 0
    m = statistics.mean(vals)
    if len(vals) >= 3:
        s = statistics.stdev(vals)
        return f"{m:.3f} $\\pm$ {s:.3f}", len(vals)
    return f"{m:.3f}\\tnote{{p}}", len(vals)


def tri(base: str) -> list[str]:
    return [base, base + "-r2", base + "-r3"]


QA, SQ, MA, SB = ("runs/qa-qonly-evals", "runs/squad-evals",
                  "runs/math-evals", "runs/sb-test-evals/test_eval")

ROWS = [
    ("Qwen3-8B", [
        (QA, tri("qonly-qwen8b-direct")), (QA, tri("qonly-qwen8b-seed")),
        (QA, ["qonly-8b-diag", "qonly-8b-diag-rep2", "qonly-8b-diag-rep3"]),
        (SQ, tri("squad-direct-8b")), (SQ, tri("squad-seed-8b")),
        (SQ, tri("squad-autoloop-8b-rgpt")),
        (MA, tri("math-direct-8b")), (MA, tri("math-seed-8b")),
        (MA, tri("math-autoloop-8b-rgpt")),
        (SB, tri("sb-direct-8b")), (SB, tri("sb-seed-8b")),
        (SB, tri("sb-draft-8b")),
    ]),
    ("Qwen3-32B", [
        (QA, tri("qonly-direct")), (QA, tri("qonly-seed")),
        (QA, ["qonly-32b-diag", "qonly-32b-diag-rep2", "qonly-32b-diag-rep3"]),
        (SQ, tri("squad-direct")), (SQ, tri("squad-seed")),
        (SQ, tri("squad-autoloop-32b-rgpt")),
        (MA, tri("math-direct")), (MA, ["math-seed", "math-seed-r2", "math-seed-r3"]),
        (MA, tri("math-autoloop-rgpt")),
        (SB, tri("sb-direct")), (SB, tri("sb-seed")), (SB, tri("sb-draft")),
    ]),
    ("Claude Haiku 4.5", [
        (QA, tri("qonly-haiku-direct")), (QA, tri("qonly-haiku-seed")),
        (QA, tri("qonly-haiku-rgpt")),
        (SQ, tri("squad-direct-haiku")), (SQ, tri("squad-seed-haiku")),
        (SQ, tri("squad-autoloop-haiku-rgpt")),
        (MA, tri("math-direct-haiku")), (MA, tri("math-seed-haiku")),
        (MA, tri("math-autoloop-haiku-rgpt")),
        (SB, tri("sb-direct-haiku")), (SB, tri("sb-seed-haiku")),
        (SB, tri("sb-loop-haiku")),
    ]),
    ("GPT-5.5", [
        (QA, tri("qonly-gpt55-direct")), (QA, tri("qonly-gpt55-seed")),
        (QA, ["qonly-gpt55-loopv2", "qonly-gpt55-rgpt-r2", "qonly-gpt55-rgpt-r3"]),
        (SQ, tri("squad-direct-gpt55")), (SQ, tri("squad-seed-gpt55")),
        (SQ, tri("squad-autoloop-gpt55-rgpt")),
        (MA, tri("math-direct-gpt55")), (MA, tri("math-seed-gpt55")),
        (MA, tri("math-autoloop-gpt55-rgpt")),
        (SB, tri("sb-direct-gpt55")), (SB, tri("sb-seed-gpt55")),
        (SB, tri("sb-loop-gpt55")),
    ]),
]


def values(directory: str, bases: list[str], root: Path = ROOT) -> list[float]:
    scores = []
    for base in bases:
        path = root / directory / f"{base}.json"
        # This legacy run returned no model tokens for any item; its zero is an
        # infrastructure failure. Evidence is recorded in the baseline protocol.
        if directory == SB and base == "sb-direct-haiku-r3":
            continue
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        score = data.get("em", data.get("test_pass_rate"))
        if score is None:
            continue
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid result: {path}")
        scores.append(score)
    return scores


def table_rows(root: Path = ROOT, baseline_runs: Path = RUNS,
               include_seed: bool = False) -> list[tuple[str, str, list[list[float]]]]:
    rows = []
    for (solver, (name, _, _)), (_, legacy) in zip(SOLVERS.items(), ROWS):
        methods = ["Direct", "Off-the-shelf", "LLM-generated", r"\methodshort"]
        if include_seed:
            methods.insert(1, "Prompt-derived seed")
        for method in methods:
            cells = []
            for i, benchmark in enumerate(BENCHMARKS):
                if method in {"Off-the-shelf", "LLM-generated"}:
                    scores = [completed_score(result_path(benchmark, solver, method.lower(), rep, baseline_runs))
                              for rep in (1, 2, 3)]
                    cells.append([score for score in scores if score is not None])
                else:
                    offset = {"Direct": 0, "Prompt-derived seed": 1, r"\methodshort": 2}[method]
                    cells.append(values(*legacy[3 * i + offset], root=root))
            rows.append((name, method, cells))
    return rows


def format_cell(scores: list[float], bold: bool = False, markdown: bool = False) -> str:
    if not scores:
        return "—" if markdown else "--"
    mean = f"{statistics.mean(scores):.3f}"
    if bold:
        mean = f"**{mean}**" if markdown else rf"\textbf{{{mean}}}"
    if len(scores) == 3:
        std = f"{statistics.stdev(scores):.3f}"
        return f"{mean} ± {std}" if markdown else rf"\pmv{{{mean}}}{{{std}}}"
    return f"{mean} (r={len(scores)})" if markdown else mean + rf"\tnote{{{len(scores)}}}"


def render(rows, markdown: bool = False) -> str:
    lines = []
    if markdown:
        lines += ["| Solver | Method | SearchQA | SQuAD | AIME | Spreadsheet |",
                  "|---|---|---:|---:|---:|---:|"]
    else:
        lines.append(r"""% Auto-generated by scripts/make_main_table.py. Do not hand-edit values.
% Requires booktabs and threeparttable; assumes \methodshort is defined.
\providecommand{\pmv}[2]{\begin{tabular}[c]{@{}c@{}}#1\\[-3pt]{\scriptsize$\pm$#2}\end{tabular}}
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.05}
\caption{Main results with domain skill baselines. Off-the-shelf skills are
external artifacts with unverified authorship; LLM-generated skills are
authored once per domain by Qwen3-32B using only a domain brief. The same QA
skill is used for SearchQA and SQuAD; all baseline skills are fixed across
solvers. Values are mean ($\pm$ sample standard deviation beneath) over
three runs. Baselines replicate evaluations of fixed skills; text
\methodshort{} entries replicate end-to-end runs, and spreadsheet entries
evaluate selected system artifacts. Superscripts identify fewer completed runs; -- means
no completed evaluation. Bold marks the largest available mean per solver
and benchmark, without implying significance or a complete comparison.
SearchQA: question-only containment EM ($n=1400$); SQuAD v1.1: EM
($n=1000$); AIME: integer EM ($n=120$); SpreadsheetBench: specialized
agentic harness ($n\approx280$). Higher is better.}
\label{tab:main_results}
\begin{threeparttable}
\begin{tabular}{@{}llcccc@{}}
\toprule
Solver & Method & SearchQA & SQuAD & AIME & Spreadsheet \\
\midrule""")
    previous = None
    for name, method, cells in rows:
        peers = [r for r in rows if r[0] == name]
        best = [max((statistics.mean(r[2][i]) for r in peers if r[2][i]), default=None)
                for i in range(4)]
        rendered = [format_cell(c, bool(c) and statistics.mean(c) == best[i], markdown)
                    for i, c in enumerate(cells)]
        if markdown:
            lines.append("| " + " | ".join([name, "P2S" if method == r"\methodshort" else method, *rendered]) + " |")
        else:
            if previous is not None and previous != name:
                lines.append(r"\midrule")
            lines.append(" & ".join([name if name != previous else "", method, *rendered]) + r" \\")
        previous = name
    if markdown:
        lines += ["", "± denotes sample standard deviation across three runs; r=1/2 denotes incomplete replication.",
                  "— means no completed evaluation. New baselines require matching configuration and completion receipts."]
    else:
        lines.append(r"""\bottomrule
\end{tabular}
\begin{tablenotes}[flushleft]
\footnotesize
\item[1] One completed run; replication is incomplete.
\item[2] Two completed runs; replication is incomplete.
\item[] Spreadsheet \methodshort{} uses the selected system artifact:
data-informed drafts for Qwen, the seed for Haiku, and a selected loop
candidate for GPT-5.5. Baseline source revisions, authorship records, and
shared harness adaptations are specified in the domain-baseline protocol.
New spreadsheet baselines use 279 scorable tasks, excluding one range the
comparator cannot parse. The legacy Haiku Direct run with zero model tokens is excluded.
\end{tablenotes}
\end{threeparttable}
\end{table*}""")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("latex", "markdown"), default="latex")
    parser.add_argument("--baseline-runs", type=Path, default=RUNS)
    parser.add_argument("--include-seed", action="store_true", help="Also show the existing prompt-derived seed ablation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = render(table_rows(baseline_runs=args.baseline_runs, include_seed=args.include_seed),
                  markdown=args.format == "markdown")
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
