"""Plot grouped bars for Qwen3-8B demonstrations with source details in metadata.

Usage: python scripts/plot_optional_examples.py
No model calls or changes to the frozen experiment protocol.
Outputs: figures/optional_examples/example_count.{pdf,png,svg,json}
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/autoskill-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scripts.make_main_table import ROWS

RUNS = ROOT / "runs/optional-examples"
BENCHMARKS = [("searchqa", "SearchQA", 1400), ("squad", "SQuAD", 1000)]
COLORS = {"Direct": "#8B6BB1", "P2S": "#3E9B87"}


def source(path):
    return {"path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_score(path, expected_n, *, predictions=False):
    data = json.loads(path.read_text())
    score = data.get("score", data.get("em", data.get("test_pass_rate")))
    if data["n"] != expected_n or not isinstance(score, (float, int)) or not 0 <= score <= 1:
        raise ValueError(f"Invalid evaluation: {path}")
    if predictions:
        rows = data["predictions"]
        if (len(rows) != expected_n
                or not math.isclose(sum(bool(r["ok"]) for r in rows) / expected_n,
                                    score, abs_tol=1e-12)):
            raise ValueError(f"Score does not match saved predictions: {path}")
    return score


def load_results():
    results = []
    references = []
    legacy = next(cells for model, cells in ROWS if model == "Qwen3-8B")
    for index, (task, _, n) in enumerate(BENCHMARKS):
        for k in (0, 1, 4):
            arm = "full" if k == 0 else f"examples_{k}"
            for method in ("Direct", "P2S"):
                path = (RUNS / "fewshot" / task / "rep0" / f"k{k}.json"
                        if method == "Direct" else
                        RUNS / "runs" / task / "rep0" / arm / "evaluation.json")
                row = {"benchmark": task, "examples": k, "method": method,
                       "score": None, "n": n, "replicates": 1}
                if path.exists():
                    row.update(score=read_score(path, n, predictions=True),
                               status="completed", source=source(path))
                else:
                    failure = RUNS / "failures" / f"{task}-k{k}.json"
                    row["status"] = "failed" if method == "P2S" and failure.exists() else "missing"
                    if row["status"] == "failed":
                        row.update(reason=json.loads(failure.read_text())["reason"],
                                   source=source(failure))
                results.append(row)
        directory, bases = legacy[3 * index + 2]
        paths = [ROOT / directory / f"{base}.json" for base in bases]
        scores = [read_score(path, n) for path in paths]
        references.append({"benchmark": task, "examples": 0, "method": "P2S",
                           "score": statistics.mean(scores), "n": n,
                           "replicates": len(scores), "std": statistics.stdev(scores),
                           "role": "Main-table reference; different optimization and acquisition settings",
                           "sources": [source(path) for path in paths]})
    return results, references


def main():
    results, references = load_results()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.65), sharey=True)
    fig.subplots_adjust(left=.10, right=.99, bottom=.18, top=.78, wspace=.12)
    counts = (0, 1, 4)
    width = .34
    values = {(r["benchmark"], r["examples"], r["method"]): r["score"] for r in results}
    reference_values = {r["benchmark"]: r["score"] for r in references}
    for ax, (task, title, _) in zip(axes, BENCHMARKS):
        for method_index, method in enumerate(("Direct", "P2S")):
            for group_index, k in enumerate(counts):
                value = values[task, k, method]
                is_reference = value is None and k == 0 and method == "P2S"
                if is_reference:
                    value = reference_values[task]
                if value is None:
                    continue
                x = group_index + (method_index - .5) * (width + .035)
                y = 100 * value
                ax.bar(x, y, width, color=COLORS[method], edgecolor="white",
                       linewidth=.6, zorder=3)
                ax.text(x, y + 1.5, f"{y:.1f}", ha="center", va="bottom",
                        fontsize=9, color="#26323B")
        ax.set_title(title, fontsize=12, fontweight="semibold", pad=11)
        ax.set_xlabel("Input–output examples", labelpad=9)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts)
        ax.set_xlim(-.6, len(counts) - .4)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color="#E4E8EB", linewidth=.7, zorder=0)
        ax.tick_params(axis="both", length=0, pad=7, colors="#38434C")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#BBC3C9")
    axes[0].set_ylabel("Test score (%)", labelpad=10)
    handles = [Patch(facecolor=COLORS[method], label=method) for method in ("Direct", "P2S")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .99),
               ncol=len(handles), frameon=False, handlelength=1.4, handleheight=.9,
               columnspacing=2.2, fontsize=10.5)
    out = ROOT / "figures/optional_examples"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        path = out / f"example_count.{ext}"
        # Use the full fixed canvas, matching the seed-initialization figure.
        fig.savefig(path, dpi=300, bbox_inches=None, facecolor="white")
        print(path)
    (out / "example_count.json").write_text(json.dumps({
        "model": "Qwen3-8B",
        "metric": {"searchqa": "Question-only containment EM", "squad": "Exact match"},
        "results": results, "historical_references": references,
        "interpretation": "All bars use solid fills. Zero-example P2S bars show three-run main-table means with different acquisition and optimization settings; other bars show one run per condition. Missing matched evaluations remain missing in the source results. No error bars are shown.",
    }, indent=2) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
