"""Plot validated single-run seed-initialization results; no model calls.

Usage: python scripts/plot_seed_initialization.py
Outputs: figures/seed_initialization.{pdf,png,svg,json}
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/autoskill-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from prompt2skill.baselines.domain_skills import completed_score, digest, result_path


MODELS = [
    ("qwen8b", "Qwen3-8B", "seed-initialization-qwen8b"),
    ("qwen32b", "Qwen3-32B", "seed-initialization"),
    ("gpt55", "GPT-5.5", "seed-initialization-gpt55"),
]
BENCHMARKS = [("searchqa", "SearchQA"), ("squad", "SQuAD")]
ARMS = [
    ("usual-seed", "Usual seed", "#477CA8"),
    ("off-the-shelf-seed", "Off-the-shelf seed", "#E3A044"),
]


def load_results():
    rows = []
    for solver, name, campaign in MODELS:
        for benchmark, _ in BENCHMARKS:
            for arm, _, _ in ARMS:
                path = result_path(benchmark, solver, "p2s", 1, ROOT / "runs" / campaign / arm)
                value = completed_score(path)
                if value is None:
                    raise ValueError(f"Missing validated result: {path}")
                data = json.loads(path.read_text())
                expected = 1400 if benchmark == "searchqa" else 1000
                if data["n"] != expected:
                    raise ValueError(f"Unexpected test size: {path}")
                rows.append({"model": name, "solver": solver, "benchmark": benchmark,
                             "initialization": arm, "replicate": 1, "score": value,
                             "n": expected, "summary_path": str(path.relative_to(ROOT)),
                             "summary_sha256": digest(path.read_bytes())})
    return rows


def main():
    rows = load_results()
    values = {(r["solver"], r["benchmark"], r["initialization"]): 100 * r["score"] for r in rows}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.65), sharey=True)
    fig.subplots_adjust(left=.10, right=.99, bottom=.18, top=.78, wspace=.12)
    width = .34
    for ax, (benchmark, title) in zip(axes, BENCHMARKS):
        for index, (arm, label, color) in enumerate(ARMS):
            xs = [i + (index - .5) * (width + .035) for i in range(len(MODELS))]
            ys = [values[solver, benchmark, arm] for solver, _, _ in MODELS]
            bars = ax.bar(xs, ys, width, color=color, edgecolor="white", linewidth=.6, zorder=3)
            for bar, value in zip(bars, ys):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}",
                        ha="center", va="bottom", fontsize=9, color="#26323B")
        ax.set_title(title, fontsize=12, fontweight="semibold", pad=11)
        ax.set_xlabel("Solver", labelpad=9)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([name for _, name, _ in MODELS], fontsize=10)
        ax.set_xlim(-.6, len(MODELS) - .4)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color="#E4E8EB", linewidth=.7, zorder=0)
        ax.tick_params(axis="both", length=0, pad=7, colors="#38434C")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#BBC3C9")
    axes[0].set_ylabel("Test score (%)", labelpad=10)
    fig.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in ARMS],
               loc="upper center", bbox_to_anchor=(.54, .99), ncol=2, frameon=False,
               handlelength=1.4, handleheight=.9, columnspacing=2.2, fontsize=10.5)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        path = out / f"seed_initialization.{ext}"
        # Use the full fixed canvas, matching the optional-examples figure.
        fig.savefig(path, dpi=300, bbox_inches=None, facecolor="white")
        print(path)
    (out / "seed_initialization.json").write_text(json.dumps({
        "source": "Validated saved seed-initialization evaluations, replicate 1",
        "metric": {"searchqa": "Question-only containment EM", "squad": "Exact match"},
        "error_bars": "Not estimated: one optimization-and-test run per condition",
        "results": rows,
    }, indent=2) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
