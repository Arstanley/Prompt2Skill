"""Render only completed, validated Qwen3-32B/full-Prompt2Model results."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/automl-full-prompt2model"
OUT = ROOT / "figures/automl_full_prompt2model"


def main():
    data = json.loads((SOURCE / "results.json").read_text())
    validation = json.loads((SOURCE / "validation.json").read_text())
    if data["completed"] != 12 or not validation["passed"]:
        raise RuntimeError("The full experiment must be complete and validated before plotting")
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    summary = []
    for ax, task, name in zip(axes, ["mconala", "temporal"], ["MCoNaLa-ja", "Temporal"]):
        means = []
        for method in ["p2m", "p2s"]:
            rows = [r for r in data["results"] if r["task"] == task and r["method"] == method]
            if sorted(r["seed"] for r in rows) != [0, 1, 2]:
                raise ValueError("Missing or duplicate seed")
            values = [r["chrf_pp"] for r in rows]
            means.append(statistics.mean(values))
            summary.append({"task": task, "method": method, "mean": statistics.mean(values),
                            "sample_sd": statistics.stdev(values), "runs": values})
        ax.bar([0, 1], means, width=0.55, color=["#C16A28", "#2266B5"], zorder=3)
        for x, value in enumerate(means):
            ax.text(x, value + 2.5, f"{value:.2f}", ha="center", va="bottom", fontsize=11)
        ax.set_title(name, fontsize=13, pad=12)
        ax.set_xticks([0, 1], ["Prompt2Model", "P2S"])
        ax.set_xlim(-0.65, 1.65)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Corpus ChrF++ (↑)")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B8BDC5")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.13, top=0.85, wspace=0.30)
    for extension in ["pdf", "png", "svg"]:
        fig.savefig(OUT / ("comparison." + extension), dpi=240, bbox_inches="tight", facecolor="white")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(OUT / "comparison.pdf")


if __name__ == "__main__":
    main()
