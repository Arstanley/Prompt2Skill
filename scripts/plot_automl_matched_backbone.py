"""Plot validated matched-backbone results and the plain-Qwen baseline."""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main(backbone="32b"):
    source = ROOT / "runs/automl-matched-backbone" / backbone
    out = ROOT / "figures" / f"automl_matched_backbone_{backbone}"
    data = json.loads((source / "results.json").read_text())
    validation = json.loads((source / "validation.json").read_text())
    if data["completed"] != 12 or not validation["passed"]:
        raise RuntimeError("Completed, validated results are required")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    summary = []
    for ax, task, title in zip(axes, ["mconala", "temporal"], ["MCoNaLa-ja", "Temporal"]):
        means = []
        for method in ["p2s", "p2m", "baseline"]:
            if method == "baseline":
                rows = [r for r in data["controls"] if r["task"] == task and r["method"] == "prompt_only"]
                if len(rows) != 1:
                    raise ValueError("Exactly one plain-Qwen control is required per task")
            else:
                rows = sorted([r for r in data["results"] if r["task"] == task and r["method"] == method],
                              key=lambda r: r["seed"])
                if [r["seed"] for r in rows] != [0, 1, 2]:
                    raise ValueError("Missing or duplicate adaptation seed")
            values = [r["chrf_pp"] for r in rows]
            means.append(statistics.mean(values))
            summary.append({"task": task, "method": method, "mean": means[-1],
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                "runs": values})
        ax.bar([0, 1, 2], means, width=0.56, color=["#2266B5", "#C16A28", "#8D99A6"], zorder=3)
        for x, value in enumerate(means):
            ax.text(x, value + 2.5, f"{value:.2f}", ha="center", va="bottom", fontsize=11)
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xticks([0, 1, 2], ["p2s", "p2m", "baseline"])
        ax.set_xlim(-0.65, 2.65)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Corpus ChrF++ (↑)")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B8BDC5")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.13, top=0.85, wspace=0.28)
    for extension in ["pdf", "png", "svg"]:
        fig.savefig(out / f"comparison.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(out / "comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["32b", "8b"], default="32b")
    main(parser.parse_args().backbone)
