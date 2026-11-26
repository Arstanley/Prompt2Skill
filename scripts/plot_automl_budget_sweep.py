"""Plot measured curves from the fixed AutoML training-data-budget sweep."""
from pathlib import Path
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/automl-budget-sweep/results.json"
OUT = ROOT / "figures/automl_budget"


def main():
    data = json.loads(SOURCE.read_text())
    if data["completed"] != data["expected"]:
        raise ValueError("The predeclared sweep must finish before drawing the full curves")
    cfg, rows = data["config"], data["results"]
    names = {"mconala": "MCoNaLa-ja", "temporal": "Temporal"}
    styles = {"p2s": ("P2S (Qwen3-8B)", "#2266B5", "o"),
              "p2m": ("Modified Prompt2Model (Flan-T5-base)", "#C16A28", "s")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), sharey=True)
    for ax, task in zip(axes, cfg["tasks"]):
        task_rows = [r for r in rows if r["task"] == task]
        for method, (label, color, marker) in styles.items():
            means, stds = [], []
            for budget in cfg["budgets"]:
                values = [r["chrf_pp"] for r in task_rows if r["method"] == method and r["budget"] == budget]
                if len(values) != len(cfg["seeds"]):
                    raise ValueError("Missing seed or budget")
                means.append(statistics.mean(values))
                stds.append(statistics.stdev(values) if len(values) > 1 else 0)
            ax.plot(cfg["budgets"], means, color=color, marker=marker, markersize=5.5, linewidth=1.8)
            if len(cfg["seeds"]) > 1:
                ax.fill_between(cfg["budgets"], [m - s for m, s in zip(means, stds)],
                                [m + s for m, s in zip(means, stds)], color=color, alpha=0.12)
        ax.set_title(f"{names[task]} ($n={task_rows[0]['n']}$)", loc="left", pad=12)
        ax.set_xscale("log")
        ax.set_xticks(cfg["budgets"], [f"{b:,}" for b in cfg["budgets"]])
        ax.minorticks_off()
        ax.set_xlim(min(cfg["budgets"]) * 0.9, max(cfg["budgets"]) * 1.12)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B8BDC5")
    axes[0].set_ylabel("Held-out performance (ChrF++)")
    fig.supxlabel("Training-data budget (labeled examples, including development sets)", y=0.12, fontsize=10)
    handles = [Line2D([], [], color=c, marker=m, linewidth=1.8, label=name) for name, c, m in styles.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=9)
    count_note = "One run per budget; no uncertainty estimates." if len(cfg["seeds"]) == 1 else "Mean ± sample SD across seeds."
    fig.text(0.5, 0.025, count_note + " Shared nested data and demonstrations; model backbones differ.",
             ha="center", fontsize=8, color="#555D69")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27, top=0.81, wspace=0.15)
    OUT.mkdir(exist_ok=True, parents=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"training_data_sweep.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved measured budget curves:", OUT / "training_data_sweep.pdf")


if __name__ == "__main__":
    main()
