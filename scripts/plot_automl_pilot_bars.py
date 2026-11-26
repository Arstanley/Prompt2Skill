"""Plot the historical AutoML table; these are not budget-sweep results."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/automl_pilot"
# Exact displayed values from paper/automl_appendix.tex and the requested table.
DATA = [
    ("MCoNaLa-ja", "mconala_ja", 11.39, 37.01),
    ("Temporal", "temporal", 15.06, 54.37),
]


def draw_panel(ax, title, baseline, mean):
    ax.bar([0, 1], [baseline, mean], width=0.55,
           color=["#C16A28", "#2266B5"], zorder=3)
    ax.text(0, baseline + 2.5, f"{baseline:.2f}", ha="center", va="bottom", fontsize=11)
    ax.text(1, mean + 2.5, f"{mean:.2f}",
            ha="center", va="bottom", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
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


def save(fig, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=240,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    for ax, (title, _, baseline, mean) in zip(axes, DATA):
        draw_panel(ax, title, baseline, mean)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.13, top=0.85, wspace=0.30)
    save(fig, "automl_comparison")
    for title, stem, baseline, mean in DATA:
        fig, ax = plt.subplots(figsize=(3.8, 3.5))
        draw_panel(ax, title, baseline, mean)
        fig.tight_layout()
        save(fig, stem)
    print(OUT / "automl_comparison.pdf")


if __name__ == "__main__":
    main()
