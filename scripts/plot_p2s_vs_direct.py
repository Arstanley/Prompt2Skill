"""Aggregated headline figure: Prompt2Skill vs direct prompting.

Three benchmark groups (QA=SearchQA, Reading=SQuAD, Math=AIME); bars are
the unweighted mean over the four solvers (Qwen3-8B, Qwen3-32B, Claude
Haiku 4.5, GPT-5.5); red bold labels above each group give the
percentage-point gain. Values = shipped-system cells of the main results
table (REPORT-MAIN-RESULTS.md).

Usage: plot_p2s_vs_direct.py  ->  figures/p2s_vs_direct.{png,pdf}
"""
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = ["Qwen3-8B", "Qwen3-32B", "Haiku 4.5", "GPT-5.5"]
DATA = [
    ("QA\n(SearchQA)", [0.433, 0.613, 0.857, 0.843],
     [0.659, 0.792, 0.839, 0.874]),
    ("Reading\n(SQuAD)", [0.737, 0.695, 0.416, 0.649],
     [0.825, 0.820, 0.794, 0.846]),
    ("Math\n(AIME)", [0.200, 0.217, 0.458, 0.525],
     [0.175, 0.242, 0.517, 0.867]),
]

COL_DIRECT = "#a3a19a"
COL_P2S = "#2a78d6"
COL_DELTA = "#c1121f"
COL_INK2 = "#52514e"

mean = lambda a: sum(a) / len(a)

fig, ax = plt.subplots(figsize=(5, 4.0), dpi=300)
bar_w, gap = 0.32, 0.04
for gi, (label, direct, p2s) in enumerate(DATA):
    md, mp = mean(direct), mean(p2s)
    x1, x2 = gi - bar_w / 2 - gap / 2, gi + bar_w / 2 + gap / 2
    ax.bar(x1, md, bar_w, color=COL_DIRECT, zorder=3)
    ax.bar(x2, mp, bar_w, color=COL_P2S, zorder=3)
    for x, v in ((x1, md), (x2, mp)):
        ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                fontsize=8.5, color=COL_INK2)
    ax.text(gi, max(md, mp) + 0.075, f"+{(mp - md) * 100:.1f}%",
            ha="center", va="bottom", fontsize=13,
            color=COL_DELTA, fontweight="bold")

ax.set_xticks(range(len(DATA)))
ax.set_xticklabels([d[0] for d in DATA], fontsize=12, fontweight='bold')
ax.set_ylabel("Test performance", fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.yaxis.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
for label in ax.get_yticklabels():
    label.set_fontweight('bold')
ax.tick_params(axis="y", labelsize=10)
ax.grid(axis="y", color="#e5e4e0", linewidth=0.8, zorder=0)
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#c9c8c3")
ax.legend(["Direct prompting", "Prompt2Skill"], frameon=False,
          prop={'weight': 'bold', 'size': 11},
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()

out = ROOT / "figures"
out.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"p2s_vs_direct.{ext}", bbox_inches="tight")
print("wrote", out / "p2s_vs_direct.png")
