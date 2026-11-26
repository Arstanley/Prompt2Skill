"""Plot audited AutoML run endpoints against recorded P2S rollout usage.

The archive has no matched budget sweep. Do not connect P2S runs into a
learning curve or interpret the baseline's horizontal score reference as one.

Usage: .venv/bin/python scripts/plot_automl_budget.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs/automl-appendix-audit-20260923/results.json"
OUT = ROOT / "figures/automl_budget"
TASKS = {"mconala": "MCoNaLa-ja", "temporal": "Temporal"}
BLUE = "#2266B5"
ORANGE = "#C16A28"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect() -> tuple[list[dict], dict]:
    audit = json.loads(AUDIT.read_text())
    scores = {row["label"]: row for row in audit["results"]}
    points = []
    references = {}
    for task in TASKS:
        for run, suffix in enumerate(("", "-rep2", "-rep3"), 1):
            label = (f"{task}-pe-32b" if run == 1
                     else f"{task}-pe-loop-32b{suffix}")
            score = scores[label]
            predictions = ROOT / score["source"]
            if sha256(predictions) != score["source_sha256"]:
                raise ValueError(f"Predictions changed since audit: {predictions}")
            ledger = ROOT / "work" / f"loop-{task}-pe-32b{suffix}" / "budget.jsonl"
            rows = [json.loads(line) for line in ledger.read_text().splitlines()
                    if line.strip()]
            refs = [row["ref"] for row in rows]
            if len(refs) != len(set(refs)):
                raise ValueError(f"Repeated ledger references: {ledger}")
            rollouts = sum(row["kind"] == "rollout" for row in rows)
            if not rollouts:
                raise ValueError(f"No recorded rollouts: {ledger}")
            points.append({
                "task": task, "method": "P2S", "run": run,
                "logged_optimization_rollouts": rollouts,
                "chrf_pp": score["chrf_pp"], "n_test": score["n"],
                "ledger": str(ledger.relative_to(ROOT)),
                "ledger_sha256": sha256(ledger),
                "prediction_source": score["source"],
                "prediction_sha256": score["source_sha256"],
            })
        baseline = scores[f"p2m-{task}"]
        if sha256(ROOT / baseline["source"]) != baseline["source_sha256"]:
            raise ValueError(f"Baseline predictions changed: {baseline['source']}")
        references[task] = {
            "method": "Prompt2Model (modified)",
            "chrf_pp": baseline["chrf_pp"], "n_test": baseline["n"],
            "logged_optimization_rollouts": None,
            "prediction_source": baseline["source"],
            "prediction_sha256": baseline["source_sha256"],
        }
    return points, references


def main() -> None:
    points, references = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = {
        "kind": "observed_run_endpoints_not_budget_sweep",
        "audit_sha256": sha256(AUDIT),
        "x_definition": "Count of kind=rollout entries in each P2S construction ledger; "
                        "includes construction-time probing and selection; excludes "
                        "operator calls and separately logged benchmark inference.",
        "y_definition": "Corpus ChrF++ on the audited held-out evaluation items.",
        "limitations": [
            "P2S points are separate historical runs with different settings, not checkpoints.",
            "Prompt2Model horizontal lines are final-score references only; "
            "comparable rollout costs and intermediate test scores were not recorded.",
            "Rollout counts omit operator-call cost and fine-tuning compute.",
            "Backbones and demonstration access differ between methods.",
        ],
        "points": points, "score_references": references,
    }
    (OUT / "data.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (OUT / "points.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 12,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
    for ax, (task, name) in zip(axes, TASKS.items()):
        rows = [p for p in points if p["task"] == task]
        baseline = references[task]["chrf_pp"]
        ax.axhline(baseline, color=ORANGE, linewidth=1.6,
                   linestyle=(0, (5, 3)), zorder=2)
        ax.scatter([p["logged_optimization_rollouts"] for p in rows],
                   [p["chrf_pp"] for p in rows], s=55, color=BLUE,
                   edgecolors="white", linewidths=0.9, zorder=4)
        for p in rows:
            offset = (8, 8)
            ha = "left"
            if task == "temporal" and p["run"] == 3:
                offset, ha = (-8, 8), "right"
            ax.annotate(f"Run {p['run']}",
                        (p["logged_optimization_rollouts"], p["chrf_pp"]),
                        xytext=offset, textcoords="offset points",
                        ha=ha, fontsize=8, color=BLUE)
        ax.text(1090, baseline + 2.3, f"Final-score reference: {baseline:.2f}",
                color=ORANGE, fontsize=8)
        ax.set_title(f"{name}  ($n={rows[0]['n_test']}$)", loc="left", pad=12)
        ax.set_xlim(950, 2300)
        ax.set_ylim(0, 82)
        ax.set_xticks([1000, 1500, 2000])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B8BDC5")
        ax.tick_params(length=3, color="#B8BDC5")
    axes[0].set_ylabel("Held-out performance (ChrF++)")
    fig.supxlabel("Logged optimization rollouts (P2S)", y=0.14, fontsize=10)
    handles = [
        Line2D([], [], color=BLUE, marker="o", linestyle="none", markersize=6,
               label="P2S: completed runs"),
        Line2D([], [], color=ORANGE, linestyle=(0, (5, 3)), linewidth=1.6,
               label="Modified Prompt2Model: final score"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=2, frameon=False, fontsize=9)
    fig.text(0.5, 0.045,
             "Separate runs with different settings; dashed lines are score references, not budget curves.",
             ha="center", color="#555D69", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.28, top=0.81, wspace=0.15)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"observed_endpoints.{extension}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for p in points:
        print(f"{p['task']} run {p['run']}: "
              f"{p['logged_optimization_rollouts']} rollouts, {p['chrf_pp']:.2f} ChrF++")
    print(f"Saved figure and source data in {OUT}")


if __name__ == "__main__":
    main()
