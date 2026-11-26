"""Plot the completed matched-budget comparison without making model calls.

Usage: python scripts/plot_p2s_vs_skillopt.py
Outputs: figures/p2s_vs_skillopt.{pdf,png,svg,json}, paper/p2s_vs_skillopt_table.tex
P2S denotes the standalone tie-order control; provenance is retained in JSON.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string

os.environ.setdefault("MPLCONFIGDIR", "/tmp/autoskill-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
PILOT = "reviewer-seed-envelope-repair"
CONTROL = "reviewer-tie-order-control"
SKILLOPT = "reviewer-skillopt"
ARMS = [
    ("p2s_control", "P2S", "#41978E"),
    ("skillopt", "SkillOpt", "#9672AF"),
]
BENCHMARKS = [("searchqa", "SearchQA", 1400), ("squad", "SQuAD", 1000)]
SCORER = ROOT / "runs/reviewer-comparisons/source/scripts/test_eval_squad.py"


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_results():
    # Load only the archived pure scoring functions; importing the evaluator
    # itself would pull in model-serving dependencies unnecessarily.
    names = {"squad_norm", "token_f1", "extract_answer"}
    functions = [node for node in ast.parse(SCORER.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    scoring = {"re": re, "Counter": Counter}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCORER), "exec"), scoring)
    normalize, f1, extract = [scoring[name] for name in
                              ("squad_norm", "token_f1", "extract_answer")]

    def containment_norm(text):
        text = re.sub(r"\b(a|an|the)\b", " ", str(text).lower().strip())
        return " ".join(text.translate(str.maketrans("", "", string.punctuation)).split())

    rows = []
    for task, _, expected_n in BENCHMARKS:
        test_path = ROOT / ("data/squad-test.json" if task == "squad" else
                            "third_party/skillopt_data/searchqa_split/test/items.json")
        targets = read(test_path)
        for arm, label, _ in ARMS:
            campaign = SKILLOPT if arm == "skillopt" else CONTROL
            filename = "skillopt_proxy.json" if arm == "skillopt" else "p2s_proxy.json"
            skill_path = ROOT / "runs" / campaign / "skills" / task / filename
            # The SearchQA control selects the exact same skill, so it reuses
            # the original predictions rather than conducting another test.
            evaluation_campaign = PILOT if arm == "p2s_control" and task == "searchqa" else campaign
            path = ROOT / "runs" / evaluation_campaign / "evaluations" / task / filename
            result, skill = read(path), read(skill_path)
            predictions = result["predictions"]
            assert result["n"] == len(predictions) == len(targets) == expected_n
            assert result["test_sha256"] == sha256(test_path)
            skill_hash = hashlib.sha256(json.dumps(skill["skill"], ensure_ascii=False,
                                                   sort_keys=True).encode()).hexdigest()
            assert skill_hash == result["skill_sha256"]
            if arm == "skillopt":
                assert skill["skill"] == (ROOT / skill["native_best_path"]).read_text()
                assert skill["external_selection_rollouts"] == 0
                assert skill["solver_evaluations"] <= skill["solver_cap"] == 7400
            correct, f1_scores = [], []
            for target, prediction in zip(targets, predictions):
                assert str(target["id"]) == prediction["id"] == prediction["benchmark_id"]
                answer = extract(prediction["response"])
                assert answer == prediction["prediction"]
                if task == "squad":
                    ok = any(normalize(gold) == normalize(answer) for gold in target["answers"])
                else:
                    ok = any(containment_norm(gold) and containment_norm(gold) in containment_norm(answer)
                             for gold in target["answers"])
                score = max(f1(gold, answer) for gold in target["answers"])
                assert bool(ok) == prediction["ok"]
                assert math.isclose(score, prediction["f1"], abs_tol=1e-12)
                correct.append(bool(ok))
                f1_scores.append(score)
            em, token_f1 = sum(correct) / expected_n, sum(f1_scores) / expected_n
            assert math.isclose(em, result["em"], abs_tol=1e-12)
            assert math.isclose(token_f1, result["f1"], abs_tol=1e-12)
            rows.append({"arm": arm, "label": label, "task": task, "n": expected_n,
                         "correct": sum(correct), "em": em, "f1": token_f1,
                         "evaluation": str(path.relative_to(ROOT)), "evaluation_sha256": sha256(path),
                         "skill": str(skill_path.relative_to(ROOT)), "skill_sha256": skill_hash,
                         "test_sha256": result["test_sha256"], "per_item_scores_verified": True})
    return rows


def write_table(rows):
    values = {(row["arm"], row["task"]): row for row in rows}
    metrics = [("searchqa", "em"), ("squad", "em"), ("squad", "f1")]
    best = {metric: max(values[arm, metric[0]][metric[1]] for arm, _, _ in ARMS)
            for metric in metrics}
    table_rows = []
    for arm, label, _ in ARMS:
        cells = []
        for task, metric in metrics:
            value = values[arm, task][metric]
            cell = f"{100 * value:.2f}"
            if value == best[task, metric]:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        table_rows.append(label + " & " + " & ".join(cells) + r" \\")
    text = r"""% Auto-generated by scripts/plot_p2s_vs_skillopt.py.
% Requires \usepackage{booktabs,wrapfig} in the preamble.
\begin{wraptable}{r}{0.50\linewidth}
    \centering
    \small
    \setlength{\tabcolsep}{3pt}
    \caption{Matched-budget results (\%; one run per task).
    P2S uses the standalone tie-breaking order, replayed post hoc
    on frozen validation scores.}
    \label{tab:skillopt_comparison}
    \begin{tabular}{@{}lccc@{}}
    \toprule
    Method & \shortstack{SearchQA\\EM} & \shortstack{SQuAD\\EM} & \shortstack{SQuAD\\F1} \\
    \midrule
""" + "\n".join("    " + row for row in table_rows) + r"""
    \bottomrule
    \end{tabular}
\end{wraptable}
"""
    path = ROOT / "paper/p2s_vs_skillopt_table.tex"
    path.write_text(text)
    print(path)


def main():
    rows = load_results()
    write_table(rows)
    values = {(row["arm"], row["task"]): 100 * row["em"] for row in rows}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.6, 3.65))
    fig.subplots_adjust(left=.10, right=.99, bottom=.16, top=.76)
    width = .28
    for index, (arm, label, color) in enumerate(ARMS):
        xs = [i + (index - (len(ARMS) - 1) / 2) * (width + .025) for i in range(len(BENCHMARKS))]
        ys = [values[arm, task] for task, _, _ in BENCHMARKS]
        bars = ax.bar(xs, ys, width, color=color, edgecolor="white", linewidth=.6, zorder=3)
        for bar, value in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=10, color="#26323B")
    ax.set_xticks(range(len(BENCHMARKS)))
    ax.set_xticklabels([title for _, title, _ in BENCHMARKS], fontsize=12)
    ax.set_xlim(-.6, len(BENCHMARKS) - .4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Test EM (%)", labelpad=10)
    ax.grid(axis="y", color="#E4E8EB", linewidth=.7, zorder=0)
    ax.tick_params(axis="both", length=0, pad=7, colors="#38434C")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#BBC3C9")
    fig.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in ARMS],
               loc="upper center", bbox_to_anchor=(.54, .99), ncol=len(ARMS), frameon=False,
               handlelength=1.4, handleheight=.9, columnspacing=1.5, fontsize=10)
    ax.set_title("Qwen3-8B · Same proxy data · 7,400-evaluation cap", fontsize=10.5, pad=13)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        path = out / f"p2s_vs_skillopt.{ext}"
        fig.savefig(path, dpi=300, bbox_inches=None, facecolor="white")
        print(path)
    (out / "p2s_vs_skillopt.json").write_text(json.dumps({
        "solver": "Qwen3-8B", "editor": "GPT-5.5", "adaptation_evaluation_cap_per_task": 7400,
        "metric": {"searchqa": "Question-only containment EM", "squad": "Normalized exact match"},
        "dimensions_inches": [7.6, 3.65], "scorer_sha256": sha256(SCORER),
        "error_bars": "Not estimated: one optimization run per method and task",
        "selection_control": "Post-hoc replay with the standalone driver's tie order on frozen validation scores; not a separate optimization run. SearchQA reuses unchanged predictions; SQuAD evaluates the changed selection.",
        "budget_note": "Maximum solver evaluation allocation is matched; realized usage can differ. Editor tokens and cost are reported separately in paper/reviewer_skillopt.md.",
        "results": rows,
    }, indent=2) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
