"""Read-only aggregation of completed component ablations; no model calls."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from finish_paper_ablations import ARMS, OUT
from component_ablation_scope import plan
from prompt2skill.ablation import read_json, write_json
from paper_ablations import parse_json

LABELS = {"full": "Full P2S / fresh + statistical", "data_no_fit_gate": "Without conformance gate",
          "data_synthetic": "Synthesis from description", "accept_fresh_gain": "Fresh + gain only",
          "accept_reused_stat": "Reused + statistical", "accept_reused_gain": "Reused + gain only"}
DATA = ["full", "data_no_fit_gate", "data_synthetic"]
ACCEPT = ["full", "accept_fresh_gain", "accept_reused_stat", "accept_reused_gain"]
TASK_LABELS = {"searchqa": "SearchQA", "squad": "SQuAD"}


def records(out=OUT):
    cfg = read_json(ROOT / "configs/paper_ablations.json")
    rows = []
    for row in plan(cfg, out):
        folder = out / "runs" / row["task"] / f"rep{row['seed']}" / row["arm"]
        path = folder / "evaluation.json"
        if not path.exists():
            continue
        value = read_json(path)
        audit = value["audit"]
        accepted = [x for x in audit if x["accepted"]]
        rows.append({**row, "score": value["target"]["skill"]["score"],
            "seed_score": value["target"]["seed_skill"]["score"],
            "selected_seed": value["selection"]["skill"] == value["selection"]["seed_skill"],
            "test_gain": value["target"]["skill"]["score"]-value["target"]["seed_skill"]["score"],
            "proxy_gain": value["selection"]["validation_score"]-value["selection"]["seed_validation_score"],
            "accepted": len(accepted), "audited_candidates": len(audit),
            "negative_audit": sum(x["audit"]["gain"] < 0 for x in accepted),
            "accepted_audit_gain": stats.mean(x["audit"]["gain"] for x in accepted) if accepted else None})
    return rows


def cell(values):
    if not values:
        return "—"
    mean = 100*stats.mean(values)
    sd = f" ± {100*stats.stdev(values):.1f}" if len(values) > 1 else ""
    return f"{mean:.1f}{sd} (n={len(values)})"


def table(rows, arms):
    tasks = read_json(OUT/"component-schedule.json")["tasks"]
    lines = ["| Condition | " + " | ".join(TASK_LABELS[t]+" (%)" for t in tasks)+" |",
             "|---|"+"---:|"*len(tasks)]
    for arm in arms:
        cells = [cell([r["score"] for r in rows if r["task"] == task and r["arm"] == arm])
                 for task in tasks]
        lines.append("| " + " | ".join([LABELS[arm], *cells]) + " |")
    return lines


def paired(rows):
    result = []
    for task in dict.fromkeys(r["task"] for r in rows):
        control = {r["seed"]: r["score"] for r in rows if r["task"] == task and r["arm"] == "full"}
        for arm in ARMS[1:]:
            values = [r["score"]-control[r["seed"]] for r in rows
                      if r["task"] == task and r["arm"] == arm and r["seed"] in control]
            result.append({"task": task, "arm": arm, "n_pairs": len(values),
                           "mean_difference": stats.mean(values) if values else None,
                           "sd_difference": stats.stdev(values) if len(values) > 1 else None})
    return result


def quality(rows, out=OUT):
    results = []
    for row in rows:
        if row["arm"] not in DATA:
            continue
        path = out/"runs"/row["task"]/f"rep{row['seed']}"/row["arm"]/"quality-audit.json"
        if not path.exists():
            continue
        counts = {"sampled": 0, "input_fits": 0, "input_judged": 0,
                  "supported": 0, "incorrect": 0, "uncertain": 0, "unparsed": 0}
        for batch in read_json(path)["batches"]:
            expected = {x["id"] for x in batch["items"]}
            counts["sampled"] += len(expected)
            try:
                judgments = parse_json(batch["response"], list)
            except ValueError:
                judgments = []
            mapped, duplicates = {}, set()
            for judgment in judgments:
                if (not isinstance(judgment, dict) or not isinstance(judgment.get("id"), str)
                        or judgment["id"] not in expected):
                    continue
                item_id = judgment["id"]
                if item_id in mapped:
                    duplicates.add(item_id)
                mapped[item_id] = judgment
            for item_id in expected:
                result = mapped.get(item_id, {}) if item_id not in duplicates else {}
                if isinstance(result.get("input_fits"), bool):
                    counts["input_judged"] += 1
                    counts["input_fits"] += result["input_fits"]
                reference = result.get("reference")
                counts[reference if isinstance(reference, str) and reference in
                       {"supported", "incorrect", "uncertain"} else "unparsed"] += 1
        results.append({"task": row["task"], "seed": row["seed"], "arm": row["arm"], **counts})
    return results


def figures(rows, folder):
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    all_scores = [100*r["score"] for r in rows]
    padding = max(.8, (max(all_scores)-min(all_scores))*.15)
    for name, arms, labels in (
        ("data-agent", DATA, ["Full", "No conformance\ngate", "Description\nsynthesis"]),
        ("acceptance", ACCEPT, ["Fresh\nstatistical", "Fresh\ngain only", "Reused\nstatistical", "Reused\ngain only"])):
        tasks = read_json(OUT/"component-schedule.json")["tasks"]
        fig, axes = plt.subplots(1, len(tasks), figsize=(4*len(tasks), 3.3), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            for index, arm in enumerate(arms):
                values = [100*r["score"] for r in rows if r["task"] == task and r["arm"] == arm]
                if not values:
                    continue
                offsets = [(i-(len(values)-1)/2)*.09 for i in range(len(values))]
                ax.scatter([index+x for x in offsets], values, color="#366b9d", s=25, alpha=.65)
                if len(values) > 1:
                    ax.errorbar(index, stats.mean(values), yerr=stats.stdev(values),
                        fmt="_", color="black", capsize=4, markersize=15)
                ax.annotate(f"{stats.mean(values):.1f}", (index, stats.mean(values)),
                            xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
            ax.set_xticks(range(len(arms)), labels, fontsize=8)
            ax.set(title="SearchQA" if task == "searchqa" else "SQuAD", ylabel="Target score (%)")
            ax.set_ylim(min(all_scores)-padding, max(all_scores)+padding)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"{name}.{ext}", dpi=200)
        plt.close(fig)

    # Compare each proposal's selection-batch gain with its independent audit
    # gain. These are empirical measurements, not false-positive labels.
    tasks = read_json(OUT/"component-schedule.json")["tasks"]
    for task in tasks:
        fig, axes = plt.subplots(1, len(ACCEPT), figsize=(11, 3.1), sharex=True, sharey=True)
        for ax, arm, label in zip(axes, ACCEPT,
                ("Fresh + statistical", "Fresh + gain only", "Reused + statistical", "Reused + gain only")):
            points = []
            for row in rows:
                if row["task"] == task and row["arm"] == arm:
                    path = OUT/"runs"/task/f"rep{row['seed']}"/arm/"evaluation.json"
                    points.extend(read_json(path)["audit"])
            for accepted, color, marker, legend in (
                    (False, "#a7b1ba", "o", "Not accepted"),
                    (True, "#245f99", "D", "Accepted")):
                subset = [p for p in points if p["accepted"] == accepted]
                ax.scatter([100*p["acceptance"]["gain"] for p in subset],
                           [100*p["audit"]["gain"] for p in subset],
                           c=color, marker=marker, s=22, alpha=.8, label=legend)
            ax.axhline(0, color="gray", lw=.6)
            ax.axvline(0, color="gray", lw=.6)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("Acceptance gain (pp)", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Independent audit gain (pp)", fontsize=9)
        axes[-1].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"acceptance-audit-{task}.{ext}", dpi=200)
        plt.close(fig)


def main():
    rows = records()
    folder = ROOT / "paper"
    lines = ["Data Agent ablation", "", *table(rows, DATA), "",
             "Acceptance ablation", "", *table(rows, ACCEPT), "",
             "The reduced schedule has one optimization-and-test run per condition. "
             "No across-run standard deviation or repeatability claim is supported. "
             "The exact n is shown in every cell. Missing cells are not zero scores. "
             "Full P2S is shared between the tables.", "",
             "| Task | Acceptance condition | Accepted edits | Negative measured audit gain | Selected seed / runs |",
             "|---|---|---:|---:|---:|"]
    for task in ("searchqa", "squad"):
        for arm in ACCEPT:
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            if not group:
                continue
            n = sum(r["accepted"] for r in group)
            negative = sum(r["negative_audit"] for r in group)
            reversals = f"{negative}/{n}" if n else "—"
            selected_seed = sum(r["selected_seed"] for r in group)
            lines.append(f"| {TASK_LABELS[task]} | {LABELS[arm]} | {n} | {reversals} | "
                         f"{selected_seed}/{len(group)} |")
    lines += ["", "Audit gains use an independent 300-item proxy set consulted after optimization. "
              "Negative audit gains are noisy empirical reversals, not known false-positive rates.", "",
              "SQuAD reuses its previously frozen acquisition. All six conditions share "
              "its task specification and initial skill. SearchQA is outside the reduced scope.", "",
              "See component_ablations_protocol.md for acquisition repairs, frozen-run provenance, "
              "synthetic inspection exclusions, and resource accounting."]
    audits = quality(rows)
    lines += ["", "Blinded GPT-5.5 item-quality audit (not human-verified ground truth).", "",
              "| Task | Data condition | Input fits / judged | Supported | Incorrect | Uncertain | Unparsed |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for task in ("searchqa", "squad"):
        for arm in DATA:
            group = [r for r in audits if r["task"] == task and r["arm"] == arm]
            if not group:
                continue
            count = {key: sum(r[key] for r in group) for key in
                     ("input_fits", "input_judged", "supported", "incorrect", "uncertain", "unparsed")}
            cells = [TASK_LABELS[task], LABELS[arm], f"{count['input_fits']}/{count['input_judged']}",
                     *[str(count[k]) for k in ("supported", "incorrect", "uncertain", "unparsed")]]
            lines.append("| "+" | ".join(cells)+" |")
    (folder/"component_ablations_table.md").write_text("\n".join(lines)+"\n")
    write_json(OUT/"component-results.json", rows)
    write_json(OUT/"component-paired-differences.json", paired(rows))
    write_json(OUT/"component-quality-audit.json", audits)
    if rows:
        with (OUT/"component-results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    tasks = read_json(OUT/"component-schedule.json")["tasks"]
    tex = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{l"+"c"*len(tasks)+"}",
           r"\toprule", "Condition & "+" & ".join(TASK_LABELS[t] for t in tasks)+r" \\", r"\midrule"]
    for group, arms in (("Data Agent", DATA), ("Acceptance", ACCEPT)):
        tex.append(r"\multicolumn{"+str(len(tasks)+1)+r"}{l}{\textit{"+group+r"}} \\")
        for arm in arms:
            values = [cell([r["score"] for r in rows if r["task"]==task and r["arm"]==arm])
                      for task in tasks]
            values = [v.replace("±", r"$\pm$").replace("—", "---") for v in values]
            tex.append(LABELS[arm].replace(" / fresh + statistical", "")+" & "+" & ".join(values)+r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}", r"\caption{Component ablations with Qwen3-8B on SQuAD "
            r"(exact match, 1,000 test items). Scores are percentages; "
            r"one optimization-and-test run per condition, without across-run error bars. "
            r"Full P2S is a shared control.}", r"\label{tab:component_ablations}", r"\end{table}"]
    (folder/"component_ablations_table.tex").write_text("\n".join(tex)+"\n")
    figures(rows, ROOT/"figures/component_ablations")
    cfg = read_json(ROOT/"configs/paper_ablations.json")
    print(json.dumps({"evaluated": len(rows), "expected": len(plan(cfg)),
                      "table": str(folder/"component_ablations_table.md")}))


if __name__ == "__main__":
    main()
