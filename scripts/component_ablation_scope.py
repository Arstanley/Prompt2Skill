"""Explicit scheduling override; never changes frozen per-run configuration."""
from pathlib import Path

from prompt2skill.ablation import read_json
from finish_paper_ablations import OUT, plan as original_plan


def plan(cfg, out=OUT):
    path = out/"component-schedule.json"
    if not path.exists():
        return original_plan(cfg)
    schedule = read_json(path)
    rows = [r for r in original_plan(cfg) if r["seed"] in schedule["seeds"]
            and r["task"] in schedule["tasks"] and r["arm"] in schedule["arms"]]
    if len(rows) != schedule["expected"] or not rows:
        raise ValueError("Component schedule is not a valid subset of the frozen plan")
    return rows


def status(out, cfg):
    rows = plan(cfg, out)
    return {"total":len(rows),
            "optimized":sum((out/"runs"/r["task"]/f"rep{r['seed']}"/r["arm"]/"selection.json").exists() for r in rows),
            "evaluated":sum((out/"runs"/r["task"]/f"rep{r['seed']}"/r["arm"]/"evaluation.json").exists() for r in rows),
            "acquisition_failures":sum(any(p.name.startswith(f"{r['task']}-{r['seed']}-") for r in rows)
                                       for p in (out/"failures").glob("*.json"))}
