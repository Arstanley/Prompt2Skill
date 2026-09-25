"""Cross-run matched-budget report: best-so-far val pass rate vs cumulative tokens."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..graph.store import GraphStore, read_jsonl


@dataclass
class RunCurve:
    name: str
    policy: str
    points: list[tuple[int, float, str]]   # (cum_tokens_at_score_time, best_so_far, node)
    total_tokens: int
    n_rollouts: int
    best: float
    best_node: str


def run_curve(run_dir: Path) -> RunCurve:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    policy = manifest["config"]["policy"]["name"]
    budget = read_jsonl(run_dir / "budget.jsonl")
    # cumulative token spend keyed by timestamp
    spend = []
    cum = 0
    for ev in budget:
        cum += int(ev.get("in_tok", 0)) + int(ev.get("out_tok", 0))
        spend.append((ev["ts"], cum))

    def tokens_at(ts: str) -> int:
        last = 0
        for t, c in spend:
            if t <= ts:
                last = c
            else:
                break
        return last

    store = GraphStore(run_dir)
    # headline number: best mean among nodes evaluated on at least the full val
    # set once — event-time means mix rungs and overstate lucky small screens
    val_n = manifest["config"]["benchmark"]["split"]["val_tasks"]
    best, best_node = 0.0, ""
    for meta in store.nodes():
        s = store.summary(meta.node_id)
        if s.n >= val_n and s.mean > best:
            best, best_node = s.mean, meta.node_id
    points: list[tuple[int, float, str]] = []
    curve_best = 0.0
    for ev in read_jsonl(run_dir / "events.jsonl"):
        if ev.get("event") in ("scored", "promoted"):
            mean = float(ev.get("mean", 0.0))
            if mean > curve_best:
                points.append((tokens_at(ev["ts"]), mean, ev["node"]))
                curve_best = mean
    v_tokens = spend[-1][1] if spend else 0
    n_roll = sum(1 for e in budget if e.get("kind") == "rollout")
    return RunCurve(name=run_dir.name, policy=policy, points=points,
                    total_tokens=v_tokens, n_rollouts=n_roll,
                    best=best, best_node=best_node)


def render_report(run_dirs: list[Path]) -> str:
    curves = [run_curve(d) for d in run_dirs]
    lines = [f"{'run':<22} {'policy':<22} {'best':>6} {'node':<16} "
             f"{'rollouts':>8} {'Mtok':>7}"]
    for c in curves:
        lines.append(f"{c.name:<22} {c.policy:<22} {c.best:>6.2f} "
                     f"{c.best_node:<16} {c.n_rollouts:>8} "
                     f"{c.total_tokens / 1e6:>7.2f}")
    lines.append("")
    for c in curves:
        lines.append(f"-- {c.name} best-so-far curve (Mtok -> best):")
        lines.append("   " + "  ".join(f"{tok/1e6:.2f}:{b:.2f}"
                                       for tok, b, _ in c.points) or "   (no scores)")
    return "\n".join(lines)
