"""p2s CLI: run / resume / analyze / op-test."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import Config, load_config
from .llm_bridge import LLMConfig


def _llm_from_args(args) -> LLMConfig:
    return LLMConfig(base_url=args.llm_base_url, model=args.llm_model)


def cmd_run(args) -> None:
    cfg = load_config(args.config) if args.config else Config()
    run_dir = Path(args.run_dir or f"runs/{cfg.run.name}")
    from .engine import Engine
    engine = Engine(cfg, run_dir, llm=_llm_from_args(args))
    if cfg.policy.name == "gepa_loop":
        from .baselines.gepa_loop import run_gepa_baseline
        rep = run_gepa_baseline(cfg, run_dir, engine)
    else:
        rep = asyncio.run(engine.run(max_steps=args.max_steps))
    print(json.dumps(rep, indent=2))


def cmd_analyze(args) -> None:
    from .graph.store import GraphStore, read_jsonl
    run_dir = Path(args.run_dir)
    store = GraphStore(run_dir)
    rows = []
    for meta in store.nodes():
        s = store.summary(meta.node_id)
        rows.append((s.mean if s.n else -1, meta.node_id, meta.op, meta.branch_id,
                     s.n, s.passes, s.cost_usd))
    rows.sort(reverse=True)
    print(f"{'node':<16} {'op':<12} {'branch':<8} {'mean':>6} {'n':>4} {'passes':>6}")
    for mean, nid, op, br, n, passes, _ in rows:
        print(f"{nid:<16} {op:<12} {br:<8} {mean if mean >= 0 else float('nan'):>6.2f} {n:>4} {passes:>6}")
    events = read_jsonl(run_dir / "budget.jsonl")
    tok = sum(e.get("in_tok", 0) + e.get("out_tok", 0) for e in events)
    rolls = sum(1 for e in events if e.get("kind") == "rollout")
    print(f"\ntotal tokens: {tok:,}   rollouts: {rolls}")


def cmd_report(args) -> None:
    from .analyze.report import render_report
    print(render_report([Path(d) for d in args.run_dirs]))


def main() -> None:
    ap = argparse.ArgumentParser(prog="p2s")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-32B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run (or resume) an experiment")
    p.add_argument("-c", "--config")
    p.add_argument("--run-dir")
    p.add_argument("--max-steps", type=int, default=10**6)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("analyze", help="summarize a run directory")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("report", help="matched-budget comparison across runs")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
