"""Legacy graph research CLI; the public paper workflow lives in auto.py."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import Config, load_config
from .llm_bridge import LLMConfig, solver_config


def _llm_from_args(args) -> LLMConfig:
    return solver_config(args.llm_base_url, args.llm_model)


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


def cmd_skill(args) -> None:
    """Legacy graph pipeline: prompt in -> optimized skill out.

    Pipeline: agentic data agent (spec -> tool-using build sessions with
    validated add_items delivery -> audit + calibration) -> TaskPackage pool ->
    X-GEPA -> best skill exported to <out>/skill/SKILL.md. Every stage's state
    lands under <out> and the whole thing is resume-safe.
    """
    import yaml
    from .budget import BudgetLedger
    from .llm_bridge import LLMBridge
    from .agents.data_agent1 import build_package_agentic

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "task_prompt.txt").write_text(args.prompt, encoding="utf-8")
    examples = json.loads(Path(args.examples).read_text()) if args.examples else None

    pool_dir = out / "pool"
    if not (pool_dir / "manifest.json").exists():
        bridge = LLMBridge(_llm_from_args(args),
                           BudgetLedger(out / "datagen-budget.jsonl"))
        manifest = build_package_agentic(
            bridge, args.prompt, pool_dir, examples=examples,
            n_items=args.n_items, seed=args.seed,
            llm_base_url=args.llm_base_url, llm_model=args.llm_model)
        print("pool:", json.dumps(manifest.get("counts", manifest)))
    adapter = "taskpkg"

    cfg_path = out / "config.yaml"
    if not cfg_path.exists():
        cfg_path.write_text(yaml.safe_dump({
            "run": {"name": out.name, "seed": args.seed, "budget_usd": None,
                    "max_rollouts": args.budget},
            "benchmark": {"adapter": adapter, "root": str(pool_dir),
                          "domains": ["taskpkg"],
                          "split": {"val_tasks": 0, "test_tasks": 0,
                                    "seed": args.seed}},
            "rollout": {"model": args.llm_model, "max_concurrent": 8,
                        "timeout_s": 600, "max_turns": 40, "train_batch": 0},
            "operator_llm": {"model": args.llm_model},
            "operators": {"enabled": ["draft", "gepa", "aggregate"]},
            "policy": {"name": "xgepa", "params": {}},
            "allocator": {"name": "halving", "rung0_tasks": 24,
                          "rungs": [{"tasks": "subset", "reps": 1},
                                    {"tasks": "full", "reps": 2}]},
        }))
    cfg = load_config(str(cfg_path))
    from .engine import Engine
    engine = Engine(cfg, out / "opt", llm=_llm_from_args(args))
    asyncio.run(engine.run(max_steps=args.max_steps))

    from .graph.store import GraphStore
    import shutil
    store = GraphStore(out / "opt")
    best, best_mean = None, -1.0
    for m in store.nodes():
        s = store.summary(m.node_id)
        if s.n >= 24 and s.mean > best_mean:
            best, best_mean = m.node_id, s.mean
    if best:
        dest = out / "skill"
        dest.mkdir(exist_ok=True)
        shutil.copy(store.skill_dir(best) / "SKILL.md", dest / "SKILL.md")
        print(json.dumps({"skill": str(dest / "SKILL.md"),
                          "node": best, "pool_val_score": round(best_mean, 3)}))
    else:
        print(json.dumps({"error": "no scored candidate produced"}))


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


def cmd_eval_node(args) -> None:
    """Held-out test evaluation — run ONCE per final candidate, reported with CI."""
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    from .config import Config
    cfg = load_config(args.config) if args.config else Config()
    if not args.config:  # rebuild from the run's own manifest
        import yaml as _yaml
        tmp = run_dir / ".manifest_cfg.yaml"
        tmp.write_text(_yaml.safe_dump(manifest["config"]), encoding="utf-8")
        cfg = load_config(tmp)
    from .engine import Engine
    engine = Engine(cfg, run_dir, llm=_llm_from_args(args))
    store = engine.store
    skill_dir = store.skill_dir(args.node_id)
    from .rollout.base import RolloutRequest
    from .ids import rollout_id as make_rollout_id

    async def go():
        reqs = [RolloutRequest(
            rollout_id=make_rollout_id(f"test-{args.node_id}", t.task_id, rep),
            node_id=f"test-{args.node_id}", skill_dir=skill_dir, task=t,
            replicate=rep, traces_dir=run_dir / "test_eval" / "traces")
            for t in engine.test_tasks for rep in range(args.reps)]
        return await asyncio.gather(*(engine.executor.run(r) for r in reqs))

    recs = asyncio.run(go())
    valid = [r for r in recs if r.passed is not None]
    passes = sum(r.passed for r in valid)
    from .graph.values import wilson_interval
    lo, hi = wilson_interval(passes, len(valid))
    out = {"node": args.node_id, "test_pass_rate": passes / len(valid) if valid else None,
           "n": len(valid), "wilson90": [round(lo, 3), round(hi, 3)],
           "errors": len(recs) - len(valid)}
    from .graph.store import write_json_atomic
    write_json_atomic(run_dir / "test_eval" / f"{args.node_id}.json", out)
    print(json.dumps(out, indent=2))


def cmd_report(args) -> None:
    from .analyze.report import render_report
    print(render_report([Path(d) for d in args.run_dirs]))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m prompt2skill.research_cli",
                                 description="Legacy graph research tooling; use p2s for the paper workflow.")
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-32B")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run (or resume) an experiment")
    p.add_argument("-c", "--config")
    p.add_argument("--run-dir")
    p.add_argument("--max-steps", type=int, default=10**6)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("skill", help="legacy task-package and graph optimization pipeline")
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--examples", help="json file: [{question/answer or example items}]")
    p.add_argument("--n-items", type=int, default=200)
    p.add_argument("--budget", type=int, default=400, help="rollout cap")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=40)
    p.set_defaults(fn=cmd_skill)

    p = sub.add_parser("analyze", help="summarize a run directory")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("report", help="matched-budget comparison across runs")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("eval-node", help="evaluate one node's skill on the held-out test split")
    p.add_argument("run_dir")
    p.add_argument("node_id")
    p.add_argument("-n", "--reps", type=int, default=3)
    p.add_argument("-c", "--config", help="config used for the run (defaults to manifest)")
    p.set_defaults(fn=cmd_eval_node)

    args = ap.parse_args()
    import os
    os.environ["P2S_TARGET_LLM_BASE_URL"] = args.llm_base_url
    os.environ["P2S_TARGET_MODEL"] = args.llm_model
    args.fn(args)


if __name__ == "__main__":
    main()
