"""p2s harness CLI: natural-language prompt -> dataset -> skill.

  python -m prompt2skill.harness.cli auto "Develop a model that ..." -w work/myskill
  python -m prompt2skill.harness.cli data "..." -w work/myskill      # data agent only
  python -m prompt2skill.harness.cli model -w work/myskill           # modeling agent only

The harness derives a task spec (anti-prior two-pass), runs the data agent to
create the dataset, then the modeling agent to prepare/calibrate a package,
choose an optimizer skill, and return the best skill path. Test evaluation is
deliberately NOT part of the harness.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _bridge(workspace: Path):
    from ..budget import BudgetLedger
    from ..llm_bridge import LLMBridge, LLMConfig
    ledger = BudgetLedger(workspace / "harness-budget.jsonl")
    return LLMBridge(LLMConfig(), ledger), ledger


def _spec(bridge, workspace: Path, prompt: str, examples=None) -> str:
    from ..agents.data_agent1 import derive_task_spec
    from ..agents.frontier import data_bridge
    spec_path = workspace / "task_spec.json"
    if spec_path.exists():
        return spec_path.read_text(encoding="utf-8")
    spec = derive_task_spec(data_bridge(bridge), prompt, examples)
    text = json.dumps(spec, indent=1)
    spec_path.write_text(text, encoding="utf-8")
    return text


def cmd_data(args) -> None:
    from .runtime import run_agent
    ws = Path(args.workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    bridge, ledger = _bridge(ws)
    examples = (json.loads(Path(args.examples).read_text(encoding="utf-8"))
                if getattr(args, "examples", "") else None)
    spec = _spec(bridge, ws, args.prompt, examples)
    ex_block = ""
    if examples:
        shown = "\n\n".join(
            f"EXAMPLE {k+1} (reference_output: {e['reference_output']!r}):\n"
            f"{e['input'][:4500]}" for k, e in enumerate(examples[:5]))
        ex_block = (f"\n\nUSER-SUPPLIED EXAMPLES — authoritative input-channel "
                    f"anchors (see your instructions):\n{shown}\n")
    task = (f"TASK SPEC (derived from the user's prompt):\n{spec}\n{ex_block}\n"
            f"Create at least {args.n_items} items."
            + (f"\nDIVERSITY ASSIGNMENT: focus on {args.diversity}."
               if args.diversity else ""))
    out = run_agent("data-agent", task, ws, ledger=ledger)
    print(f"[data-agent] {out[:400]}")


def cmd_model(args) -> None:
    from .runtime import run_agent
    ws = Path(args.workspace).resolve()
    bridge, ledger = _bridge(ws)
    spec = (ws / "task_spec.json").read_text(encoding="utf-8")
    task = (f"TASK SPEC (what the dataset is for):\n{spec}\n\n"
            f"Optimization run names must start with {ws.name!r}. "
            f"Rollout budget guidance for this session: about "
            f"{args.rollout_budget} rollouts total.")
    out = run_agent("modeling-agent", task, ws, ledger=ledger)
    print(f"[modeling-agent] {out[:1500]}")


def cmd_auto(args) -> None:
    cmd_data(args)
    cmd_model(args)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m prompt2skill.harness.cli",
                                 description="Legacy markdown-agent harness; use p2s for the paper workflow.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, needs_prompt in (("data", cmd_data, True),
                                   ("model", cmd_model, False),
                                   ("auto", cmd_auto, True)):
        p = sub.add_parser(name)
        if needs_prompt:
            p.add_argument("prompt")
            p.add_argument("--n-items", type=int, default=40)
            p.add_argument("--diversity", default="")
            p.add_argument("--examples", default="",
                           help="JSON file of user examples "
                                "[{input, reference_output}] (P+E setting)")
        p.add_argument("-w", "--workspace", required=True)
        p.add_argument("--rollout-budget", type=int, default=200)
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    args.fn(args)


if __name__ == "__main__":
    main()
