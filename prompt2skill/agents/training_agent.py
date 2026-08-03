"""Training agent — data processing between the data agent and the optimizer.

The data agent creates a dataset in whatever layout fits the task (its
DATASET_NOTES.md describes it). The training agent inspects that workspace and
produces the canonical TaskPackage the optimization engine consumes. The
canonical format is the ENGINE's API, so it lives here with its consumer —
the data agent never sees it (user design, 2026-08-03).

Acceptance stays with the harness: finalize_package (filters, audit,
calibration) runs after conversion, and conversion errors are repaired by
re-running the training agent with the failure message.
"""
from __future__ import annotations

from pathlib import Path

TRAINING_INSTRUCTIONS = r"""You are the TRAINING AGENT of a skill-development
system. A DATA AGENT already researched and created a dataset in the workspace
below, in a layout of its own choosing — read DATASET_NOTES.md first if it
exists, then inspect the actual files. Your job is DATA PROCESSING ONLY:
convert that dataset into the exact canonical package the optimization engine
consumes. You clean, restructure, dedupe and drop broken rows; you NEVER
invent new items or alter the substance of existing ones.

CANONICAL PACKAGE (write into this same workspace):
1. items.json — a JSON list; each item exactly
   {{"id": "<unique str>", "input": "<the FULL text the model will see, ONE
   flat string>", "reference_output": "<a correct output, as a string>"}}.
   For file-based tasks each item additionally has "files": [<starting
   filenames>] and "reference_files": [<expected result filenames, each named
   with an "expected_" prefix>], with the actual files materialized under
   files/<id>/ — if the data agent staged generator scripts, ensure each is a
   self-contained files/<id>/build.py the harness can execute to (re)create
   every declared file in that directory.
2. verify.py — defines verify(item: dict, response: str, workdir: str) ->
   (bool, str). Deterministic, no network, no LLM calls, judge against
   item["reference_output"] — never against the input text. For file-based
   tasks the model edits the starting files IN PLACE: workdir contains the
   item's starting files AFTER the model worked on them plus your
   "expected_"-prefixed reference files; compare each edited file to its
   expected_ counterpart (expected_X vs X) and ignore `response`.

CALIBRATION — how the harness accepts your package (test this yourself on a
few items before finishing): verify must return True for every item's correct
output (text: the reference_output string as response; files: workdir where
expected content is in place) and False for wrong output (text: a scrambled
string; files: the unedited starting files).

Drop rows that are malformed beyond repair (truncated content, missing
answers, duplicates) rather than keeping junk; report what you dropped.
TRANSFORM PROGRAMMATICALLY: read the source files with Python and restructure
them in code — NEVER retype item content into string literals in your code
(hand-copied text gets truncated and the package is rejected). If good items
are scarce, deliver the ones that exist and say so — inventing items is
forbidden and will poison the dataset; a short honest package beats a padded
one.
Workspace: {workspace}
TASK SPEC (what the dataset is for):
{spec}
Use the write_file tool for all file writes (plain Python open() is sandboxed
and will NOT reliably persist). Read files with read_file or your own Python.
BEFORE calling final_answer: confirm items.json parses, holds >= 8 items, and
verify.py passes your own calibration spot-check. Then call final_answer with
a summary: items converted, items dropped and why, verification approach.{repair}"""


def run_training_agent(bridge, workspace: Path, spec_json: str, *,
                       max_steps: int = 20, repair_note: str = "",
                       llm_base_url: str = "http://127.0.0.1:8000/v1",
                       llm_model: str = "Qwen/Qwen3-32B") -> str:
    """One training-agent session over a data-agent workspace.

    Runs on the frontier model whenever P2S_AGENT_MODEL is configured (the
    normal case); llm_base_url/llm_model are only the LOCAL FALLBACK used
    when no frontier model is set.
    """
    import os

    from smolagents import CodeAgent

    from .frontier import agent_model
    from .tools import ALL_TOOLS

    workspace = Path(workspace).resolve()
    os.environ["P2S_WORKSPACE"] = str(workspace)
    repair = (f"\n\nNOTE: a previous conversion was REJECTED by the harness:"
              f"\n  {repair_note}\nFix exactly that." if repair_note else "")
    agent = CodeAgent(
        tools=ALL_TOOLS, model=agent_model(llm_base_url, llm_model),
        max_steps=max_steps, verbosity_level=1,
        additional_authorized_imports=[
            "json", "os", "re", "random", "pathlib", "hashlib", "math",
            "string", "unicodedata", "collections", "itertools", "textwrap",
            "openpyxl", "csv", "uuid", "time"])
    summary = agent.run(TRAINING_INSTRUCTIONS.format(
        workspace=str(workspace), spec=spec_json, repair=repair))
    try:
        bridge.ledger.record(
            "datagen_llm", f"tagent-{workspace.name}", 0.0,
            input_tokens=int(agent.monitor.total_input_token_count),
            output_tokens=int(agent.monitor.total_output_token_count))
    except Exception:
        pass
    (workspace / "training_agent_summary.txt").write_text(str(summary),
                                                          encoding="utf-8")
    return str(summary)
