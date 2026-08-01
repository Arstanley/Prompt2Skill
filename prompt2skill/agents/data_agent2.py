"""Agentic data agent (user design, 2026-07-31).

Stage 1 — SPEC: NL task description -> structured task spec JSON
          {input, output, verification, data_strategy, details}.
Stage 2 — BUILD: a tool-using CodeAgent (smolagents over local Qwen) creates
          the dataset from the spec. Retrieval-first mandate: real sources
          (Wikipedia, HF datasets, web) unless synthesis is unavoidable.
Stage 3 — ACCEPT: our harness (not the agent) runs verifier calibration and
          writes split/manifest. Output = TaskPackage consumable by X-GEPA.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..taskpkg import TaskPackage

SPEC_SYSTEM = (
    "You turn a user's natural-language description of a model they want into "
    "a STRUCTURED TASK SPEC for dataset construction. Reply with STRICT JSON:\n"
    '{"task_name": "<short-slug>",\n'
    ' "input": "<precise description of ONE model input: structure, format, length>",\n'
    ' "output": "<precise description of the expected model output: format, length>",\n'
    ' "verification": "<how to check an output programmatically and deterministically>",\n'
    ' "data_strategy": "<where item content should come from; name real sources '
    '(e.g. Wikipedia articles, a public dataset) if any fit; synthesis only if '
    'no real source can exist>",\n'
    ' "mode": "text" | "files",\n'
    ' "details": ["<distributional notes, style constraints, edge cases>", ...]}'
)

AGENT_INSTRUCTIONS = """You are the DATA AGENT of a skill-optimization system. Your job: build a
high-quality evaluation dataset for the task specified below, in the workspace
directory given. You have tools to search Wikipedia, fetch articles, search and
peek HuggingFace datasets, and search the web — plus full Python.

DATA SOURCING POLICY (critical):
- AVOID creating synthetic content unless you absolutely have to. Prefer REAL
  retrieved material: fetch real Wikipedia articles, real public datasets, real
  documents — then derive items grounded in that retrieved content.
- Example: for a "answer questions from search snippets" task, do NOT invent
  passages — retrieve real articles, chunk them into snippets, and write
  questions whose answers are spans in the retrieved text.
- Synthesis is acceptable only for procedural/artifact tasks where no real
  corpus applies (e.g. constructing spreadsheet files), and must then be
  programmatic and deterministic.

DELIVERABLE CONTRACT — you must create in the workspace:
1. items.json — a JSON list of {n_items} items:
   {{"id": "<str>", "input": "<the exact text shown to the model, a STRING>",
     "reference_output": "<a correct output, a STRING>"}}
   (for mode=files also stage per-item files under files/<id>/ and list their
   relative paths in item["files"]; reference_output describes the correct
   artifact state and verify checks the artifact.)
2. verify.py — defines verify(item: dict, response: str, workdir: str) ->
   (bool, str). Deterministic, no network, no LLM calls. Use normalized
   matching (case/punctuation/articles) for text answers, not raw equality.
   It MUST accept item["reference_output"] and reject wrong answers.

QUALITY BAR: diverse items (varied topics/operations, no template repetition);
non-trivial difficulty (include distractor content per the spec); inputs match
the spec's input format EXACTLY. Inspect samples of whatever you retrieve
before committing to it. Your dataset will be rejected if calibration fails
(verifier must accept every reference_output and reject corrupted outputs).

TASK SPEC:
{spec}

Workspace (write items.json and verify.py here): {workspace}
When done, call final_answer with a one-paragraph summary of data sources used
and how items were derived."""


def derive_task_spec(bridge, task_prompt: str,
                     examples: list | None = None) -> dict:
    from ..datagen.router import _parse_json
    ex = "\n".join(json.dumps(e, ensure_ascii=False)[:400]
                   for e in (examples or [])[:5]) or "(none)"
    text = bridge.chat_text(
        [{"role": "system", "content": SPEC_SYSTEM},
         {"role": "user", "content": f"User's description:\n{task_prompt}\n\n"
                                     f"User's example items:\n{ex}"}],
        kind="datagen_llm", temperature=0.2, max_tokens=1500)
    spec = _parse_json(text)
    if not spec.get("input") or not spec.get("output"):
        raise ValueError(f"spec derivation failed: {text[:300]}")
    spec.setdefault("mode", "text")
    return spec


def build_package_agentic(bridge, task_prompt: str, pkg_dir: Path, *,
                          examples: list | None = None, n_items: int = 40,
                          seed: int = 0, max_steps: int = 25,
                          val_fraction: float = 0.6,
                          llm_base_url: str = "http://127.0.0.1:8000/v1",
                          llm_model: str = "Qwen/Qwen3-32B") -> dict:
    from smolagents import CodeAgent, OpenAIServerModel
    from .tools import ALL_TOOLS

    pkg_dir = Path(pkg_dir).resolve()
    pkg_dir.mkdir(parents=True, exist_ok=True)
    spec = derive_task_spec(bridge, task_prompt, examples)
    (pkg_dir / "task_spec.json").write_text(json.dumps(spec, indent=1),
                                            encoding="utf-8")

    model = OpenAIServerModel(model_id=llm_model, api_base=llm_base_url,
                              api_key="dummy")
    agent = CodeAgent(
        tools=ALL_TOOLS, model=model, max_steps=max_steps, verbosity_level=1,
        additional_authorized_imports=[
            "json", "os", "re", "random", "pathlib", "hashlib", "math",
            "string", "unicodedata", "collections", "itertools", "textwrap",
            "datasets", "wikipedia", "openpyxl", "csv"])
    task = AGENT_INSTRUCTIONS.format(spec=json.dumps(spec, indent=1),
                                     n_items=n_items, workspace=str(pkg_dir))
    summary = agent.run(task)
    # bill the agent's tokens to our ledger (smolagents tracks them)
    try:
        tm = agent.monitor.total_input_token_count, agent.monitor.total_output_token_count
        bridge.ledger.record("datagen_llm", f"dagent-{pkg_dir.name}", 0.0,
                             input_tokens=int(tm[0]), output_tokens=int(tm[1]))
    except Exception:
        pass
    (pkg_dir / "agent_summary.txt").write_text(str(summary), encoding="utf-8")

    return finalize_package(pkg_dir, mode=str(spec.get("mode", "text")),
                            analysis=json.dumps(spec)[:1500], seed=seed,
                            val_fraction=val_fraction)


def finalize_package(pkg_dir: Path, *, mode: str, analysis: str, seed: int,
                     val_fraction: float = 0.6) -> dict:
    """Split + manifest + calibration — run by the harness, never the agent."""
    pkg_dir = Path(pkg_dir)
    items = json.loads((pkg_dir / "items.json").read_text(encoding="utf-8"))
    bad = [i for i in items if not (isinstance(i.get("input"), str)
                                    and isinstance(i.get("reference_output"), str)
                                    and i.get("id"))]
    if bad or len(items) < 8:
        raise ValueError(f"package invalid: {len(bad)} malformed of {len(items)} items")
    ids = [str(i["id"]) for i in items]
    random.Random(seed).shuffle(ids)
    n_val = int(len(ids) * val_fraction)
    (pkg_dir / "split.json").write_text(json.dumps(
        {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]), "test": []},
        indent=1), encoding="utf-8")
    (pkg_dir / "manifest.json").write_text(json.dumps(
        {"mode": mode, "analysis": analysis,
         "counts": {"total": len(ids), "val": n_val, "train": len(ids) - n_val}},
        indent=1), encoding="utf-8")
    pkg = TaskPackage(pkg_dir)
    ok, cal = pkg.calibrate()
    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    manifest["calibration"] = cal
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                           encoding="utf-8")
    if not ok:
        raise RuntimeError(f"verifier calibration failed: {cal}")
    return manifest
