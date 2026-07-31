"""Data agent: authors the dataset-generation and verification CODE for any task.

Given only the user's task prompt (+optional examples), the agent:
  1. analyzes the task (rollout mode, verification approach, data source),
  2. WRITES a generator script (may retrieve real data or synthesize; must emit
     items.json with reference outputs, plus files/ for file tasks) and a
     verify.py implementing the package contract,
  3. executes the generator sandboxed, inspects errors and sample items,
     revises its code (up to max_rounds),
  4. accepts only if the package loads AND verifier calibration passes
     (reference outputs accepted, corrupted outputs rejected).

The framework ships contracts, not domain code. See taskpkg.py.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ..taskpkg import TaskPackage

SYSTEM = """You are the data agent of Prompt2Skill: given a user's description of a \
model they want, you author the CODE that builds a validation dataset for \
optimizing that model's skill. You reply with STRICT JSON only:
{"analysis": "<task analysis: what one item looks like, how outputs are verified>",
 "mode": "text" | "files",
 "generator_script": "<self-contained Python>",
 "verifier_script": "<Python defining verify(item, response, workdir) -> (bool, str)>"}

CONTRACT for generator_script (runs in the package directory as cwd):
- writes items.json: a list of {"id": str, "input": str, "reference_output": str}
  (for mode=files also stage per-item input files under files/<id>/ and add
  their relative paths under "files"; reference_output then describes the
  expected artifact and verify should check the artifact, with the reference
  achievable by a correct edit of the staged files)
- N_ITEMS items (env var N_ITEMS, default 40); deterministic (seed from env
  SEED); realistic and DIVERSE items matching the user's task; items must be
  non-trivial (a lazy model should fail some); print progress to stderr.
- May download/retrieve real data (HuggingFace `datasets`, plain HTTP) when a
  real corpus fits the task; otherwise synthesize with varied templates. NEVER
  call LLM APIs from inside the script.
CONTRACT for verifier_script:
- verify(item, response, workdir) -> (bool, str): checks a model's response
  (mode=text) or the files it edited in workdir (mode=files) against the item.
  Deterministic, no network, no LLM calls. Must accept item["reference_output"]
  and reject wrong/corrupted responses."""

REVISE_TMPL = """Your previous attempt failed. Fix the code and reply with the SAME JSON schema.

Failure report:
{report}

Previous generator_script:
```python
{gen}
```
Previous verifier_script:
```python
{ver}
```"""

FIRST_TMPL = """User's task description:
{prompt}

Example items from the user (may be empty):
{examples}

N_ITEMS will be {n_items}. Author the dataset code now. JSON only."""


def _run_generator(script: str, pkg_dir: Path, n_items: int, seed: int,
                   timeout: int = 900) -> str | None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "generate.py").write_text(script, encoding="utf-8")
    import os
    env = {**os.environ, "N_ITEMS": str(n_items), "SEED": str(seed)}
    try:
        r = subprocess.run([sys.executable, "generate.py"], cwd=pkg_dir,
                           capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "generator timeout"
    if r.returncode != 0:
        return f"generator exited {r.returncode}: {r.stderr[-2500:]}"
    if not (pkg_dir / "items.json").exists():
        return "generator did not write items.json"
    try:
        items = json.loads((pkg_dir / "items.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return f"items.json invalid: {e}"
    if not isinstance(items, list) or len(items) < max(4, n_items // 3):
        return f"too few items: {len(items) if isinstance(items, list) else 'not a list'}"
    bad = [i for i in items[:20] if not (i.get("id") and i.get("input")
                                         and "reference_output" in i)]
    if bad:
        return f"{len(bad)} of first 20 items missing id/input/reference_output"
    nonstr = [i["id"] for i in items[:20]
              if not isinstance(i["input"], str)
              or not isinstance(i["reference_output"], str)]
    if nonstr:
        return (f"items {nonstr[:3]} have non-string input/reference_output — "
                "the model is shown 'input' verbatim as text; format structured "
                "content INTO the string yourself")
    return None


def build_package(bridge, task_prompt: str, pkg_dir: Path, *,
                  examples: list | None = None, n_items: int = 40,
                  seed: int = 0, max_rounds: int = 4,
                  val_fraction: float = 0.6) -> dict:
    """Agentic authoring loop. Returns the package manifest on success."""
    import random
    from ..datagen.router import _parse_json
    pkg_dir = Path(pkg_dir)
    ex_text = "\n".join(json.dumps(e, ensure_ascii=False)[:400]
                        for e in (examples or [])[:5]) or "(none)"
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": FIRST_TMPL.format(
                    prompt=task_prompt, examples=ex_text, n_items=n_items)}]
    history: list[dict] = []
    gen = ver = analysis = mode = ""
    last_failure = ""
    temperature = 0.4
    for round_i in range(max_rounds):
        text = bridge.chat_text(messages, kind="datagen_llm",
                                temperature=temperature, max_tokens=6000)
        obj = _parse_json(text)
        gen = str(obj.get("generator_script", "") or gen)
        ver = str(obj.get("verifier_script", "") or ver)
        analysis = str(obj.get("analysis", analysis))[:2000]
        mode = str(obj.get("mode", mode or "text"))
        report = None
        if not gen or not ver:
            report = "JSON missing generator_script or verifier_script"
        if report is None:
            report = _run_generator(gen, pkg_dir, n_items, seed)
        if report is None:
            (pkg_dir / "verify.py").write_text(ver, encoding="utf-8")
            items = json.loads((pkg_dir / "items.json").read_text(encoding="utf-8"))
            ids = [str(i["id"]) for i in items]
            random.Random(seed).shuffle(ids)
            n_val = int(len(ids) * val_fraction)
            (pkg_dir / "split.json").write_text(json.dumps(
                {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]),
                 "test": []}, indent=1), encoding="utf-8")
            (pkg_dir / "manifest.json").write_text(json.dumps(
                {"mode": mode, "analysis": analysis,
                 "counts": {"total": len(ids), "val": n_val,
                            "train": len(ids) - n_val}}, indent=1),
                encoding="utf-8")
            try:
                pkg = TaskPackage(pkg_dir)
                ok, cal = pkg.calibrate()
            except Exception as e:
                ok, cal = False, {"error": f"{type(e).__name__}: {e}"}
            if ok:
                manifest = json.loads((pkg_dir / "manifest.json").read_text())
                manifest["calibration"] = cal
                manifest["rounds"] = round_i + 1
                (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                                       encoding="utf-8")
                (pkg_dir / "authoring_log.json").write_text(
                    json.dumps(history + [{"round": round_i, "result": "accepted",
                                           "calibration": cal}], indent=1),
                    encoding="utf-8")
                return manifest
            report = f"verifier calibration failed: {cal}"
        history.append({"round": round_i, "failure": str(report)[:500]})
        repeat = str(report)[:300] == last_failure[:300]
        last_failure = str(report)
        if repeat:
            temperature = 0.8   # break the regeneration loop
            report = (f"{report}\n\nNOTE: this is the SAME error as your last "
                      "attempt — that fix did not work. Take a DIFFERENT "
                      "approach: avoid the failing dependency, data source, or "
                      "parsing step entirely (pure synthesis with varied "
                      "templates is acceptable and often more robust).")
        sample = ""
        items_p = pkg_dir / "items.json"
        if items_p.exists():
            try:
                sample = json.dumps(json.loads(items_p.read_text())[:2])[:1200]
            except Exception:
                pass
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": REVISE_TMPL.format(
                        report=f"{report}\n\nSample items (if any): {sample}",
                        gen=gen[:6000], ver=ver[:3000])}]
    (pkg_dir / "authoring_log.json").write_text(json.dumps(history, indent=1),
                                                encoding="utf-8")
    raise RuntimeError(f"data agent failed after {max_rounds} rounds: "
                       f"{history[-1]['failure'] if history else 'no attempts'}")
