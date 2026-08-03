"""Agentic data agent — canonical implementation.

Stage 1 — SPEC: NL task description -> structured task spec JSON (with an
          adversarial second pass so domain priors don't override the user's
          explicit words).
Stage 2 — CREATE: a tool-using CodeAgent (frontier model when configured)
          researches and creates the dataset in a free-form workspace layout.
          Retrieval-first mandate: real sources (Wikipedia, HF datasets, web)
          unless synthesis is unavoidable.
Stage 3 — PROCESS: the TRAINING AGENT (agents/training_agent.py) converts the
          free-form dataset into the canonical TaskPackage the optimization
          engine consumes. The canonical format lives with its consumer.
Stage 4 — ACCEPT: our harness (not an agent) runs filters, spec audit and
          verifier calibration, and writes split/manifest.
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
    ' "artifacts": <null for text tasks; for tasks whose input or output involves '
    'FILES of any kind (spreadsheets, code, images, documents, ...), an object '
    'INFERRED FROM THE USER DESCRIPTION: {"per_item_inputs": "<what file(s) each '
    'item starts with — names, formats, rough size/shape>", "per_item_expected": '
    '"<what correct-result file(s) look like after the task is done>"}>,\n'
    ' "details": ["<distributional notes, style constraints, edge cases>", ...]}\n'
    "Set mode=files exactly when the user's description implies the model reads "
    "or produces files; derive the artifact formats from their words, never "
    "assume a fixed format.\n"
    "PRECEDENCE: when the user's description EXPLICITLY states an input or "
    "output format, that statement is authoritative — it OVERRIDES any "
    "convention you associate with the named domain. Users often deliberately "
    "deviate from a domain's traditional format; spec exactly what they wrote, "
    "not what the domain usually does."
)

AGENT_INSTRUCTIONS = r"""You are the DATA AGENT of a skill-optimization system. Your job: build a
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
- Derive means: the item's content AND its answer come FROM retrieved text
  (the answer is a span in a retrieved article). Do NOT write questions from
  your own knowledge and then decorate them with retrieved snippets — that is
  synthesis with extra steps.
- Synthesis is acceptable only for procedural/artifact tasks where no real
  corpus applies (e.g. constructing spreadsheet files), and must then be
  programmatic and deterministic.
- If a retrieval tool errors or returns nothing, DO NOT fall back to
  synthesis — try the other retrieval tools first (search_wikipedia /
  get_wikipedia_page / search_hf_datasets / peek_hf_dataset). Wikipedia
  retrieval alone can ground most knowledge tasks.
- Do NOT write a script that fabricates content text (no placeholder filler
  like "This is an irrelevant snippet", no restating the question as its own
  evidence). Every piece of content in an item must be a verbatim (possibly
  trimmed) excerpt of text you actually retrieved with your tools in this
  session. Fetch articles, READ them, and write each item yourself, grounded
  in what you read; distractor content = excerpts from OTHER retrieved
  articles.
- When you trim an excerpt, cut at SENTENCE BOUNDARIES only — a snippet that
  ends mid-word or mid-sentence is malformed and will be rejected by audit.
  Never slice text at a fixed character count.
- Assemble item content PROGRAMMATICALLY: keep retrieved text in variables or
  saved files and build items from them in code. NEVER retype long passages
  into string literals by hand — hand-copied text gets truncated mid-sentence
  and the whole item is rejected.

DELIVERABLE — a dataset in the workspace. The exact layout is YOURS to choose:
a downstream TRAINING AGENT will read your workspace and process it for the
optimization system, so substance matters, format does not. Requirements:
- at least {n_items} distinct items; each item pairs a complete model INPUT
  (exactly what the model will see, per the spec) with a verifiably CORRECT
  reference answer or end state.
- for tasks whose items involve files: never write binary content directly —
  stage a deterministic Python generator script per item (under files/<id>/)
  that creates the item's starting file(s) and correct expected file(s); the
  harness executes your scripts.
- write DATASET_NOTES.md describing your layout: where items live, what each
  field/file means, how correctness is defined, known caveats. The training
  agent relies on it.
You MAY deliver items through the add_items tool if a flat
{{id, input, reference_output}} shape fits the task — it validates and stores
incrementally, which protects your work if the session dies — or write your
own files instead.

RESOURCE SAFETY: never load a full dataset into memory — if you use
load_dataset in your own code, ALWAYS pass streaming=True and take only the
rows you need (the peek_hf_dataset tool already does this); full downloads
of large datasets will kill your session.

QUALITY BAR: diverse items (varied topics/operations, no template repetition);
non-trivial difficulty (include distractor content per the spec); inputs match
the spec's input format EXACTLY. Inspect samples of whatever you retrieve
before committing to it.

TASK SPEC:
{spec}
{diversity}
Workspace: {workspace}
Use the write_file tool for text files (plain Python open() is sandboxed and
will NOT reliably persist files). When done, call final_answer with a
one-paragraph summary of data sources used and how items were derived."""


SPEC_CHECK_SYSTEM = (
    "You review a derived task spec against the user's ORIGINAL description. "
    "Find every place where the spec contradicts an explicit statement in the "
    "description, or injects a format/convention from the named domain that "
    "the description does not ask for (models often 'helpfully' restore "
    "traditional formats the user deliberately stripped). The user's literal "
    "words always win. Reply with STRICT JSON: the corrected spec object, "
    "with the same keys, unchanged wherever there is no conflict."
)


def derive_task_spec(bridge, task_prompt: str,
                     examples: list | None = None) -> dict:
    from ..datagen.router import _parse_json
    ex = "\n".join(json.dumps(e, ensure_ascii=False)[:400]
                   for e in (examples or [])[:5]) or "(none)"
    text = bridge.chat_text(
        [{"role": "system", "content": SPEC_SYSTEM},
         {"role": "user", "content": f"User's description:\n{task_prompt}\n\n"
                                     f"User's example items:\n{ex}"}],
        kind="datagen_llm", temperature=0.0, max_tokens=1500)
    spec = _parse_json(text)
    if not spec.get("input") or not spec.get("output"):
        raise ValueError(f"spec derivation failed: {text[:300]}")
    # adversarial re-read: domain priors leak into specs even against explicit
    # instructions (observed: Jeopardy question-form restored twice); a second
    # pass anchored on the user's literal words catches what one pass misses
    checked = _parse_json(bridge.chat_text(
        [{"role": "system", "content": SPEC_CHECK_SYSTEM},
         {"role": "user", "content": f"User's description:\n{task_prompt}\n\n"
                                     f"Derived spec:\n{json.dumps(spec, ensure_ascii=False)}"}],
        kind="datagen_llm", temperature=0.0, max_tokens=1500))
    if checked.get("input") and checked.get("output"):
        spec = checked
    spec.setdefault("mode", "text")
    return spec


def build_package_agentic(bridge, task_prompt: str, pkg_dir: Path, *,
                          examples: list | None = None, n_items: int = 40,
                          seed: int = 0, max_steps: int = 25,
                          val_fraction: float = 0.6, diversity_hint: str = "",
                          llm_base_url: str = "http://127.0.0.1:8000/v1",
                          llm_model: str = "Qwen/Qwen3-32B") -> dict:
    from smolagents import CodeAgent
    from .frontier import agent_model, data_bridge
    from .tools import ALL_TOOLS

    pkg_dir = Path(pkg_dir).resolve()
    pkg_dir.mkdir(parents=True, exist_ok=True)
    # data-authoring calls (spec, audit, the agent loop) go to the frontier
    # model when configured; the local bridge stays the target-model seam
    dbridge = data_bridge(bridge)
    spec = derive_task_spec(dbridge, task_prompt, examples)
    (pkg_dir / "task_spec.json").write_text(json.dumps(spec, indent=1),
                                            encoding="utf-8")

    model = agent_model(llm_base_url, llm_model)

    def fresh_agent():
        return CodeAgent(
            tools=ALL_TOOLS, model=model, max_steps=max_steps, verbosity_level=1,
            additional_authorized_imports=[
                "json", "os", "re", "random", "pathlib", "hashlib", "math",
                "string", "unicodedata", "collections", "itertools", "textwrap",
                "datasets", "wikipedia", "openpyxl", "csv", "uuid", "time"])

    import os
    os.environ["P2S_WORKSPACE"] = str(pkg_dir)
    div = (f"\nDIVERSITY ASSIGNMENT for this session: focus your topics on "
           f"{diversity_hint}.\n") if diversity_hint else "\n"
    task = AGENT_INSTRUCTIONS.format(spec=json.dumps(spec, indent=1),
                                     n_items=n_items, workspace=str(pkg_dir),
                                     diversity=div)

    def bill(agent, tag):
        try:
            bridge.ledger.record(
                "datagen_llm", f"dagent-{pkg_dir.name}-{tag}", 0.0,
                input_tokens=int(agent.monitor.total_input_token_count),
                output_tokens=int(agent.monitor.total_output_token_count))
        except Exception:
            pass

    agent = fresh_agent()
    summary = agent.run(task)
    bill(agent, "main")
    (pkg_dir / "agent_summary.txt").write_text(str(summary), encoding="utf-8")

    # training agent processes the free-form dataset into the canonical
    # package; harness acceptance follows. Repairs are ROUTED by failure type:
    # data-level failures (too few / low-quality items) go back to the DATA
    # agent for a top-up — the training agent must never invent items to hit
    # a count — while conversion/calibration failures re-run the TRAINING
    # agent. Fresh context every attempt.
    from .training_agent import run_training_agent
    spec_json = json.dumps(spec, indent=1)
    err = ""
    for attempt in range(4):
        if err and _is_data_failure(err):
            topup = fresh_agent()
            topup.run(task + "\n\nNOTE: a previous session's dataset was "
                      f"REJECTED by the harness:\n  {err}\nDeliver "
                      "additional items that avoid exactly that problem "
                      "(existing good items are kept — just add more).")
            bill(topup, f"topup{attempt}")
        run_training_agent(bridge, pkg_dir, spec_json,
                           repair_note="" if _is_data_failure(err) else err,
                           llm_base_url=llm_base_url, llm_model=llm_model)
        try:
            return finalize_package(pkg_dir, mode=str(spec.get("mode", "text")),
                                    analysis=json.dumps(spec)[:1500], seed=seed,
                                    val_fraction=val_fraction, bridge=bridge,
                                    audit_bridge=dbridge)
        except Exception as e:
            if attempt == 3:
                raise
            err = str(e)[:600]
    raise RuntimeError("unreachable")


def _is_data_failure(err: str) -> bool:
    """Failures that need MORE/BETTER items (data agent's job), as opposed to
    conversion/verification bugs (training agent's job)."""
    e = err.lower()
    return any(k in e for k in ("audit failed wholesale", "package invalid",
                                "only", "too easy", "no items"))


AUDIT_SYSTEM = (
    "You audit dataset items against a task spec. For each item judge ALL of: "
    "(1) item['input'] matches the spec's input format (structure, counts, "
    "approximate length, style); (2) coherent human-readable text (not "
    "mangled/truncated/character-split); (3) NO placeholder or filler content "
    "(e.g. 'This is an irrelevant snippet', 'Lorem ipsum', numbered stubs) — "
    "all content must read like real retrieved text; (4) no circularity — "
    "supporting content must not merely restate the question/clue as its own "
    "evidence. Be strict: filler or circular items are ok=false. NOTE: very "
    "long inputs may show '[... middle elided for display ...]' — that marker "
    "is display elision by the harness, NOT item truncation; judge only what "
    "is shown. Reply STRICT "
    'JSON: {"verdicts": [{"id": "...", "ok": true/false, "why": "..."}]}'
)


def audit_items_against_spec(bridge, pkg_dir: Path, sample: int | None = 5,
                             only_ids: list[str] | None = None
                             ) -> list[tuple[str, str]]:
    """LLM spec-conformance audit. sample=None audits EVERY item (chunked);
    only_ids restricts the audit to those items (incremental in-loop use).

    Returns [(item_id, why)] for failing items.
    """
    import random as _r
    from ..datagen.router import _parse_json
    spec_p = pkg_dir / "task_spec.json"
    if bridge is None or not spec_p.exists():
        return []
    spec = spec_p.read_text(encoding="utf-8")
    items = json.loads((pkg_dir / "items.json").read_text(encoding="utf-8"), strict=False)
    if only_ids is not None:
        idset = set(only_ids)
        picked = [i for i in items if i.get("id") in idset]
    else:
        picked = (items if sample is None
                  else _r.Random(0).sample(items, min(sample, len(items))))
    failures: list[tuple[str, str]] = []

    def _show(text: str, cap: int = 6000) -> str:
        # show the WHOLE input whenever it fits: an auditor judging display-
        # truncated text flags honest items as malformed (head-slicing also
        # hid end-of-input clues, causing wholesale false rejections)
        text = str(text)
        if len(text) <= cap:
            return text
        return (text[:cap - 1500] + "\n[... middle elided for display ...]\n"
                + text[-1500:])

    for i0 in range(0, len(picked), 5):
        chunk = picked[i0:i0 + 5]
        listing = "\n\n".join(
            f"id={i['id']}\nINPUT: {_show(i['input'])}" for i in chunk)
        text = bridge.chat_text(
            [{"role": "system", "content": AUDIT_SYSTEM},
             {"role": "user", "content": f"TASK SPEC:\n{spec}\n\nITEMS:\n{listing}"}],
            kind="datagen_llm", temperature=0.0, max_tokens=2500)
        for v in _parse_json(text).get("verdicts", []):
            if not v.get("ok", True):
                failures.append((str(v.get("id")), str(v.get("why", ""))[:200]))
    return failures


def _load_items(pkg_dir: Path) -> list[dict]:
    """items.json (training-agent canonical output) preferred; items.jsonl
    (the data agent's raw add_items store) as fallback for unconverted
    workspaces."""
    ij = pkg_dir / "items.json"
    if ij.exists():
        try:
            items = json.loads(ij.read_text(encoding="utf-8"), strict=False)
            if isinstance(items, list) and items:
                return items
        except json.JSONDecodeError:
            pass
    jl = pkg_dir / "items.jsonl"
    if not jl.exists():
        raise FileNotFoundError(f"no items.json/items.jsonl in {pkg_dir}")
    items = []
    for line in jl.read_text(encoding="utf-8").splitlines():
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def difficulty_screen(pkg, bridge, items: list[dict], *,
                      reps: int = 1) -> tuple[list[dict], dict]:
    """Drop items the UNSKILLED model already solves (no optimization headroom).

    The dev2 lesson applied as an acceptance gate: correctness checks say the
    item is valid; this says the item is worth training on. Stub condition =
    direct prompting, no skill. Item kept iff the stub fails at least one rep.
    """
    kept, solved = [], 0
    for it in items:
        iid = str(it["id"])
        failed_once = False
        for r in range(reps):
            resp = bridge.chat_text(
                [{"role": "user", "content": str(it["input"])}],
                kind="datagen_llm", temperature=0.7, seed=1000 + r,
                max_tokens=400)
            ok, _ = pkg.verify(iid, resp)
            if not ok:
                failed_once = True
                break
        if failed_once:
            kept.append(it)
        else:
            solved += 1
    return kept, {"screened": len(items), "stub_solved_dropped": solved}


def finalize_package(pkg_dir: Path, *, mode: str, analysis: str, seed: int,
                     val_fraction: float = 0.6, bridge=None,
                     audit_bridge=None, difficulty: bool = True) -> dict:
    """Split + manifest + calibration — run by the harness, never the agent.

    bridge = TARGET model (difficulty stub must match what optimization runs);
    audit_bridge = data-authoring model (spec-conformance judgments), defaults
    to bridge.
    """
    audit_bridge = audit_bridge or bridge
    pkg_dir = Path(pkg_dir)
    items = _load_items(pkg_dir)
    if mode == "files":
        from ..taskpkg import materialize_items
        items, mat_dropped = materialize_items(pkg_dir, items)
        if mat_dropped:
            print(f"materialization dropped {len(mat_dropped)}: "
                  + " | ".join(f"{k}: {v[:80]}" for k, v in
                               list(mat_dropped.items())[:4]), flush=True)
    # programmatic spec-safety filters (the sampled LLM audit misses rare
    # pathologies; these are cheap and run on every item):
    # 1) grounding: the reference answer must appear in the input (normalized)
    # 2) text sanity: no character-split content (agent iterating a string)
    import re
    def _n(s): return re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    def _char_split(s):
        lines = [l for l in str(s).splitlines() if l.strip()]
        shorts = sum(1 for l in lines if len(l.strip()) <= 2)
        return len(lines) >= 10 and shorts / len(lines) > 0.5
    kept, dropped = [], {"ungrounded": 0, "char_split": 0}
    for it in items:
        if not isinstance(it, dict):
            continue
        if _char_split(it.get("input", "")):
            dropped["char_split"] += 1
            continue
        if mode == "text" and " ".join(_n(it.get("reference_output", "")).split()) \
                not in " ".join(_n(it.get("input", "")).split()):
            dropped["ungrounded"] += 1
            continue
        kept.append(it)
    if dropped["ungrounded"] or dropped["char_split"]:
        print(f"finalize filters dropped {dropped} of {len(items)}", flush=True)
    items = kept
    (pkg_dir / "items.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [i for i in items if not (isinstance(i.get("input"), str)
                                    and isinstance(i.get("reference_output"), str)
                                    and i.get("id"))]
    if bad or len(items) < 8:
        raise ValueError(f"package invalid: {len(bad)} malformed of {len(items)} items")
    # full LLM spec-conformance audit: DROP failing items (a merged pool should
    # lose its bad apples, not be rejected wholesale); reject only if the
    # casualty rate says the whole pool is rotten
    quality_failures = audit_items_against_spec(audit_bridge, pkg_dir, sample=None)
    if quality_failures:
        flagged = {fid for fid, _ in quality_failures}
        if len(flagged) > 0.4 * len(items):
            # purge flagged rows durably BEFORE raising: repair sessions can
            # only ADD items, so leaving a rotten majority in items.jsonl
            # would make every repair attempt fail the same audit
            survivors = [i for i in items if str(i["id"]) not in flagged]
            jl = pkg_dir / "items.jsonl"
            if jl.exists():
                jl.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n"
                                      for i in survivors), encoding="utf-8")
            (pkg_dir / "items.json").write_text(
                json.dumps(survivors, ensure_ascii=False, indent=1),
                encoding="utf-8")
            raise RuntimeError(
                f"item quality audit failed wholesale ({len(flagged)} of "
                f"{len(items)} items removed): "
                + " | ".join(f"{a}: {b}" for a, b in quality_failures[:4]))
        print(f"quality audit dropped {len(flagged)}: "
              + " | ".join(f"{a}: {b[:80]}" for a, b in quality_failures[:4]), flush=True)
        items = [i for i in items if str(i["id"]) not in flagged]
        (pkg_dir / "items.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    if len(items) < 8:
        raise ValueError(f"package invalid: only {len(items)} items after audit")
    ids = [str(i["id"]) for i in items]
    random.Random(seed).shuffle(ids)
    n_val = int(len(ids) * val_fraction)
    (pkg_dir / "split.json").write_text(json.dumps(
        {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]), "test": []},
        indent=1), encoding="utf-8")
    (pkg_dir / "manifest.json").write_text(json.dumps(
        {"mode": mode, "analysis": analysis, "audit_dropped": len(quality_failures),
         "counts": {"total": len(ids), "val": n_val, "train": len(ids) - n_val}},
        indent=1), encoding="utf-8")
    pkg = TaskPackage(pkg_dir)
    ok, cal = pkg.calibrate()
    if not ok:
        raise RuntimeError(f"verifier calibration failed: {cal}")

    screen_info = {}
    if difficulty and bridge is not None and mode == "text":
        items, screen_info = difficulty_screen(pkg, bridge, items)
        if len(items) < 8:
            raise ValueError(
                f"package too easy: only {len(items)} items survive the "
                f"difficulty screen ({screen_info})")
        (pkg_dir / "items.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        ids = [str(i["id"]) for i in items]
        random.Random(seed).shuffle(ids)
        n_val = int(len(ids) * val_fraction)
        (pkg_dir / "split.json").write_text(json.dumps(
            {"val": sorted(ids[:n_val]), "train": sorted(ids[n_val:]),
             "test": []}, indent=1), encoding="utf-8")

    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    manifest["calibration"] = cal
    if screen_info:
        manifest["difficulty_screen"] = screen_info
        manifest["counts"] = {"total": len(items),
                              "val": int(len(items) * val_fraction),
                              "train": len(items) - int(len(items) * val_fraction)}
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=1),
                                           encoding="utf-8")
    return manifest
