"""Tools handed to the data agent (smolagents CodeAgent).

Retrieval-first toolbox: real Wikipedia, real HF datasets, live web search.
The agent also has native Python execution for processing and file writing.
"""
from __future__ import annotations

from smolagents import tool


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for article titles matching a query.

    Args:
        query: search terms
    """
    import wikipedia
    try:
        return "\n".join(wikipedia.search(query, results=10))
    except Exception as e:
        return f"error: {e}"


@tool
def get_wikipedia_page(title: str) -> str:
    """Fetch the plain text of a Wikipedia article (truncated to ~8000 chars).

    Args:
        title: exact article title (use search_wikipedia first)
    """
    import wikipedia
    try:
        page = wikipedia.page(title, auto_suggest=False)
        return _clean_cut(page.content, 8000)
    except Exception as e:
        return f"error: {e}"


@tool
def search_hf_datasets(query: str) -> str:
    """Search HuggingFace Hub for datasets.

    Args:
        query: search terms describing the dataset you want
    """
    from huggingface_hub import HfApi
    try:
        rows = list(HfApi().list_datasets(search=query, limit=25))
        rows.sort(key=lambda d: d.downloads or 0, reverse=True)
        return "\n".join(f"{d.id} (downloads={d.downloads})"
                         for d in rows[:10])
    except Exception as e:
        return f"error: {e}"


@tool
def list_hf_datasets_by_task(task_tag: str, limit: int = 15) -> str:
    """List the most-downloaded HuggingFace datasets carrying a task-category
    tag. Far better recall than text search for canonical datasets, whose
    names rarely contain task words. Valid tags include: question-answering,
    text-classification, summarization, translation, text-generation,
    table-question-answering, visual-question-answering,
    document-question-answering, token-classification, sentence-similarity,
    text-retrieval, multiple-choice, text2text-generation.

    Args:
        task_tag: HF task-category tag (kebab-case)
        limit: how many datasets to return
    """
    from huggingface_hub import HfApi
    try:
        rows = list(HfApi().list_datasets(
            filter=f"task_categories:{task_tag}", sort="downloads",
            limit=limit))
        return "\n".join(f"{d.id} (downloads={d.downloads})" for d in rows)
    except Exception as e:
        return f"error: {e}"


@tool
def peek_hf_dataset(dataset_id: str, config: str = "", split: str = "train") -> str:
    """Stream the first 3 rows of a HuggingFace dataset to inspect its schema.

    Args:
        dataset_id: hub id like 'mandarjoshi/trivia_qa'
        config: dataset config name if required (empty for default)
        split: which split to peek
    """
    # subprocess-isolated: pyarrow decode (esp. image columns) segfaults
    # inside smolagents agent processes
    import subprocess
    import sys as _sys
    worker = (
        "import json, sys\n"
        "from datasets import load_dataset\n"
        "did, cfg, split = sys.argv[1:4]\n"
        "ds = load_dataset(did, cfg or None, streaming=True, split=split)\n"
        "rows = []\n"
        "for i, r in enumerate(ds):\n"
        "    rows.append(json.dumps(r, default=str)[:800])\n"
        "    if i >= 2:\n"
        "        break\n"
        "print('\\n---\\n'.join(rows) or 'empty')\n")
    try:
        r = subprocess.run([_worker_python(), "-c", worker, dataset_id,
                            config, split], capture_output=True, text=True,
                           timeout=300)
        if r.stdout.strip():          # data printed = success (teardown may
            return r.stdout.strip()   # abort after printing on some stacks)
        err = [l for l in r.stderr.strip().splitlines() if l.strip()]
        return "error: " + (err[-1][:200] if err else "no output")
    except subprocess.TimeoutExpired:
        return "error: peek timed out"


@tool
def fetch_hf_rows(dataset_id: str, n: int = 200, skip: int = 0,
                  config: str = "", split: str = "train") -> str:
    """Stream rows from a HuggingFace dataset and return them as a JSON list.
    Use THIS for bulk sampling — iterating load_dataset(streaming=True)
    yourself inside your python sandbox crashes the process.

    Args:
        dataset_id: hub id like 'openaccess-ai-collective/jeopardy'
        n: how many rows to return (max 1000)
        skip: how many rows to skip first (for sampling different regions)
        config: dataset config name if required (empty for default)
        split: which split to stream
    """
    # runs in a SUBPROCESS: pyarrow streaming segfaults inside smolagents
    # agent processes (reproduced minimally; fine in a plain process)
    import subprocess
    import sys as _sys
    worker = (
        "import json, sys\n"
        "from datasets import load_dataset\n"
        "did, cfg, split, n, skip = sys.argv[1:6]\n"
        "ds = load_dataset(did, cfg or None, streaming=True, split=split)\n"
        "rows = []\n"
        "for i, r in enumerate(ds):\n"
        "    if i < int(skip):\n"
        "        continue\n"
        "    rows.append({k: str(v)[:8000] for k, v in dict(r).items()})\n"
        "    if len(rows) >= min(int(n), 1000):\n"
        "        break\n"
        "print(json.dumps(rows, ensure_ascii=False))\n")
    try:
        r = subprocess.run(
            [_worker_python(), "-c", worker, dataset_id, config, split,
             str(n), str(skip)],
            capture_output=True, text=True, timeout=600)
        out = r.stdout.strip()
        if out.startswith("["):       # valid payload beats exit status
            return out
        err = [l for l in r.stderr.strip().splitlines() if l.strip()]
        return "error: fetch worker failed: " + (err[-1][:300] if err
                                                 else "unknown")
    except subprocess.TimeoutExpired:
        return "error: fetch timed out after 600s"


@tool
def fetch_hf_rows_with_images(dataset_id: str, n: int = 30, skip: int = 0,
                              config: str = "", split: str = "train") -> str:
    """Stream rows from a HuggingFace dataset that CONTAINS IMAGES: image
    columns are saved as PNG files under the workspace (files/hf<row>/) and
    the returned JSON gives each row's text fields plus the saved image
    paths. Use this instead of fetch_hf_rows for vision datasets.

    Args:
        dataset_id: hub id of a vision/VQA dataset
        n: how many rows (max 200 — images are heavy)
        skip: rows to skip first
        config: dataset config name if required
        split: which split to stream
    """
    import os
    import subprocess
    import sys as _sys
    ws = _workspace()
    worker = (
        "import json, os, sys\n"
        "from datasets import load_dataset\n"
        "did, cfg, split, n, skip, out = sys.argv[1:7]\n"
        "ds = load_dataset(did, cfg or None, streaming=True, split=split)\n"
        "rows, taken = [], 0\n"
        "for i, r in enumerate(ds):\n"
        "    if i < int(skip):\n"
        "        continue\n"
        "    rec, imgs = {}, []\n"
        "    d = os.path.join(out, 'files', f'hf{i}')\n"
        "    for k, v in dict(r).items():\n"
        "        if hasattr(v, 'save'):\n"
        "            os.makedirs(d, exist_ok=True)\n"
        "            p = os.path.join(d, f'{k}.png')\n"
        "            v.convert('RGB').save(p)\n"
        "            imgs.append(p)\n"
        "        elif isinstance(v, list) and v and hasattr(v[0], 'save'):\n"
        "            os.makedirs(d, exist_ok=True)\n"
        "            for j, im in enumerate(v[:12]):\n"
        "                p = os.path.join(d, f'{k}_{j}.png')\n"
        "                im.convert('RGB').save(p)\n"
        "                imgs.append(p)\n"
        "        else:\n"
        "            rec[k] = str(v)[:800]\n"
        "    rec['image_paths'] = imgs\n"
        "    rows.append(rec)\n"
        "    taken += 1\n"
        "    if taken >= min(int(n), 200):\n"
        "        break\n"
        "print(json.dumps(rows, ensure_ascii=False))\n")
    try:
        r = subprocess.run(
            [_worker_python(), "-c", worker, dataset_id, config, split,
             str(n), str(skip), str(ws)],
            capture_output=True, text=True, timeout=900)
        out = r.stdout.strip()
        if out.startswith("["):       # valid payload beats exit status
            return out
        err = [l for l in r.stderr.strip().splitlines() if l.strip()]
        return "error: fetch worker failed: " + (err[-1][:300] if err
                                                 else "unknown")
    except subprocess.TimeoutExpired:
        return "error: fetch timed out after 900s"


@tool
def web_search(query: str) -> str:
    """Web search returning titles and snippets.

    Args:
        query: search terms
    """
    try:
        from ddgs import DDGS
        with DDGS() as d:
            rows = list(d.text(query, max_results=8))
        if not rows:
            return "no results — try search_wikipedia or search_hf_datasets instead"
        return "\n".join(f"{r.get('title','')}: {_clean_cut(r.get('body',''), 300)}"
                         for r in rows)
    except Exception as e:
        return f"error: {e} — try search_wikipedia or search_hf_datasets instead"


def _clean_cut(text: str, limit: int) -> str:
    """Trim to limit without cutting mid-word/mid-sentence.

    Downstream audits reject mid-word truncation, and agents excerpt tool
    output verbatim — so tools must never emit ragged edges. Prefer the last
    sentence end within the limit; fall back to the last word boundary with a
    real-search-snippet-style ellipsis.
    """
    text = str(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for stop in (". ", "! ", "? "):
        i = cut.rfind(stop)
        if i > limit * 0.5:
            return cut[:i + 1]
    i = cut.rfind(" ")
    return (cut[:i] if i > 0 else cut) + " …"



def _worker_python() -> str:
    """Interpreter for dataset-worker subprocesses. The repo venv lives on a
    FUSE mount with wedged native-lib pages (image decode segfaults); prefer
    a healthy local-disk interpreter when available."""
    import os
    import sys as _sys
    cand = os.environ.get("P2S_WORKER_PYTHON",
                          "/mnt/localssd/bni-venv-serve/bin/python")
    return cand if os.path.exists(cand) else _sys.executable


def _workspace():
    import os
    from pathlib import Path
    ws = os.environ.get("P2S_WORKSPACE")
    if not ws:
        raise RuntimeError("P2S_WORKSPACE not set")
    return Path(ws)


def _safe(relpath: str):
    ws = _workspace().resolve()
    p = (ws / relpath).resolve()
    if not str(p).startswith(str(ws)):
        raise ValueError(f"path escapes workspace: {relpath}")
    return p


@tool
def write_file(relpath: str, content: str) -> str:
    """Write a text file into the dataset workspace (relative path only).

    Args:
        relpath: path relative to the workspace, e.g. 'items.json' or 'verify.py'
        content: full file content to write
    """
    p = _safe(relpath)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {relpath} ({len(content)} chars)"


@tool
def read_file(relpath: str) -> str:
    """Read a text file from the dataset workspace (truncated to 4000 chars).

    Args:
        relpath: path relative to the workspace
    """
    try:
        return _safe(relpath).read_text(encoding="utf-8")[:4000]
    except Exception as e:
        return f"error: {e}"


@tool
def list_workspace() -> str:
    """List all files currently in the dataset workspace."""
    ws = _workspace()
    return "\n".join(str(f.relative_to(ws)) for f in sorted(ws.rglob("*"))
                     if f.is_file()) or "(empty)"


def _norm_words(text: str) -> frozenset:
    import re
    return frozenset(re.sub(r"[^a-z0-9 ]", "", str(text).lower()).split())


@tool
def add_items(items_json: str) -> str:
    """Deliver dataset items incrementally (the ONLY way items are accepted).
    Each item is validated on the spot and appended durably; malformed or
    near-duplicate items are rejected with a reason so you can fix and retry.
    Deliver in small batches (3-8 items) as you build them.

    Args:
        items_json: a JSON LIST of items, each exactly
            {"id": "<unique string>", "input": "<full input text as ONE flat
            string, exactly what the model will see>", "reference_output":
            "<correct output as a string>"}. No nested objects.
    """
    import json
    import re as _re
    ws = _workspace()
    # optional harness-written structural contract (checked BEFORE difficulty
    # screening ever sees an item — malformed must not masquerade as hard)
    contract = {}
    cpath = ws / "item_contract.json"
    if cpath.exists():
        try:
            contract = json.loads(cpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            contract = {}
    path = ws / "items.jsonl"
    existing: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                existing.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    seen_ids = {i["id"] for i in existing}
    seen_words = [_norm_words(i.get("reference_output", "")) |
                  _norm_words(i.get("input", "")[-300:]) for i in existing]
    if isinstance(items_json, (list, dict)):   # tolerate direct objects
        batch = items_json
    else:
        try:
            batch = json.loads(items_json, strict=False)
        except json.JSONDecodeError as e:
            return f"REJECTED ALL: items_json is not valid JSON ({e})"
    if isinstance(batch, dict):
        batch = [batch]
    accepted, rejected = 0, []
    with open(path, "a", encoding="utf-8") as f:
        for k, it in enumerate(batch):
            if not isinstance(it, dict):
                rejected.append(f"#{k}: not an object"); continue
            iid = it.get("id")
            inp, ref = it.get("input"), it.get("reference_output")
            if not (isinstance(iid, str) and iid.strip()):
                rejected.append(f"#{k}: missing/invalid id"); continue
            if not isinstance(inp, str):
                rejected.append(f"{iid}: input must be a FLAT STRING, got "
                                f"{type(inp).__name__} — flatten it"); continue
            if not (isinstance(ref, str) and ref.strip()):
                rejected.append(f"{iid}: reference_output must be a non-empty "
                                "string"); continue
            min_chars = int(contract.get("min_input_chars", 80))
            if contract.get("require_files") and not it.get("files"):
                rejected.append(
                    f"{iid}: this task requires FILE items — include "
                    '"files": [<starting filenames>] and "reference_files": '
                    '["expected_<name>", ...] in the item, with '
                    f"files/{iid}/build.py staged FIRST"); continue
            if it.get("files"):
                # files-mode item: either a generator script is staged
                # (synthesized artifacts) or the declared files already exist
                # in the workspace (retrieved artifacts, e.g. saved images)
                bdir = _safe(f"files/{iid}")
                has_builder = bdir.is_dir() and list(bdir.glob("build*.py"))
                all_exist = all(
                    (_safe(str(f)).exists() or (bdir / str(f)).exists())
                    for f in it["files"])
                if not (has_builder or all_exist):
                    rejected.append(f"{iid}: declared files but neither a "
                                    f"files/{iid}/build*.py generator nor the "
                                    "declared files themselves exist in the "
                                    "workspace"); continue
            elif len(inp) < min_chars:
                rejected.append(f"{iid}: input too short ({len(inp)} < {min_chars} "
                                "chars) — must contain the FULL context per spec, "
                                "not just the clue/question"); continue
            if contract.get("require_grounded") and not it.get("files"):
                _t = lambda s: " ".join(_re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())  # noqa: E731
                if _t(ref) not in _t(inp):
                    rejected.append(
                        f"{iid}: reference_output {ref[:40]!r} does not appear "
                        "verbatim in the input — the answer must be an exact "
                        "span from the provided content (no rephrasing, no "
                        "added framing words)"); continue
            rx = contract.get("required_regex")
            if rx:
                n_req = int(contract.get("min_matches", 1))
                if len(_re.findall(rx, inp)) < n_req:
                    rejected.append(
                        f"{iid}: input structure invalid — needs >= {n_req} "
                        f"segments matching /{rx}/ (e.g. the ~10 snippets the "
                        "spec requires)"); continue
            if iid in seen_ids:
                rejected.append(f"{iid}: duplicate id"); continue
            words = _norm_words(ref) | _norm_words(inp[-300:])
            # file items share operational vocabulary (filter/sort/save...);
            # their identity is the workbook content, so the text-level
            # near-dup guard produces false positives — skip it for them
            if not it.get("files") and any(
                    len(words & s) / max(1, len(words | s)) > 0.7
                    for s in seen_words):
                rejected.append(f"{iid}: near-duplicate of an accepted item — "
                                "cover a different fact/topic"); continue
            row = {"id": iid.strip(), "input": inp,
                   "reference_output": ref.strip()}
            for k in ("files", "reference_files"):
                if isinstance(it.get(k), list):
                    row[k] = [str(x) for x in it[k]]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            seen_ids.add(iid); seen_words.append(words); accepted += 1
    total = len(existing) + accepted
    msg = f"accepted {accepted}; TOTAL items now {total}"
    if rejected:
        msg += "; rejected " + str(len(rejected)) + ": " + " | ".join(rejected[:5])
    return msg



# ---------- prompt2model-inspired retrieval upgrades (2026-08-06) ----------

def _llm(messages: list, *, frontier: bool = True, temperature: float = 0.2,
         max_tokens: int = 1500) -> str:
    """Lightweight LLM call for tool-internal reasoning. frontier=True uses
    the configured agent model (P2S_AGENT_*); False uses the local target
    model — cheap bulk work."""
    import os

    from openai import OpenAI
    if frontier and os.environ.get("P2S_AGENT_MODEL"):
        base = (os.environ.get("P2S_AGENT_BASE_URL")
                or os.environ.get("P2S_DATA_AGENT_BASE_URL"))
        key = (os.environ.get("P2S_AGENT_API_KEY")
               or os.environ.get("P2S_DATA_AGENT_API_KEY") or "EMPTY")
        model = os.environ.get("P2S_AGENT_MODEL")
    else:
        base = os.environ.get("P2S_TARGET_LLM_BASE_URL",
                              "http://127.0.0.1:8000/v1")
        key, model = "EMPTY", os.environ.get("P2S_TARGET_MODEL",
                                             "Qwen/Qwen3-32B")
    client = OpenAI(base_url=base, api_key=key, timeout=300)
    import time as _t
    kwargs: dict = {"temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(6):
        try:
            r = client.chat.completions.create(
                model=model, messages=messages, **kwargs)
            return r.choices[0].message.content or ""
        except Exception as e:
            s = str(e)
            # reasoning-model param quirks (mirrors LLMBridge stripping)
            if "'temperature'" in s and "temperature" in kwargs:
                kwargs.pop("temperature"); continue
            if "max_tokens" in s and "max_tokens" in kwargs:
                kwargs["extra_body"] = {
                    "max_completion_tokens": kwargs.pop("max_tokens")}
                continue
            if attempt == 5:
                raise
            _t.sleep(min(60, 2 ** attempt * 3))
    return ""


def _rightmost_json(text: str):
    """Last balanced {...} in the text (tolerates reasoning before JSON)."""
    import json as _json
    end = None
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == "}":
            if end is None:
                end = i
            depth += 1
        elif c == "{":
            depth -= 1
            if depth == 0 and end is not None:
                try:
                    return _json.loads(text[i:end + 1], strict=False)
                except _json.JSONDecodeError:
                    end = None
                    depth = 0
    return None


@tool
def select_dataset_columns(dataset_id: str, task_description: str,
                           config: str = "", split: str = "train") -> str:
    """Decide which of a dataset's columns are the task's input and output —
    or whether the dataset is IRRELEVANT to the task. Peeks the real schema
    and sample rows first; the returned columns are validated against the
    actual schema. Respect a verdict of 'irrelevant': move to another dataset
    rather than forcing a bad fit.

    Args:
        dataset_id: hub id to examine
        task_description: what the task needs (inputs and outputs)
        config: dataset config if required
        split: split to peek
    """
    import json as _json
    peek = peek_hf_dataset(dataset_id, config, split)
    if peek.startswith("error"):
        return peek
    prompt = (
        "Analyze whether this dataset fits the task, and if so which columns "
        "are the INPUT and which single column is the OUTPUT. It is completely "
        "acceptable — and important — to answer that the dataset is "
        "irrelevant if no columns fit the task.\n\n"
        f"TASK: {task_description}\n\nDATASET {dataset_id} sample rows:\n"
        f"{peek[:3000]}\n\n"
        'Reply with JSON only: {"verdict": "relevant"|"irrelevant"|'
        '"ambiguous", "input_columns": [..], "output_column": "..", '
        '"reason": ".."}')
    out = _llm([{"role": "user", "content": prompt}])
    parsed = _rightmost_json(out)
    if not parsed:
        return "error: column selection produced no JSON"
    # fail-closed validation against the real schema
    try:
        row0 = _json.loads(peek.split("\n---\n")[0], strict=False)
        schema = set(row0.keys())
    except Exception:
        schema = set()
    if parsed.get("verdict") == "relevant" and schema:
        cols = list(parsed.get("input_columns", [])) +             [parsed.get("output_column")]
        bad = [c for c in cols if c not in schema]
        if bad:
            parsed["verdict"] = "irrelevant"
            parsed["reason"] = (f"selected columns {bad} do not exist in the "
                                f"schema {sorted(schema)} — treat as "
                                "irrelevant")
    return _json.dumps(parsed, ensure_ascii=False)


@tool
def make_transform_plan(dataset_id: str, task_description: str,
                        item_format: str, config: str = "",
                        split: str = "train") -> str:
    """Write a REUSABLE transformation plan for converting this dataset's
    rows into task items. The plan is generated ONCE (reason here, at high
    quality) and then executed cheaply per-row by transform_rows_with_plan.

    Args:
        dataset_id: hub id of the source dataset
        task_description: what the task needs
        item_format: the exact target item format, e.g. '{"id", "input":
            "<full model input>", "reference_output": "<correct output>"}'
        config: dataset config if required
        split: split to sample
    """
    peek = peek_hf_dataset(dataset_id, config, split)
    if peek.startswith("error"):
        return peek
    prompt = (
        "You are a planning agent. Write a NUMBERED, sequential plan for "
        "transforming rows of the dataset below into task items. Steps may: "
        "choose/combine/expand columns into the item input; derive the "
        "reference output from a column; or return null for rows that do "
        "not fit the task. Keep steps simple, explicit, concise; the plan "
        "will be executed mechanically per-row by a smaller model.\n\n"
        f"TASK: {task_description}\nTARGET ITEM FORMAT: {item_format}\n\n"
        f"DATASET {dataset_id} sample rows:\n{peek[:3000]}\n\n"
        "Return ONLY the plan.")
    return _llm([{"role": "user", "content": prompt}], max_tokens=800)


@tool
def transform_rows_with_plan(dataset_id: str, plan: str,
                             task_description: str, n: int = 40,
                             skip: int = 0, config: str = "",
                             split: str = "train") -> str:
    """Execute a transformation plan over dataset rows (cheap local model,
    temperature 0). Aborts early if more than a third of rows fail the plan
    — a high failure rate means the dataset is a poor fit; move on. Returns
    a JSON list of {"input", "reference_output"} items for add_items.

    Args:
        dataset_id: hub id of the source dataset
        plan: the plan from make_transform_plan
        task_description: what the task needs
        n: how many rows to transform (max 120)
        skip: rows to skip first
        config: dataset config if required
        split: split to stream
    """
    import json as _json
    raw = fetch_hf_rows(dataset_id, n=min(int(n), 120), skip=skip,
                        config=config, split=split)
    if not raw.lstrip().startswith("["):
        return raw
    rows = _json.loads(raw)
    items, failures = [], 0
    budget = max(3, int(len(rows) * 0.34))
    for r in rows:
        prompt = (
            f"TASK: {task_description}\n\nTRANSFORMATION PLAN:\n{plan}\n\n"
            f"DATASET ROW:\n{_json.dumps(r, ensure_ascii=False)[:2500]}\n\n"
            "Execute the plan on this row. If the row does not fit the task, "
            'reply {"input": null}. Otherwise end your reply with JSON: '
            '{"input": "<full item input>", "reference_output": '
            '"<correct output>"}')
        try:
            out = _llm([{"role": "user", "content": prompt}], frontier=False,
                       temperature=0.0, max_tokens=900)
        except Exception:
            failures += 1
            if failures > budget:
                break
            continue
        parsed = _rightmost_json(out)
        if (not parsed or not parsed.get("input")
                or not parsed.get("reference_output")):
            failures += 1
            if failures > budget:
                break
            continue
        items.append({"input": str(parsed["input"]),
                      "reference_output": str(parsed["reference_output"])})
    status = ("aborted: failure rate exceeded budget"
              if failures > budget else "ok")
    return _json.dumps({"status": status, "n_items": len(items),
                        "n_failures": failures, "items": items},
                       ensure_ascii=False)


@tool
def search_hf_datasets_hyde(task_description: str) -> str:
    """Better dataset search: writes a hypothetical dataset card for the
    task (HyDE), extracts search phrases from it, and merges keyword-search
    results across them. Use when plain search_hf_datasets finds nothing
    good.

    Args:
        task_description: the task needing data
    """
    card = _llm([{"role": "user", "content":
                  "Write a short hypothetical HuggingFace dataset card "
                  "(title + 3-sentence description + typical column names) "
                  "for a dataset that would be PERFECT for this task:\n"
                  + task_description
                  + "\nThen on the final line write SEARCHES: followed by "
                    "4 comma-separated short search phrases for finding "
                    "such datasets."}], max_tokens=400)
    phrases = []
    for line in card.splitlines():
        if line.strip().upper().startswith("SEARCHES:"):
            phrases = [p.strip() for p in
                       line.split(":", 1)[1].split(",") if p.strip()][:4]
    if not phrases:
        phrases = [task_description[:60]]
    seen, out = set(), []
    for ph in phrases:
        for line in search_hf_datasets(ph).splitlines():
            name = line.split(" ")[0]
            if name and name not in seen and not line.startswith("error"):
                seen.add(name)
                out.append(line)
    return ("HYPOTHETICAL CARD:\n" + card[:600] + "\n\nCANDIDATES:\n"
            + "\n".join(out[:20]))


@tool
def fetch_pdf_pages(url: str, doc_name: str, max_pages: int = 40,
                    dpi: int = 110) -> str:
    """Download a PDF (e.g. an arXiv paper or a conference poster) and render
    its pages as PNG images under the workspace (files/<doc_name>/). Returns
    a JSON list of the saved page paths. Use this to CONSTRUCT document-QA
    data from real documents when no existing dataset matches the task's
    document channel.

    Args:
        url: direct PDF url (e.g. https://arxiv.org/pdf/2301.00001)
        doc_name: short id for the document (its directory name)
        max_pages: cap on rendered pages
        dpi: render resolution
    """
    import json as _json
    import re as _re
    import subprocess
    ws = _workspace()
    safe = _re.sub(r"[^A-Za-z0-9_.-]", "_", doc_name)[:60]
    out_dir = ws / "files" / safe
    worker = (
        "import json, os, sys, urllib.request\n"
        "import pymupdf\n"
        "url, out_dir, max_pages, dpi = sys.argv[1:5]\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "pdf = os.path.join(out_dir, 'doc.pdf')\n"
        "req = urllib.request.Request(url, headers={'User-Agent':'research'})\n"
        "open(pdf,'wb').write(urllib.request.urlopen(req, timeout=120).read())\n"
        "doc = pymupdf.open(pdf)\n"
        "paths = []\n"
        "for i, page in enumerate(doc):\n"
        "    if i >= int(max_pages):\n"
        "        break\n"
        "    pix = page.get_pixmap(dpi=int(dpi))\n"
        "    p = os.path.join(out_dir, f'page_{i:02d}.png')\n"
        "    pix.save(p)\n"
        "    paths.append(p)\n"
        "os.remove(pdf)\n"
        "print(json.dumps(paths))\n")
    try:
        r = subprocess.run([_worker_python(), "-c", worker, url, str(out_dir),
                            str(max_pages), str(dpi)],
                           capture_output=True, text=True, timeout=600)
        for line in reversed(r.stdout.strip().splitlines()):
            if line.strip().startswith("["):
                return line.strip()
        err = [l for l in r.stderr.strip().splitlines() if l.strip()]
        return "error: " + (err[-1][:250] if err else "no output")
    except subprocess.TimeoutExpired:
        return "error: pdf fetch/render timed out"

ALL_TOOLS = [search_wikipedia, get_wikipedia_page, search_hf_datasets,
             search_hf_datasets_hyde, peek_hf_dataset, fetch_hf_rows,
             fetch_hf_rows_with_images, fetch_pdf_pages, select_dataset_columns,
             make_transform_plan, transform_rows_with_plan, web_search,
             write_file, read_file, list_workspace, add_items]
