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
        rows = HfApi().list_datasets(search=query, limit=10)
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
        "    rows.append({k: str(v)[:1000] for k, v in dict(r).items()})\n"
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


ALL_TOOLS = [search_wikipedia, get_wikipedia_page, search_hf_datasets,
             peek_hf_dataset, fetch_hf_rows, fetch_hf_rows_with_images,
             web_search, write_file, read_file, list_workspace, add_items]
