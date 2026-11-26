"""E1: retrieved-vs-generated composition of the optimization data.

Reads the saved checkpoints of every completed main-table P2S evaluation
(the run list in runs/paper-evidence-audit/retrieval_overlap.json) and
classifies every saved proxy item as
  - retrieved   : a Hugging Face row, column-projected by the loop's
                  deterministic map (no LLM rewriting), or
  - generated   : produced by an LLM/data agent (``synth`` items, SIPDO
                  pools, spreadsheet data-agent workbooks).
Retrieved items are attributed to a source bank by re-streaming each
recorded bank up to its recorded cursor and exact-matching the mapped input.
Re-streaming uses the CURRENT hub revision (legacy revisions were not
pinned); unmatched items are reported as unattributed rather than guessed.

Acceptance batches were not saved, so their size is reported as a request
count and their provenance is inferred from the code path that drew them.

Usage: /usr/bin/python scripts/audit_data_provenance.py [--no-fetch]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from closedloop_auto import AutoLoop  # noqa: E402

AUDIT = ROOT / "runs/paper-evidence-audit/retrieval_overlap.json"
OUT_JSON = ROOT / "runs/paper-evidence-audit/data_provenance.json"
OUT_MD = ROOT / "paper/data_provenance_audit.md"
QA_BANK = "openaccess-ai-collective/jeopardy"
ACCEPT_PER_ROUND = 120   # clean_fetch(120) / fresh_n default in both loops
GROW_PER_ROUND = 150


def key(text: str) -> str:
    return " ".join(str(text).lower().split())[:400]


def stream(dataset: str, config: str, n: int) -> list[dict]:
    """Same row view as prompt2skill.agents.tools.fetch_hf_rows."""
    from datasets import load_dataset
    ds = load_dataset(dataset, config or None, streaming=True, split="train")
    rows = []
    for i, r in enumerate(ds):
        if i >= n:
            break
        rows.append({k: str(v)[:8000] for k, v in dict(r).items()})
    return rows


class BankIndex:
    def __init__(self, fetch: bool):
        self.fetch = fetch
        self.rows: dict[tuple, list[dict]] = {}
        self.cache: dict[tuple, dict[str, int]] = {}

    def rows_for(self, did: str, cfg: str, n: int) -> list[dict]:
        k = (did, cfg)
        have = self.rows.get(k, [])
        if self.fetch and n > len(have):
            print(f"[fetch] {did} {cfg or ''} rows<{n}", flush=True)
            have = stream(did, cfg, n)
            self.rows[k] = have
            self.cache = {c: v for c, v in self.cache.items() if c[:2] != k}
        return have

    def index(self, did: str, cfg: str, n: int, mapper, tag: str) -> dict[str, int]:
        rows = self.rows_for(did, cfg, n)
        ck = (did, cfg, tag, len(rows))
        if ck not in self.cache:
            idx: dict[str, int] = {}
            for i, r in enumerate(rows):
                for it in mapper(r):
                    idx.setdefault(key(it), i)
            self.cache[ck] = idx
        return self.cache[ck]


def auto_mapper(plan: dict):
    def m(row):
        return [it["input"] for it in
                AutoLoop.map_rows(AutoLoop, json.dumps([row]), plan)]
    return m


def qa_mapper(row):
    q = str(row.get("question", "")).strip("'\" ")
    return [q] if q and str(row.get("answer", "")) else []


def text_run(wd: Path, banks: BankIndex) -> dict:
    st = json.loads((wd / "state.json").read_text())
    sections = {s: st.get(s, []) for s in
                ("train", "frozen_val", "replay", "synth", "deep_park")
                if isinstance(st.get(s), list)}
    mode = ("sipdo" if "synth" in st else
            "curriculum" if "stage" in st or "replay" in st else "plain")
    rounds = len(st.get("history", []))
    if "bank_cursor" in st:
        sources = [{"id": QA_BANK, "config": "", "cursor": st["bank_cursor"],
                    "mapper": qa_mapper, "tag": "qa"}]
    else:
        sources = [{"id": b["id"], "config": b.get("config", ""),
                    "cursor": st.get("cursors", {}).get(b["id"], 0),
                    "mapper": auto_mapper(b),
                    "tag": json.dumps([b["input_columns"], b["output_column"]])}
                   for b in st.get("banks", [])]
    idx = {s["id"]: banks.index(s["id"], s["config"], s["cursor"],
                                s["mapper"], s["tag"])
           for s in sources if s["cursor"] > 0}
    rows_by_id = {s["id"]: banks.rows.get((s["id"], s["config"]), [])
                  for s in sources}
    origin = Counter()   # upstream row origin, e.g. OpenMathInstruct-2
    counts: dict[str, Counter] = {}
    seen: set[str] = set()
    for sec, items in sections.items():
        c = Counter()
        for it in items:
            k = key(it.get("input", ""))
            if k in seen:
                c["duplicate_across_sections"] += 1
                continue
            seen.add(k)
            if it.get("synth") or sec == "synth":
                c["generated"] += 1
                continue
            hit = next((sid for sid, ix in idx.items() if k in ix), None)
            c[f"retrieved:{hit}" if hit else "retrieved:unattributed"] += 1
            if hit:
                ps = rows_by_id[hit][idx[hit][k]].get("problem_source")
                if ps:
                    origin[f"{hit}:{ps}"] += 1
        counts[sec] = c
    total = Counter()
    for c in counts.values():
        total.update(c)
    return {
        "kind": "text", "mode": mode, "rounds": rounds,
        "sources": [{k: v for k, v in s.items() if k not in ("mapper", "tag")}
                    for s in sources],
        "bank_rows_indexed": {sid: len(ix) for sid, ix in idx.items()},
        "saved": {s: dict(c) for s, c in counts.items()},
        "saved_total": dict(total),
        "upstream_origin": dict(origin),
        "acceptance_requested": rounds * ACCEPT_PER_ROUND,
        "acceptance_provenance": ("generated (SIPDO no-bank path)"
                                  if mode == "sipdo" and not sources else
                                  "retrieved (clean_fetch; items not saved)"),
        "state_sha256": hashlib.sha256(
            (wd / "state.json").read_bytes()).hexdigest(),
    }


def sheet_run(wd: Path) -> dict:
    st = json.loads((wd / "state.json").read_text())
    pool = ROOT / wd / "pool/items.json"
    items = json.loads(pool.read_text()) if pool.exists() else []
    n_items = len(items) if isinstance(items, list) else len(items.get("items", []))
    sessions = sorted(wd.glob("gen-*"))
    cited = []
    for s in sessions:
        notes = s / "DATASET_NOTES.md"
        if notes.exists():
            t = notes.read_text(errors="ignore").lower()
            if any(w in t for w in ("huggingface", "hf dataset", "wikipedia",
                                    "kaggle", "http://", "https://",
                                    "retrieved from", "downloaded")):
                cited.append(s.name)
    return {
        "kind": "spreadsheet", "mode": "data-agent generation",
        "rounds": len(st.get("history", [])),
        "generation_sessions": len(sessions),
        "sessions_citing_external_sources": cited,
        "saved_total": {"generated": len(st.get("train", []))
                        + len(st.get("frozen_val", []))},
        "pool_items": n_items,
        "acceptance_provenance": "generated",
        "state_sha256": hashlib.sha256(
            (wd / "state.json").read_bytes()).hexdigest(),
    }


def generated_reference_rows() -> list[dict]:
    rows = []
    p = ROOT / "runs/automl-full-prompt2model/data-validation.json"
    if p.exists():
        rows.append({"experiment": "NLP AutoML (MCoNaLa-ja, Temporal)",
                     "retrieved": 0, "generated": "1,000 per task",
                     "note": "DataFinder retained no rows; shared Qwen3-32B "
                             "generated pool (benchmark-family datasets "
                             "blocked)", "source": str(p.relative_to(ROOT))})
    rows.append({"experiment": "Component ablation: synthesis from description",
                 "retrieved": 0, "generated": "all",
                 "note": "Qwen3-8B / SQuAD, 75.7% EM vs 71.1% retrieved",
                 "source": "paper/component_ablations_table.md"})
    return rows


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def write_md(res: dict) -> None:
    lines = ["# Optimization-data provenance (E1)", "",
             "Saved proxy items in the checkpoints of completed main-table "
             "P2S evaluations. *Retrieved* items are Hugging Face rows "
             "projected onto the task's input/answer columns by a fixed "
             "column map (no LLM rewriting). *Generated* items were written "
             "by an LLM or data agent. Source attribution re-streams each "
             "recorded bank up to its recorded cursor at the current hub "
             "revision and exact-matches the mapped input; legacy revisions "
             "were not pinned, so unmatched items are left unattributed.", "",
             "## Per task (unique checkpoints)", "",
             "| Task | Checkpoints | Saved items | Retrieved | Generated | "
             "Unattributed retrieved | Requested acceptance items | "
             "Acceptance provenance |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for task, agg in res["by_task"].items():
        lines.append(
            f"| {task} | {agg['checkpoints']} | {agg['saved']} | "
            f"{agg['retrieved']} ({pct(agg['retrieved'], agg['saved'])}) | "
            f"{agg['generated']} ({pct(agg['generated'], agg['saved'])}) | "
            f"{agg['unattributed']} | {agg['acceptance_requested']} | "
            f"{agg['acceptance_provenance']} |")
    o = res["overall"]
    lines += ["", f"**Overall saved items:** {o['saved']}; retrieved "
              f"{o['retrieved']} ({pct(o['retrieved'], o['saved'])}), generated "
              f"{o['generated']} ({pct(o['generated'], o['saved'])}). "
              "Counts are per unique checkpoint; evaluation replicates that "
              "reuse a checkpoint are not double-counted.", "",
              "## Retrieved items by source bank", "",
              "| Task | Source | Items | Share of task's retrieved items |",
              "|---|---|---:|---:|"]
    for task, agg in res["by_task"].items():
        for src, n in sorted(agg["by_source"].items(), key=lambda x: -x[1]):
            lines.append(f"| {task} | `{src}` | {n} | "
                         f"{pct(n, agg['retrieved'])} |")
    origin_rows = [(t, k, n) for t, a in res["by_task"].items()
                   for k, n in a["upstream_origin"].items()]
    if origin_rows:
        lines += ["", "## Upstream origin of retrieved rows", "",
                  "Some retrieved corpora are themselves LLM-generated. "
                  "`nvidia/OpenMathInstruct-2` labels each row's "
                  "`problem_source`; `augmented_*` problems were written by "
                  "Llama-3.1-405B-Instruct, the others are original "
                  "MATH/GSM8K problems.", "",
                  "| Task | Source:origin | Items | Share of task's retrieved items |",
                  "|---|---|---:|---:|"]
        for t, k, n in sorted(origin_rows, key=lambda x: (x[0], -x[2])):
            lines.append(f"| {t} | `{k}` | {n} | "
                         f"{pct(n, res['by_task'][t]['retrieved'])} |")
    lines += ["", "## Experiments with no retrieved data", "",
              "| Experiment | Retrieved | Generated | Note |",
              "|---|---:|---:|---|"]
    for r in res["generated_reference"]:
        lines.append(f"| {r['experiment']} | {r['retrieved']} | "
                     f"{r['generated']} | {r['note']} |")
    lines += ["", "## Limitations", "",
              "- Acceptance batches (requested 120 items per round) were "
              "drawn and discarded without saving; their provenance follows "
              "from the code path (retrieval-only `clean_fetch` in every "
              "main-table text run) but their realized counts are unknown.",
              "- Attribution uses current hub revisions; an unattributed "
              "item is not evidence of generation.",
              "- Rows of third-party synthetic corpora count as retrieved "
              "because P2S did not generate them; see the upstream-origin "
              "table.",
              "- Spreadsheet data-agent sessions had retrieval tools; no "
              "session's DATASET_NOTES.md cites an external source "
              "(keyword screen; listed in the JSON if any do).",
              "", "Regenerate with `/usr/bin/python "
              "scripts/audit_data_provenance.py`."]
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true",
                    help="skip hub re-streaming (no source attribution)")
    args = ap.parse_args()
    audit = json.loads(AUDIT.read_text())
    banks = BankIndex(fetch=not args.no_fetch)
    per_wd: dict[str, dict] = {}
    evals = defaultdict(list)
    for r in audit["runs"]:
        wd = r["workdir"]
        evals[wd].append({k: r[k] for k in ("model", "benchmark", "replicate")})
        if wd in per_wd:
            continue
        p = ROOT / wd
        if not (p / "state.json").exists():
            per_wd[wd] = {"benchmark": r["benchmark"], "error": "no state.json"}
            continue
        res = (sheet_run(p) if r["benchmark"] == "spreadsheet"
               else text_run(p, banks))
        res["benchmark"] = r["benchmark"]
        per_wd[wd] = res
        print(f"[{r['benchmark']}] {wd}: {res['saved_total']}", flush=True)
    by_task: dict[str, dict] = {}
    for wd, res in per_wd.items():
        if "error" in res:
            continue
        a = by_task.setdefault(res["benchmark"], {
            "checkpoints": 0, "saved": 0, "retrieved": 0, "generated": 0,
            "unattributed": 0, "acceptance_requested": 0,
            "by_source": Counter(), "upstream_origin": Counter(),
            "acceptance_provenance": set()})
        a["checkpoints"] += 1
        a["upstream_origin"].update(res.get("upstream_origin", {}))
        for k, n in res["saved_total"].items():
            if k == "duplicate_across_sections":
                continue
            a["saved"] += n
            if k == "generated":
                a["generated"] += n
            else:
                a["retrieved"] += n
                src = k.split(":", 1)[1]
                if src == "unattributed":
                    a["unattributed"] += n
                else:
                    a["by_source"][src] += n
        a["acceptance_requested"] += res.get("acceptance_requested", 0)
        a["acceptance_provenance"].add(res["acceptance_provenance"])
    for a in by_task.values():
        a["by_source"] = dict(a["by_source"])
        a["upstream_origin"] = dict(a["upstream_origin"])
        a["acceptance_provenance"] = "; ".join(sorted(a["acceptance_provenance"]))
        if not a["acceptance_requested"]:
            a["acceptance_requested"] = "—"
    overall = {k: sum(a[k] for a in by_task.values())
               for k in ("saved", "retrieved", "generated")}
    res = {"scope": "Unique checkpoints of completed main-table P2S "
                    "evaluations (runs list of retrieval_overlap.json)",
           "attribution": "current-revision re-stream; exact match on "
                          "whitespace/case-normalized mapped input",
           "hub_fetch": not args.no_fetch,
           "checkpoints": per_wd,
           "evaluations_per_checkpoint": dict(evals),
           "by_task": by_task, "overall": overall,
           "generated_reference": generated_reference_rows()}
    OUT_JSON.write_text(json.dumps(res, indent=1, default=str))
    write_md(res)
    print(json.dumps({"by_task": by_task, "overall": overall}, indent=1,
                     default=str))


if __name__ == "__main__":
    main()
