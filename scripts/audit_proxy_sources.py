"""Offline, retrospective source inventory and lexical test-overlap screen.

Only saved proxy training/final-selection/replay items are covered. Historical
acceptance batches and discovery previews are not reconstructed from current
Hub data. This is not a certification of contamination-free experiments.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_main_table import ROWS
from prompt2skill.baselines.domain_skills import completed_score

OUT = ROOT / "runs/paper-evidence-audit"
TASKS = ("searchqa", "squad", "aime", "spreadsheet")
ORIGINAL = {
    "Qwen3-8B": ("loop-qa-8b-diag", "loop-squad-auto-8b-rgpt", "loop-math-8b-rgpt", "loop-sb0"),
    "Qwen3-32B": ("loop-qa-32b-diag", "loop-squad-32b-rgpt", "loop-math-rgpt", "loop-sb0"),
    "Claude Haiku 4.5": ("loop-qa-haiku-rgpt", "loop-squad-haiku-rgpt", "loop-math-haiku-rgpt", "loop-sb-haiku"),
    "GPT-5.5": ("loop-qa-gpt55", "loop-squad-gpt55-rgpt", "loop-math-gpt55-rgpt", "loop-sb-gpt55"),
}


def read(path):
    return json.loads(path.read_text())


def fingerprint(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def normalize(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text))).casefold()
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(re.findall(r"\w+", text))


def grams(text, n=5):
    words = text.split()
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


def question(item):
    if item.get("question") or item.get("problem"):
        return item.get("question", item.get("problem"))
    text = item.get("input", "")
    match = re.search(r"(?:^|\n)(?:Question|Problem):\s*(.*?)(?=\n\s*\n[A-Z][A-Za-z ]*:\s*|\Z)", text, re.S)
    return match.group(1) if match else text


class TextIndex:
    def __init__(self, targets):
        self.targets = targets
        self.exact = defaultdict(set)
        self.inverted = defaultdict(set)
        self.qnorm = []
        self.qgrams = []
        self.contexts = []
        self.context_index = defaultdict(set)
        for i, item in enumerate(targets):
            q = normalize(question(item))
            self.qnorm.append(q)
            self.qgrams.append(grams(q))
            self.exact[q].add(i)
            for g in grams(q, 3):
                self.inverted[g].add(i)
            context = normalize(item.get("context", ""))
            self.contexts.append((context, grams(context)))
            for g in self.contexts[-1][1]:
                self.context_index[g].add(i)

    def check(self, item):
        q = normalize(question(item))
        full = normalize(item.get("input", question(item)))
        return self.check_text(q, full)

    @lru_cache(maxsize=20000)
    def check_text(self, q, full):
        qg, fg = grams(q), grams(full)
        found = defaultdict(set)
        found["question_exact"].update(self.exact.get(q, ()))
        candidates = set().union(*(self.inverted.get(g, set()) for g in grams(full, 3))) if full else set()
        for i in candidates:
            target, tg = self.qnorm[i], self.qgrams[i]
            if len(target) >= 20 and len(target.split()) >= 4 and f" {target} " in f" {full} ":
                found["question_containment"].add(i)
            if len(q.split()) >= 8 and len(target.split()) >= 8 and qg and tg:
                near = len(qg & tg) / len(qg | tg) >= .8
                if not near and min(len(q), len(target)) / max(len(q), len(target)) >= .8:
                    matcher = SequenceMatcher(None, q, target, autojunk=False)
                    near = matcher.quick_ratio() >= .9 and matcher.ratio() >= .9
                if near:
                    found["question_near"].add(i)
        contexts = set().union(*(self.context_index.get(g, set()) for g in fg)) if fg else set()
        for i in contexts:
            context, cg = self.contexts[i]
            if len(context.split()) < 20:
                continue
            if f" {context} " in f" {full} ":
                found["passage_containment"].add(i)
            elif cg and len(cg & fg) / len(cg) >= .8:
                found["passage_near"].add(i)
        return {key: sorted(ids) for key, ids in found.items() if ids}


def test_sets():
    paths = {"searchqa": ROOT / "third_party/skillopt_data/searchqa_split/test/items.json",
             "squad": ROOT / "data/squad-test.json", "aime": ROOT / "data/aime-test.json",
             "spreadsheet": ROOT / "third_party/Trace2Skill/data/spreadsheetbench_verified/spreadsheetbench_verified_400/dataset.json"}
    targets = {task: read(path) for task, path in paths.items()}
    # SearchQA snippets are not model inputs in this evaluation.
    targets["searchqa"] = [{"id": r["id"], "question": r["question"]} for r in targets["searchqa"]]
    heldout = set(read(ROOT / "runs/sb-test-evals/split.json")["test"])
    targets["spreadsheet"] = [{"id": str(r["id"]), "input": r["instruction"]}
                              for r in targets["spreadsheet"] if str(r["id"]) in heldout]
    assert [len(targets[t]) for t in TASKS] == [1400, 1000, 120, 280]
    return targets, [fingerprint(p) for p in paths.values()]


def inventory():
    rows = []
    for model, cells in ROWS:
        for ti, task in enumerate(TASKS):
            directory, labels = cells[ti * 3 + 2]
            for rep, label in enumerate(labels, 1):
                result = ROOT / directory / (label + ".json")
                if not result.exists():
                    continue
                wd = ORIGINAL[model][ti]
                if rep > 1 and task != "spreadsheet":
                    if model == "Qwen3-8B" and task == "squad":
                        wd = "loop-squad-8b-rgpt"
                    if task == "searchqa" and model == "Claude Haiku 4.5":
                        wd = "loop-qa-haiku"
                    wd += f"-rep{rep}"
                rows.append({"model": model, "benchmark": task, "replicate": rep,
                             "evaluation": str(result.relative_to(ROOT)),
                             "workdir": "work/" + wd,
                             "mapping": "Main-table evaluation labels and archived launch/skill mappings"})
    cfg = read(ROOT / "configs/model_extension.json")
    names = {m["solver"]: m.get("name", m["model"]) for m in cfg["models"]}
    for task in TASKS:
        for result in sorted((ROOT / "runs/model-extension/evals" / task).glob("*-p2s-r*.json")):
            if result.name.endswith((".config.json", ".complete.json")) or completed_score(result) is None:
                continue
            config = read(result.with_suffix(".config.json"))
            solver, rep = result.stem.split("-p2s-r")
            command = config["command"]
            if "--skill" in command:
                skill = Path(command[command.index("--skill") + 1])
                wd = skill.parent
            elif task == "spreadsheet":
                wd = ROOT / "work/loop-sb0"
            else:
                raise ValueError(f"Cannot locate optimization artifacts: {result}")
            rows.append({"model": names[solver], "benchmark": task, "replicate": int(rep),
                         "evaluation": str(result.relative_to(ROOT)),
                         "workdir": str(wd.relative_to(ROOT)),
                         "mapping": "Verified evaluation receipt and --skill command; spreadsheet reuses fixed draft"})
    return rows


def audit_saved(task, wd, index):
    path = ROOT / wd / "state.json"
    if not path.exists():
        return {"status": "missing_checkpoint", "workdir": wd, "benchmark": task}
    state = read(path)
    sources = []
    if task == "searchqa" and "bank_cursor" in state:
        sources = [{"id": "openaccess-ai-collective/jeopardy", "config": "",
                    "cursor": state["bank_cursor"], "selection": "fixed bank in historical runner"}]
    else:
        sources = [{**bank, "cursor": state.get("cursors", {}).get(bank["id"], 0),
                    "selection": "saved discovered bank (cursor is fetched-row offset, not admitted count)"}
                   for bank in state.get("banks", [])]
    for source in sources:
        source.update(split="train (inferred from fetch_hf_rows default; not recorded per item)",
                      revision="not recorded", admitted_item_count=None)
    items = []
    artifacts = [fingerprint(path)]
    sections = {}
    if task == "spreadsheet":
        pool = ROOT / wd / "pool/items.json"
        by_id = {r["id"]: r for r in read(pool)} if pool.exists() else {}
        if pool.exists():
            artifacts.append(fingerprint(pool))
        sources = [{"id": "synthetic workbook tasks", "selection": "data-agent generation",
                    "revision": "local snapshot", "split": "train/frozen_val"}]
    for section in ("train", "frozen_val", "replay"):
        content = state.get(section, [])
        sections[section] = len(content)
        for i, row in enumerate(content):
            item = by_id.get(row) if isinstance(row, str) and task == "spreadsheet" else row
            if isinstance(item, dict) and isinstance(item.get("input"), str):
                items.append((section, i, item))
    flags = []
    checked = set()
    for section, i, item in items:
        identity = normalize(item["input"])
        if identity in checked:
            continue
        checked.add(identity)
        hits = index.check(item)
        if hits:
            flags.append({"section": section, "index": i,
                          "input_sha256": hashlib.sha256(item["input"].encode()).hexdigest(),
                          "input_excerpt": item["input"][:240],
                          "matches": {key: [str(index.targets[j].get("id", j)) for j in ids]
                                      for key, ids in hits.items()}})
    counts = {kind: sum(kind in f["matches"] for f in flags) for kind in
              ("question_exact", "question_containment", "question_near", "passage_containment", "passage_near")}
    return {"status": "saved_items_screened", "benchmark": task, "workdir": wd,
            "sources": sources, "sections": sections, "unique_saved_inputs": len(checked),
            "flagged_proxy_inputs": len(flags), "flag_counts": counts, "flags": flags,
            "artifacts": artifacts,
            "coverage": "Saved train, frozen_val, replay only. Acceptance and source-discovery previews are not archived here.",
            "spreadsheet_caveat": "Instruction text only; workbook content and initial draft construction are not certified by this screen." if task == "spreadsheet" else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets, target_files = test_sets()
    indices = {task: TextIndex(rows) for task, rows in targets.items()}
    rows = inventory()
    pairs = list(dict.fromkeys((r["benchmark"], r["workdir"]) for r in rows))
    print(f"Screening {len(pairs)} checkpoints covering {len(rows)} evaluation runs", flush=True)
    audits = {}
    def one(pair):
        task, wd = pair
        audit = audit_saved(task, wd, indices[task])
        print(f"{task} {wd}: {audit.get('unique_saved_inputs', '?')} saved, {audit.get('flagged_proxy_inputs', '?')} flagged", flush=True)
        return pair, audit
    with ThreadPoolExecutor(max_workers=4) as executor:
        for pair, audit in executor.map(one, pairs):
            audits[pair] = audit
    for row in rows:
        row["audit"] = audits[row["benchmark"], row["workdir"]]
    payload = {"scope": "Completed main-table P2S evaluations, including model extension; not canceled runs or separate ablations",
               "method": "HTML-unescaped Unicode NFKC/casefold alphanumeric tokens. Exact question match; full normalized question containment (>=20 chars, >=4 tokens); near-question five-token-shingle Jaccard >=0.8 OR SequenceMatcher character ratio >=0.9 (>=8 tokens, candidate retrieval shares a three-token shingle); full passage containment or >=0.8 target-passage five-shingle coverage (>=20 tokens). No answer-only matching. Lexical flags require review; these checks do not detect arbitrary paraphrases or pretraining exposure.",
               "limitations": "No pinned historical dataset revisions or item-level source IDs in legacy pools. Train split inferred from loader default. No comprehensive acceptance/discovery-preview audit. Spreadsheet workbook and initial-draft provenance not certified. Zero flags are not a contamination-free guarantee.",
               "targets": target_files, "runs": rows}
    (OUT / "retrieval_overlap.json").write_text(json.dumps(payload, indent=2) + "\n")
    md = ["# Retrieved sources and retrospective test-overlap screen", "",
          payload["scope"] + ".", "", payload["method"], "", "**Coverage limits:** " + payload["limitations"], "",
          "Banks listed below were recorded as discovered; a positive cursor indicates attempted bulk fetching, not a known number of retained items. Exact item-to-bank attribution was discarded by legacy mapping. The named train split is inferred, and historical revisions are unavailable.", "",
          "| Model | Test | Run | Recorded banks / generation | Saved unique inputs | Flagged inputs | Checkpoint |",
          "|---|---|---:|---|---:|---:|---|"]
    for r in rows:
        a = r["audit"]
        banks = "; ".join(s["id"] + (f" [cursor {s['cursor']}]" if "cursor" in s else "") for s in a.get("sources", [])) or "unknown"
        md.append(f"| {r['model']} | {r['benchmark']} | {r['replicate']} | {banks} | {a.get('unique_saved_inputs', 'unknown')} | {a.get('flagged_proxy_inputs', 'unknown')} | `{r['workdir']}` |")
    md += ["", "Flagged pairs and target IDs are in `runs/paper-evidence-audit/retrieval_overlap.json`. Flags are screening findings, not automatically confirmed semantic duplicates. Counts repeat for evaluation replicates that reuse one optimized skill/checkpoint; they must not be summed as independent construction runs.", ""]
    (ROOT / "paper/retrieval_overlap_audit.md").write_text("\n".join(md))
    source_names = sorted({s["id"] for a in audits.values() for s in a.get("sources", [])})
    codes = {name: f"S{i+1}" for i, name in enumerate(source_names)}
    tex = [r"% Generated by scripts/audit_proxy_sources.py; requires longtable, booktabs, url.",
           r"\begin{longtable}{lp{.77\linewidth}}",
           r"\caption{Recorded proxy source banks. Historical revisions and per-item source counts were not retained.}\label{tab:proxy_source_key}\\",
           r"\toprule Key & Source \\", r"\midrule"]
    for name in source_names:
        tex.append(codes[name] + r" & \nolinkurl{" + name + r"} \\")
    tex += [r"\bottomrule\end{longtable}", r"\begin{longtable}{llrcrr}",
            r"\caption{Retrospective lexical overlap screen against the target test inputs. Saved counts cover unique inputs in each checkpoint's training, final-selection, and replay pools. Flags denote exact/near questions or shared passages. Repeated evaluations may reuse a checkpoint. Zero flags do not certify unarchived acceptance or discovery data; spreadsheet counts cover instructions only.}\label{tab:retrieval_overlap}\\",
            r"\toprule Model & Task & Run & Sources & Saved & Flagged \\", r"\midrule\endfirsthead",
            r"\toprule Model & Task & Run & Sources & Saved & Flagged \\", r"\midrule\endhead"]
    for row in rows:
        a = row["audit"]
        sources = ",".join(codes[s["id"]] for s in a.get("sources", [])) or "unknown"
        tex.append(f"{row['model']} & {row['benchmark']} & {row['replicate']} & {sources} & {a.get('unique_saved_inputs', '---')} & {a.get('flagged_proxy_inputs', '---')}" + r" \\")
    tex += [r"\bottomrule\end{longtable}"]
    (ROOT / "paper/retrieval_overlap_audit.tex").write_text("\n".join(tex) + "\n")
    print("Wrote paper/retrieval_overlap_audit.md and runs/paper-evidence-audit/retrieval_overlap.json", flush=True)


if __name__ == "__main__":
    main()
