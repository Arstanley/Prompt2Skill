"""E3 data: real human-labeled tasks with only a handful of demonstrations.

Builds, under data/e3/:
  - legalbench-<task>-{train,test}.json   rows {id, input, answer}
  - <task>-prompt.txt                     the user's request given to P2S
                                          (instruction + benchmark demos)
  - <task>-exclude.json                   [{"input": ...}] test (+ demo)
                                          inputs for acquisition overlap
                                          exclusion
  - legalbench-base-prompts/<task>.txt    official LegalBench prompt copy
  - manifest.json                         sources, sizes, sha256
Temporal and MCoNaLa-ja reuse the cached test sets and the request
prompts of the reported NLP-AutoML comparison.

Usage: .venv/bin/python scripts/e3_build_data.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/e3"
ROWS_API = "https://datasets-server.huggingface.co/rows"
LB_RAW = "https://raw.githubusercontent.com/HazyResearch/legalbench/main/tasks"
LEGALBENCH = {
    # task: (input column, first-demo marker in the official base prompt)
    "definition_extraction": ("text", "Sentence:"),
    "function_of_decision_section": ("Paragraph", "Text:"),
    "canada_tax_court_outcomes": ("text", "JUDGMENT EXCERPT:"),
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def rows(config: str, split: str) -> list[dict]:
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dataset": "nguha/legalbench", "config": config,
                                    "split": split, "offset": offset, "length": 100})
        page = json.loads(get(f"{ROWS_API}?{q}"))
        batch = [r["row"] for r in page["rows"]]
        out += batch
        offset += len(batch)
        if not batch or offset >= page["num_rows_total"]:
            return out


def request(header: str, demos: list[tuple[str, str]]) -> str:
    shown = "\n\n".join(f"Input: {x.strip()}\nOutput: {y.strip()}" for x, y in demos)
    return ("I want a model for the following legal task.\n\n" + header.strip()
            + "\n\nExamples:\n\n" + shown)


def write(path: Path, value) -> str:
    data = (value if isinstance(value, str) else
            json.dumps(value, ensure_ascii=False, indent=1)).encode()
    path.write_bytes(data)
    return sha(data)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "legalbench-base-prompts").mkdir(exist_ok=True)
    manifest = {"legalbench": {}, "other": {}}
    for task, (col, marker) in LEGALBENCH.items():
        base = get(f"{LB_RAW}/{task}/base_prompt.txt").decode()
        (OUT / "legalbench-base-prompts" / f"{task}.txt").write_text(base)
        header = base.split(marker, 1)[0]
        split = {s: [{"id": f"{task}-{s}-{r['index']}", "input": str(r[col]),
                      "answer": str(r["answer"])} for r in rows(task, s)]
                 for s in ("train", "test")}
        prompt = request(header, [(r["input"], r["answer"]) for r in split["train"]])
        excl = [{"input": r["input"]} for r in split["test"] + split["train"]]
        manifest["legalbench"][task] = {
            "source": f"nguha/legalbench:{task}", "input_column": col,
            "n_train_demos": len(split["train"]), "n_test": len(split["test"]),
            "labels": sorted({r["answer"] for r in split["test"]})
            if task != "definition_extraction" else "free-text term",
            "base_prompt_sha256": sha(base.encode()),
            "train_sha256": write(OUT / f"legalbench-{task}-train.json", split["train"]),
            "test_sha256": write(OUT / f"legalbench-{task}-test.json", split["test"]),
            "prompt_sha256": write(OUT / f"{task}-prompt.txt", prompt),
            "exclude_sha256": write(OUT / f"{task}-exclude.json", excl),
        }
        print(task, len(split["train"]), len(split["test"]), flush=True)

    temporal = json.loads((ROOT / "data/temporal-test.json").read_text())
    mconala = json.loads((ROOT / "data/mconala-ja-test.json").read_text())
    for name, prompt_file, inputs in (
            ("temporal", "data/temporal-pe-prompt.txt", [r["sentence"] for r in temporal]),
            ("mconala", "data/mconala-pe-prompt.txt",
             [r.get("rewritten_intent") or r["intent"] for r in mconala]
             + [r["intent"] for r in mconala])):
        prompt = (ROOT / prompt_file).read_text().strip()
        demo_inputs = re.findall(r"Input: (.*?)\nOutput:", prompt)
        manifest["other"][name] = {
            "prompt_source": prompt_file, "n_test": len(temporal if name == "temporal" else mconala),
            "prompt_sha256": write(OUT / f"{name}-prompt.txt", prompt),
            "exclude_sha256": write(OUT / f"{name}-exclude.json",
                                    [{"input": x} for x in dict.fromkeys(inputs + demo_inputs) if x]),
        }
    write(OUT / "manifest.json", manifest)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
