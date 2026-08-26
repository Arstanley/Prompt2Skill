"""Score baseline-system predictions with OUR task metrics.

Takes a task name and a predictions file (jsonl with {id, pred} or csv
with id,pred columns) and scores against the same cached gold test sets
the Prompt2Skill evals use — identical metric code paths.

Usage: score_preds.py <task> <predictions_file> <label> [--out runs/baseline-evals]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_preds(path: Path) -> dict[str, str]:
    preds = {}
    if path.suffix == ".csv":
        for r in csv.DictReader(open(path)):
            preds[str(r["id"])] = str(r.get("pred", ""))
    else:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            preds[str(r["id"])] = str(r.get("pred", ""))
    return preds


def norm_txt(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mconala", "ecom", "entail",
                                     "temporal", "squad"])
    ap.add_argument("predictions")
    ap.add_argument("label")
    ap.add_argument("--out", default="runs/baseline-evals")
    args = ap.parse_args()
    preds = load_preds(Path(args.predictions))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "task": args.task}

    if args.task in ("mconala", "temporal"):
        gold_file = {"mconala": "data/mconala-ja-test.json",
                     "temporal": "data/temporal-test.json"}[args.task]
        gkey = {"mconala": "snippet", "temporal": "target"}[args.task]
        rows = json.loads((ROOT / gold_file).read_text())
        hyp = [preds.get(str(r["id"]), "") for r in rows]
        ref = [[str(r[gkey]) for r in rows]]
        import sacrebleu
        chrf = sacrebleu.CHRF(word_order=2).corpus_score(hyp, ref).score
        em = sum(norm_txt(h) == norm_txt(g)
                 for h, g in zip(hyp, ref[0])) / len(rows)
        summary.update({"chrf_pp": round(chrf, 2), "em": round(em, 4),
                        "n": len(rows)})
    elif args.task == "ecom":
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from test_eval_ecom import match_label
        rows = json.loads((ROOT / "data/ecom-test.json").read_text())
        acc = sum(match_label(r["label"], preds.get(str(r["id"]), ""))
                  for r in rows) / len(rows)
        summary.update({"test_pass_rate": round(acc, 4), "n": len(rows)})
    elif args.task == "entail":
        rows = json.loads((ROOT / "data/te-test.json").read_text())
        names = {"entailment": 0, "neutral": 1, "contradiction": 2}
        ok = 0
        for r in rows:
            p = norm_txt(preds.get(str(r["id"]), ""))
            got = None
            m = re.search(r"[012]", p)
            stems = (("entail", 0), ("neutral", 1), ("contradict", 2))
            if any(k in p for k, _ in stems):
                got = next(v for k, v in stems if k in p)
            elif m:
                got = int(m.group(0))
            ok += got == r["label"]
        summary.update({"test_pass_rate": round(ok / len(rows), 4),
                        "n": len(rows)})
    elif args.task == "squad":
        rows = json.loads((ROOT / "data/squad-test.json").read_text())[:1000]
        def sq_norm(s):
            s = str(s).lower()
            s = re.sub(r"\b(a|an|the)\b", " ", s)
            s = re.sub(r"[^a-z0-9 ]", " ", s)
            return " ".join(s.split())
        em = sum(any(sq_norm(g) == sq_norm(preds.get(str(r["id"]), ""))
                     for g in r["answers"]) for r in rows) / len(rows)
        summary.update({"em": round(em, 4), "n": len(rows)})

    (out / f"{args.label}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
