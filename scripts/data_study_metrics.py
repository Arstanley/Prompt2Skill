"""D3: intermediate data-quality metrics for every data-study pool, and how well
they predict the final test gain.

  embed    (serving venv: torch+transformers, CPU) sentence embeddings of pool and
           target inputs -> /mnt/localssd/data-study-20261112/emb/
  judge    blinded GPT-5.5 ratings per pool: task relevance, difficulty alignment
           with the request, and per-item reference-answer correctness
  analyze  metrics table + Spearman correlations with test gain -> paper/data_study_metrics.md

Acquisition-time metrics use only the request and the pool. Oracle metrics use
target test INPUTS (never labels) and are analysis-only: a deployed system has none.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/data-study-20261112"
EMB = Path("/mnt/localssd/data-study-20261112/emb")
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
N_EMB, N_JUDGE_CALLS, N_PER_CALL = 300, 3, 10


def read(p):
    return json.loads(Path(p).read_text())


def pools():
    out = {}
    for split in sorted(OUT.glob("pools/*/*/s*/split.json")):
        job = "/".join(split.parts[-4:-1])
        s = read(split)
        items = s["train"] + [x for b in s["acceptance"] for x in b] + s["validation"]
        out[job] = items
    return out


def target_inputs(task):
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    import data_study as ds
    return [t["input"] for t in ds.target_inputs(task, ds.load_cfg())]


# ------------------------------------------------------------------- embed
def embed():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(32)
    tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    model = AutoModel.from_pretrained(EMB_MODEL).eval()
    EMB.mkdir(parents=True, exist_ok=True)

    def enc(texts):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
                h = model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
                vecs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
        return np.concatenate(vecs)

    for task in ("aime", "drop", "squad"):
        path = EMB / f"target-{task}.npy"
        if not path.exists():
            np.save(path, enc(target_inputs(task)))
    for job, items in pools().items():
        path = EMB / (job.replace("/", "__") + ".npy")
        if path.exists():
            continue
        sample = random.Random(job).sample(items, min(N_EMB, len(items)))
        np.save(path, enc([x["input"] for x in sample]))
        print("embedded", job, flush=True)


# ------------------------------------------------------------------- judge
JUDGE = """A user asked for a model with this request:
"{prompt}"

An automatic system collected the practice items below (input and reference answer) to optimize that model. Rate the collection:
- relevance (1-5): do these items exercise the same skill the request describes (ignore difficulty)? 5 = same task.
- difficulty_alignment (1-5): 1 = far easier than the request implies, 3 = matched, 5 = far harder.
- for each item, is the reference answer correct for its input? "correct", "incorrect" or "uncertain". Check carefully.

{items}

Reply with JSON only: {{"relevance": <1-5>, "difficulty_alignment": <1-5>, "labels": ["correct"|"incorrect"|"uncertain", ...], "reason": "<one sentence>"}}"""


def clip(t, n=1800):
    return t if len(t) <= n else t[:n - 400] + " [...] " + t[-400:]


def judge():
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    import data_study as ds
    from prompt2skill.agents.tools import _rightmost_json
    cfg = ds.load_cfg()
    ds.enabled(cfg)
    session = ds.Session(cfg)
    path = OUT / "metrics" / "judge.json"
    res = read(path) if path.exists() else {}
    for job, items in pools().items():
        if job in res and len(res[job]) >= N_JUDGE_CALLS:
            continue
        task = job.split("/")[0]
        rng = random.Random("judge/" + job)
        calls = []
        for c in range(N_JUDGE_CALLS):
            sample = rng.sample(items, N_PER_CALL)
            shown = "\n\n".join(f"ITEM {i + 1}\nInput: {clip(x['input'])}\nReference answer: {x['answers'][0]}"
                                for i, x in enumerate(sample))
            out = session.chat([{"role": "user", "content": JUDGE.format(prompt=cfg["tasks"][task]["prompt"], items=shown)}],
                               author=True, max_tokens=16000, key=f"judge/{job}/{c}")
            parsed = _rightmost_json(out) or {}
            calls.append({"ids": [x["id"] for x in sample], **{k: parsed.get(k) for k in ("relevance", "difficulty_alignment", "labels", "reason")}})
        res[job] = calls
        ds.write(path, res)
        print("judged", job, [c["relevance"] for c in calls], [c["difficulty_alignment"] for c in calls], flush=True)


# ----------------------------------------------------------------- analyze
def analyze():
    import numpy as np
    from scipy.stats import spearmanr
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    import data_study as ds
    cfg = ds.load_cfg()
    jud = read(OUT / "metrics" / "judge.json") if (OUT / "metrics" / "judge.json").exists() else {}
    tests = {}
    for p in OUT.glob("test/*/*.json"):
        r = read(p)
        tests[(r["task"], p.stem)] = r["em"]
    rows = []
    for job in pools():
        task, arm, seed = job.split("/")
        sk = OUT / "skills" / (job + ".json")
        if not sk.exists():
            continue
        rec = read(sk)
        contract = tests.get((task, ds.skill_key(cfg["tasks"][task]["contract"])))
        seed_skill = read(OUT / "skills" / task / "gpt55_one_shot.json")["skill"]
        t_seed = tests.get((task, ds.skill_key(seed_skill)))
        t_sel = tests.get((task, ds.skill_key(rec["skill"])))
        t_last = tests.get((task, ds.skill_key(rec["last_checkpoint"])))
        if None in (contract, t_sel, t_last, t_seed):
            continue
        man = read(OUT / "pools" / job / "manifest.json")
        row = {"job": job, "task": task, "arm": arm, "study": next(a["study"] for a in cfg["arms"] if a["arm"] == arm) if any(a["arm"] == arm for a in cfg["arms"]) else "D2",
               "gain_selected": 100 * (t_sel - contract), "gain_last": 100 * (t_last - contract),
               "gain_last_vs_seed": 100 * (t_last - t_seed),
               "n_sources": len(man["per_source"]), "accepted_edits": len(rec["choices"]) - 2,
               "seed_pool_pass": rec["selection_scores"][1],
               "headroom": 1 - rec["selection_scores"][1],
               "pool_val_gain": 100 * (max(rec["selection_scores"]) - rec["selection_scores"][1]),
               "difficulty_gap_oracle": abs(rec["selection_scores"][1] - t_seed)}
        calls = jud.get(job, [])
        rel = [c["relevance"] for c in calls if isinstance(c.get("relevance"), (int, float))]
        dif = [c["difficulty_alignment"] for c in calls if isinstance(c.get("difficulty_alignment"), (int, float))]
        labels = [l for c in calls for l in (c.get("labels") or [])]
        row["llm_relevance"] = float(np.mean(rel)) if rel else None
        row["llm_difficulty"] = float(np.mean(dif)) if dif else None
        row["llm_difficulty_misalign"] = abs(row["llm_difficulty"] - 3) if dif else None
        row["label_incorrect_rate"] = (sum(l == "incorrect" for l in labels) / len(labels)) if labels else None
        ep, et = EMB / (job.replace("/", "__") + ".npy"), EMB / f"target-{task}.npy"
        if ep.exists() and et.exists():
            P, T = np.load(ep), np.load(et)
            sim = P @ T.T
            row["emb_centroid_cos_oracle"] = float(P.mean(0) @ T.mean(0) / (np.linalg.norm(P.mean(0)) * np.linalg.norm(T.mean(0))))
            row["emb_target_coverage_oracle"] = float(sim.max(0).mean())
            pp = P @ P.T
            row["emb_diversity"] = float(1 - (pp.sum() - len(P)) / (len(P) * (len(P) - 1)))
        rows.append(row)
    metrics = ["headroom", "llm_relevance", "llm_difficulty", "llm_difficulty_misalign", "label_incorrect_rate",
               "emb_diversity", "n_sources", "emb_centroid_cos_oracle", "emb_target_coverage_oracle", "difficulty_gap_oracle"]
    lines = ["# D3: intermediate data-quality metrics", "",
             "One row per optimization run (pool). Gains are test percentage points over the format-only Direct prompt. "
             "`*_oracle` metrics use target test inputs (never labels) and are analysis-only.", "",
             "| Pool | " + " | ".join(["gain sel", "gain last", *metrics]) + " |", "|" + "---|" * (len(metrics) + 3)]

    def f(v):
        return "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    for r in sorted(rows, key=lambda r: r["job"]):
        lines.append(f"| {r['job']} | {r['gain_selected']:.1f} | {r['gain_last']:.1f} | " + " | ".join(f(r.get(m)) for m in metrics) + " |")
    lines += ["", "Spearman rank correlation with test gain of the last accepted checkpoint (rho, n). Within-target groups.", "",
              "| Metric | " + " | ".join(sorted({r['task'] for r in rows})) + " |", "|---|" + "---|" * len({r['task'] for r in rows})]
    for m in metrics:
        cells = []
        for task in sorted({r["task"] for r in rows}):
            pts = [(r[m], r["gain_last"]) for r in rows if r["task"] == task and r.get(m) is not None]
            if len(pts) >= 4 and len({p[0] for p in pts}) > 1:
                rho = spearmanr([p[0] for p in pts], [p[1] for p in pts]).statistic
                cells.append(f"{rho:+.2f} (n={len(pts)})")
            else:
                cells.append("—")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (OUT / "metrics").mkdir(exist_ok=True)
    (OUT / "metrics" / "rows.json").write_text(json.dumps(rows, indent=1))
    (ROOT / "paper/data_study_metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["embed", "judge", "analyze"])
    {"embed": embed, "judge": judge, "analyze": analyze}[ap.parse_args().command]()
