"""Data-acquisition study: the P2S optimizer is fixed, only the acquired data changes.

Addresses reviewer concerns on what data P2S acquires: difficulty mismatch
(D1: easy math -> AIME, easy extractive RC -> DROP), dataset diversity versus
per-dataset quantity at a fixed budget (D2: SQuAD target, ten MRQA sources),
and intermediate data-quality metrics (D3, see data_study_metrics.py).

Commands:
  prepare   screened per-source candidates + GPT-5.5 one-shot seed skills
  serve     start the Qwen3-32B solver and wait until it is ready
  worker    run queued optimizations; several workers may run in parallel
  test      terminal test evaluation (refuses until all optimizations are frozen)
  report    write runs/data-study-20261112/REPORT.md
  launch    serve + prepare + workers + test + report, then stop the solver

Test labels are read only by `test`, after every optimization in the phase is
frozen. Pools are screened against target inputs only.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
import glob
import itertools
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
# An installed site-packages `scripts` package shadows the repo's scripts/ namespace.
_pkg = type(sys)("scripts")
_pkg.__path__ = [str(ROOT / "scripts")]
sys.modules["scripts"] = _pkg
from prompt2skill.ablation import (OverlapIndex, best_candidate, canonical_item,  # noqa: E402
                                   digest, gate, split_pool)
from audit_proxy_sources import TextIndex  # noqa: E402
from test_eval_squad import extract_answer as span_extract, squad_norm, token_f1  # noqa: E402
from test_eval_math import extract_answer as math_extract, math_match  # noqa: E402

CFG_PATH = ROOT / "configs/data_study.json"
OUT = ROOT / "runs/data-study-20261112"
LOCAL = Path("/mnt/localssd/data-study-20261112")
HF = LOCAL / "hf"
PHASE = os.environ.get("DATA_STUDY_PHASE", "main")


# ---------------------------------------------------------------- utilities
def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)


def freeze(path, obj):
    if Path(path).exists():
        if read(path) != json.loads(json.dumps(obj, ensure_ascii=False)):
            raise RuntimeError(f"Frozen artifact changed: {path}")
    else:
        write(path, obj)


def load_cfg():
    cfg = read(CFG_PATH)
    pairs = cfg["d2_pairs"]
    sources = sorted({s for a in cfg["arms"] if a["study"] == "D2"
                      for s in a["mix"] if len(a["mix"]) == 1})
    combos = list(itertools.combinations(sources, 2))
    for a, b in random.Random(pairs["seed"]).sample(combos, pairs["count"]):
        cfg["arms"].append({"study": "D2", "task": "squad",
                            "arm": f"pair_{a.split(':')[1]}+{b.split(':')[1]}",
                            "mix": {a: pairs["per_source"], b: pairs["per_source"]},
                            "seeds": [0]})
    return cfg


def enabled(cfg):
    stop = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if stop.exists() and cfg["scope"] not in read(stop).get("allowed_campaigns", []):
        raise RuntimeError("data-study scope is not enabled in EXPERIMENTS_STOPPED.json")
    if (OUT / "STOP").exists():
        raise RuntimeError("STOP file present")


def status(stage, **details):
    write(OUT / "status" / f"{os.getpid()}.json", {"stage": stage, "at": time.time(), **details})
    print(json.dumps({"stage": stage, **details}), flush=True)


def jobs(cfg, phase=None):
    out = []
    for arm in cfg["arms"]:
        if arm.get("phase", "main") != (phase or PHASE):
            continue
        for seed in arm["seeds"]:
            out.append(dict(arm, seed=seed, job=f"{arm['task']}/{arm['arm']}/s{seed}"))
    return out


# ------------------------------------------------------------ data sources
def _pq(pattern, columns=None):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(HF / pattern)))
    if not files:
        raise FileNotFoundError(pattern)
    return pq.read_table(files, columns=columns).to_pylist()


def _int_answer(text):
    s = re.sub(r"[\s$,]|\\!|\\,", "", str(text))
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    return s if re.fullmatch(r"-?\d+", s) else None


def _boxed(sol):
    i = sol.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + 7, 1, []
    while j < len(sol) and depth:
        c = sol[j]
        depth += (c == "{") - (c == "}")
        if depth:
            out.append(c)
        j += 1
    return "".join(out)


def _mrqa_ctx(ctx):
    ctx = re.sub(r"\[(PAR|DOC|TLE|SEP)\]", "\n", ctx)
    return re.sub(r"\n\s*\n+", "\n\n", ctx).strip()


def raw_source(name):
    """Rows as {question, context, answers, source_id}. Revisions: HF/manifest*.json."""
    rows = []
    if name == "gsm8k":
        for split in ("train", "test"):
            for i, r in enumerate(_pq(f"openai__gsm8k/main/{split}-*.parquet")):
                a = _int_answer(r["answer"].split("####")[-1])
                if a is not None:
                    rows.append({"question": r["question"], "context": "", "answers": [a],
                                 "source_id": f"{split}-{i}"})
    elif name in ("math_l12", "math_l5", "comp_math"):
        pattern = ("EleutherAI__hendrycks_math/*/*.parquet" if name != "comp_math"
                   else "SuperSecureHuman__competition_math_hf_dataset/data/*.parquet")
        levels = {"math_l12": {"Level 1", "Level 2"}, "math_l5": {"Level 5"}}.get(name)
        for i, r in enumerate(_pq(pattern)):
            if levels and r["level"] not in levels:
                continue
            a = _int_answer(_boxed(r["solution"]) or "")
            if a is not None:
                rows.append({"question": r["problem"], "context": "", "answers": [a],
                             "source_id": f"{r['type']}-{i}", "level": r["level"]})
    elif name == "omi2":
        seen = set()
        for i, r in enumerate(_pq("nvidia__OpenMathInstruct-2/data/train-00000-*.parquet",
                                  ["problem", "expected_answer", "problem_source"])):
            a = _int_answer(r["expected_answer"])
            if a is None or r["problem"] in seen:
                continue
            seen.add(r["problem"])
            rows.append({"question": r["problem"], "context": "", "answers": [a],
                         "source_id": f"shard0-{i}", "origin": r["problem_source"]})
    elif name == "olympiad":
        cols = ["problem", "answer", "question_type", "source", "synthetic",
                "problem_is_valid", "solution_is_valid"]
        for i, r in enumerate(_pq("AI-MO__NuminaMath-1.5/data/*.parquet", cols)):
            a = _int_answer(r["answer"])
            if (r["source"] in ("olympiads", "cn_contest") and a is not None
                    and r["question_type"] == "math-word-problem" and not r["synthetic"]
                    and r["problem_is_valid"] == "Yes" and r["solution_is_valid"] == "Yes"):
                rows.append({"question": r["problem"], "context": "", "answers": [a],
                             "source_id": f"{r['source']}-{i}"})
    elif name == "squad_train":
        for r in _pq("rajpurkar__squad/plain_text/train-*.parquet"):
            rows.append({"question": r["question"], "context": r["context"],
                         "answers": list(r["answers"]["text"]), "source_id": r["id"]})
    elif name == "sciq":
        for i, r in enumerate(_pq("allenai__sciq/data/train-*.parquet")):
            if r["support"].strip():
                rows.append({"question": r["question"], "context": r["support"],
                             "answers": [r["correct_answer"]], "source_id": f"train-{i}"})
    elif name == "drop_train":
        for r in _pq("ucinlp__drop/data/train-*.parquet"):
            spans = [s for s in r["answers_spans"]["spans"] if s.strip()]
            if spans:
                golds = list(dict.fromkeys(spans + ([" ".join(spans)] if len(spans) > 1 else [])))
                rows.append({"question": r["question"], "context": r["passage"],
                             "answers": golds, "source_id": r["query_id"]})
    elif name.startswith("mrqa:"):
        subset = name.split(":", 1)[1]
        for split in ("validation", "test"):
            for r in _pq(f"mrqa-workshop__mrqa/plain_text/{split}-*.parquet"):
                if r["subset"] == subset:
                    rows.append({"question": r["question"], "context": _mrqa_ctx(r["context"]),
                                 "answers": list(r["answers"]), "source_id": r["qid"]})
    else:
        raise KeyError(name)
    return rows


def render(task, question, context):
    if task == "aime":
        return question
    return f"Passage:\n{context}\n\nQuestion: {question}"


def target_inputs(task, cfg):
    """Label-free target inputs, used only for exclusion screening."""
    rows = read(ROOT / cfg["tasks"][task]["test_file"])
    out = []
    for r in rows:
        q = r.get("problem") or r.get("question")
        ctx = r.get("context", r.get("passage", "")) if task != "aime" else ""
        out.append({"question": q, "context": ctx, "input": render(task, q, ctx)})
    return out


def test_items(task, cfg):
    rows = read(ROOT / cfg["tasks"][task]["test_file"])
    items = []
    for r in rows:
        q = r.get("problem") or r.get("question")
        ctx = r.get("context", r.get("passage", "")) if task != "aime" else ""
        golds = r.get("answers", r.get("answer"))
        if isinstance(golds, str) and golds[:1] == "[":
            golds = ast.literal_eval(golds)
        if isinstance(golds, dict):
            golds = golds.get("text", [])
        golds = [golds] if isinstance(golds, str) else list(golds)
        item = canonical_item(render(task, q, ctx), golds, question=q, context=ctx)
        item["id"] = str(r["id"])
        items.append(item)
    assert len(items) == cfg["tasks"][task]["test_n"], (task, len(items))
    return items


def within_dup(index, item):
    """Within-pool dedup. RC sources ask several questions per passage, so passages
    may repeat; only the exact (passage, question) input is deduplicated. Inputs
    without passages use question near-duplicate screening."""
    if item.get("context"):
        return item["id"] in index.setdefault("ids", set())
    return index.setdefault("q", OverlapIndex()).overlaps(item)


def within_add(index, item):
    if item.get("context"):
        index.setdefault("ids", set()).add(item["id"])
    else:
        index.setdefault("q", OverlapIndex()).add(item)


def screened(task, source, cfg):
    """Deterministically shuffled, target-screened candidates for one source."""
    path = OUT / "data" / task / "sources" / (source.replace(":", "__") + ".json")
    if path.exists():
        return read(path)["items"]
    targets = target_inputs(task, cfg)
    strict, tindex = TextIndex(targets), OverlapIndex(targets)
    rows = raw_source(source)
    order = list(range(len(rows)))
    random.Random(8147).shuffle(order)
    within = {}
    items, excluded = [], {}
    cap = cfg.get("candidate_cap_overrides", {}).get(source, cfg["candidate_cap"])
    for off in order:
        r = rows[off]
        reason = None
        if not str(r["question"]).strip() or not r["answers"] or (task != "aime" and not r["context"].strip()):
            reason = "missing_input_or_reference"
        elif task == "squad" and not any(squad_norm(a) in squad_norm(r["context"]) for a in r["answers"]):
            reason = "reference_not_in_passage"
        item = None
        if not reason:
            item = canonical_item(render(task, r["question"], r["context"]), r["answers"],
                                  question=r["question"], context=r["context"],
                                  source=source, source_id=str(r["source_id"]))
            if strict.check(item) or tindex.overlaps(item):
                reason = "target_input_overlap"
            elif within_dup(within, item):
                reason = "within_source_overlap"
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        within_add(within, item)
        items.append(item)
        if len(items) >= cap:
            break
    manifests = {}
    for m in ("manifest.json", "manifest2.json"):
        if (HF / m).exists():
            manifests.update({k: v["revision"] for k, v in read(HF / m).items()})
    write(path, {"source": source, "task": task, "raw_rows": len(rows), "examined": len(items) + sum(excluded.values()),
                 "excluded": excluded, "revisions": manifests, "items": items,
                 "screen": "audit_proxy_sources.TextIndex + ablation.OverlapIndex against target inputs only (questions and 25-token passage spans); within-source dedup of exact passage+question inputs (RC) or near-duplicate questions (math)"})
    return items


# ------------------------------------------------------------- model access
class Cache:
    def __init__(self, path):
        self.path = path
        self.local = threading.local()
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, timeout=120)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE IF NOT EXISTS calls (h TEXT PRIMARY KEY, rec TEXT)")
        con.commit()
        con.close()

    def con(self):
        if not hasattr(self.local, "con"):
            self.local.con = sqlite3.connect(self.path, timeout=120)
        return self.local.con

    def get(self, h):
        row = self.con().execute("SELECT rec FROM calls WHERE h=?", (h,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, h, rec):
        for attempt in range(20):
            try:
                with self.con() as c:
                    c.execute("INSERT OR REPLACE INTO calls VALUES (?,?)", (h, json.dumps(rec, ensure_ascii=False)))
                return
            except sqlite3.OperationalError:
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError("cache write failed")


class BudgetPause(RuntimeError):
    pass


class Session:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.cache = Cache(LOCAL / "calls.sqlite")
        self.local = OpenAI(base_url=cfg["solver_url"], api_key="EMPTY", timeout=1800, max_retries=0)
        self.author = None
        if os.environ.get("P2S_AGENT_BASE_URL"):
            self.author = OpenAI(base_url=os.environ["P2S_AGENT_BASE_URL"],
                                 api_key=os.environ["P2S_AGENT_API_KEY"], timeout=600, max_retries=0)
        self.guard_lock = threading.Lock()
        self.last_guard = 0.0

    def ceiling(self):
        path = OUT / "budget-contract.json"
        if not path.exists():
            from proxy_budget_guard import proxy_reader
            start = proxy_reader()()
            freeze(path, {"start_spend_usd": start, "campaign_allowance_usd": self.cfg["campaign_allowance_usd"],
                          "account_ceiling_usd": self.cfg["account_ceiling_usd"],
                          "effective_ceiling_usd": min(self.cfg["account_ceiling_usd"],
                                                       start + self.cfg["campaign_allowance_usd"]),
                          "at": time.time()})
        return read(path)["effective_ceiling_usd"]

    def guard(self):
        enabled(self.cfg)
        with self.guard_lock:
            if time.time() - self.last_guard < 30:
                return
            from proxy_budget_guard import proxy_reader
            try:
                spend = proxy_reader()()
            except Exception:
                raise BudgetPause("Budget lookup failed; paid calls paused") from None
            ceiling = self.ceiling()
            write(OUT / "spend-check.json", {"spend_usd": spend, "ceiling_usd": ceiling, "at": time.time()})
            if spend >= ceiling - 5:
                raise BudgetPause(f"Spend {spend:.2f} reached campaign ceiling {ceiling:.2f}")
            self.last_guard = time.time()

    def chat(self, messages, *, author=False, max_tokens=600, key=""):
        request = {"model": self.cfg["author_model"] if author else self.cfg["solver_model"],
                   "messages": messages, "max_tokens": max_tokens, "key": key}
        h = digest(request)
        hit = self.cache.get(h)
        if hit is not None:
            return hit["response"]
        import proxy_rate
        for attempt in range(12 if author else 6):
            enabled(self.cfg)
            try:
                if author:
                    self.guard()
                    proxy_rate.acquire()
                    r = self.author.chat.completions.create(model=request["model"], messages=messages,
                                                            max_completion_tokens=max_tokens)
                else:
                    r = self.local.chat.completions.create(
                        model=request["model"], messages=messages, max_tokens=max_tokens,
                        temperature=0, seed=0,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                text = r.choices[0].message.content or ""
                self.cache.put(h, {"request": request, "response": text, "finish": r.choices[0].finish_reason,
                                   "usage": r.usage.model_dump() if r.usage else {}, "at": time.time()})
                return text
            except BudgetPause:
                raise
            except Exception as exc:
                msg = str(exc)[:200]
                if not author and "maximum context length" in msg:
                    self.cache.put(h, {"request": request, "response": "", "finish": "context_overflow", "at": time.time()})
                    return ""
                if attempt == (11 if author else 5):
                    raise RuntimeError(f"call failed ({type(exc).__name__}); request {h}") from None
                time.sleep(min(300, 15 * (attempt + 1)) if author else min(60, 2 ** (attempt + 1)))

    def evaluate(self, task, skill, items):
        # One cache entry per (skill, item): identical rollouts are shared across jobs and splits.
        mt = self.cfg["tasks"][task]["max_tokens"]
        key = f"ev/{task}/{skill_key(skill)}"

        def one(item):
            resp = self.chat([{"role": "system", "content": skill}, {"role": "user", "content": item["input"]}],
                             max_tokens=mt, key=key + "/" + item["id"])
            if task == "aime":
                pred = math_extract(resp)
                ok = math_match(item["answers"][0], pred)
                f1 = float(ok)
            else:
                pred = span_extract(resp)
                ok = any(squad_norm(g) == squad_norm(pred) for g in item["answers"])
                f1 = max(token_f1(g, pred) for g in item["answers"])
            return {"id": item["id"], "ok": bool(ok), "f1": f1, "prediction": pred[:300]}
        with ThreadPoolExecutor(self.cfg["concurrency"]) as ex:
            return list(ex.map(one, items))


def skill_key(skill):
    return digest(skill)[:16]


def clip(text, head=4500, tail=1500):
    """Bound reflection evidence while keeping the question at the end of RC inputs."""
    return text if len(text) <= head + tail else text[:head] + " [...] " + text[-tail:]


# ------------------------------------------------------------------ prepare
def normalize_skill(text):
    """Remove a single outer author-response envelope (<answer> tags or code fence) and HTML escaping."""
    import html
    t = html.unescape(text.strip())
    m = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", t, flags=re.S)
    if m and "<answer>" in m.group(1):
        t = m.group(1)
    t = re.sub(r"^```[a-zA-Z]*\n(.*)\n```$", r"\1", t, flags=re.S)
    return t.strip()


def seed_skill(session, task, cfg):
    path = OUT / "skills" / task / "gpt55_one_shot.json"
    if path.exists():
        return read(path)["skill"]
    tc = cfg["tasks"][task]
    prompt = cfg["one_shot_prompt"] + "\nTask: " + tc["prompt"] + "\nInput/output contract: " + tc["contract"]
    skill = session.chat([{"role": "user", "content": prompt}], author=True, max_tokens=8000,
                         key="seed/" + task).strip()
    skill = normalize_skill(skill)
    if len(skill) < 40:
        raise RuntimeError("Empty or malformed one-shot seed")
    freeze(path, {"skill": skill, "author": cfg["author_model"], "data_access": "task and output contract only"})
    return skill


def prepare(cfg):
    enabled(cfg)
    needed = sorted({(j["task"], s) for j in jobs(cfg) for s in j["mix"]})
    for task, source in needed:
        status("screen_source", task=task, source=source)
        n = len(screened(task, source, cfg))
        print(f"{task} {source}: {n} screened candidates", flush=True)
    session = Session(cfg)
    for task in sorted({j["task"] for j in jobs(cfg)}):
        seed_skill(session, task, cfg)
    freeze(OUT / "config.frozen.json", cfg)


# -------------------------------------------------------------------- pools
def build_pool(session, job, cfg):
    folder = OUT / "pools" / job["job"]
    path = folder / "split.json"
    if path.exists():
        return read(path)
    if (folder / "infeasible.json").exists():
        return None
    task, seed = job["task"], job["seed"]
    within, items, per_source, hard_stats = {}, [], {}, {}
    seed_text = seed_skill(session, task, cfg)
    for source, n in sorted(job["mix"].items()):
        cands = list(screened(task, source, cfg))
        random.Random(f"{source}/{seed}").shuffle(cands)
        if job.get("hard"):
            # Keep only items the shared seed skill fails (closedloop_auto difficulty_filter).
            kept, examined = [], 0
            for start in range(0, len(cands), 500):
                chunk = cands[start:start + 500]
                preds = session.evaluate(task, seed_text, chunk)
                examined += len(chunk)
                kept += [c for c, p in zip(chunk, preds) if not p["ok"]]
                if len(kept) >= n * 1.1:
                    break
            hard_stats[source] = {"examined": examined, "seed_failed": len(kept),
                                  "seed_pass_rate": round(1 - len(kept) / max(1, examined), 4)}
            cands = kept
        taken = 0
        for c in cands:
            if taken >= n:
                break
            if within_dup(within, c):
                continue
            within_add(within, c)
            items.append(c)
            taken += 1
        per_source[source] = taken
    if len(items) < cfg["pool_size"]:
        write(folder / "infeasible.json", {"job": job["job"], "available": len(items), "needed": cfg["pool_size"],
                                           "per_source": per_source, "hard": hard_stats})
        return None
    split = split_pool(items, cfg, seed)
    freeze(path, split)
    freeze(folder / "manifest.json", {"job": job["job"], "mix": job["mix"], "per_source": per_source,
                                      "hard": hard_stats, "split_sha256": digest(split)})
    return split


# ------------------------------------------------------------- optimization
def slim(preds):
    return [{"id": p["id"], "ok": p["ok"], "f1": round(p["f1"], 4), "prediction": p["prediction"][:120]} for p in preds]


def select(session, job, choices, split, cfg):
    path = OUT / "skills" / (job["job"] + ".json")
    if path.exists():
        return read(path)
    choices = list(dict.fromkeys(choices))
    with ThreadPoolExecutor(len(choices)) as ex:
        all_preds = list(ex.map(lambda sk: session.evaluate(job["task"], sk, split["validation"]), choices))
    values = [sum(p["ok"] for p in preds) / len(preds) for preds in all_preds]
    winner = max(range(len(values)), key=values.__getitem__)
    record = {"job": job["job"], "skill": choices[winner], "choices": choices, "selection_scores": values,
              "selected_index": winner, "last_checkpoint": choices[-1],
              "labels": ["contract", "seed"] + [f"accepted{i}" for i in range(1, len(choices) - 1)]}
    freeze(path, record)
    return record


def p2s(session, job, split, cfg):
    if (OUT / "skills" / (job["job"] + ".json")).exists():
        return
    task, seed = job["task"], job["seed"]
    tc = cfg["tasks"][task]
    skill = seed_skill(session, task, cfg)
    checkpoints = [skill]
    for rnd in range(cfg["rounds"]):
        status("p2s", job=job["job"], round=rnd)
        path = OUT / "optimization" / job["job"] / f"round-{rnd}.json"
        train = split["train"][:cfg["initial_train"] + rnd * cfg["grow_train"]]
        batch = split["acceptance"][rnd]
        if path.exists():
            record = read(path)
            assert record["incumbent"] == skill
        else:
            prefix = f"opt/{job['job']}/{rnd}"
            scores = session.evaluate(task, skill, train)
            failures = [dict(it, got=p["prediction"]) for it, p in zip(train, scores) if not p["ok"]]
            def propose(k):
                shown = list(failures)
                random.Random(seed * 100000 + rnd * 100 + k).shuffle(shown)
                evidence = "\n".join(f"- input: {clip(f['input'])!r}\n  correct: {f['answers'][0]!r}; model said: {f['got']!r}"
                                     for f in shown[:8])
                prompt = cfg["reflect_prompt"].format(prompt=tc["prompt"], input_desc=tc["contract"], skill=skill,
                                                      score=sum(p["ok"] for p in scores) / len(scores), failures=evidence)
                for attempt in range(3):
                    cand = session.chat([{"role": "user", "content": prompt}], author=True, max_tokens=8000,
                                        key=prefix + f"/proposal{k}" + (f"/retry{attempt}" if attempt else "")).strip()
                    cand = normalize_skill(cand)
                    if len(cand) >= 40:
                        return cand
                raise RuntimeError("Malformed reflection proposal")
            # Proposals and their evaluations are independent; run them concurrently to keep GPUs busy.
            with ThreadPoolExecutor(cfg["candidates"]) as ex:
                candidates = list(ex.map(propose, range(cfg["candidates"])))
            with ThreadPoolExecutor(cfg["candidates"] + 1) as ex:
                inc_f = ex.submit(session.evaluate, task, skill, batch)
                pred_f = [ex.submit(session.evaluate, task, c, batch) for c in candidates]
                inc, preds = inc_f.result(), [f.result() for f in pred_f]
            stats = [gate([p["ok"] for p in pr], [p["ok"] for p in inc], threshold=1.0) for pr in preds]
            record = {"incumbent": skill, "candidates": candidates, "stats": stats, "chosen": best_candidate(stats),
                      "train_score": sum(p["ok"] for p in scores) / len(scores),
                      "train_ids": [x["id"] for x in train], "acceptance_ids": [x["id"] for x in batch],
                      "train_predictions": slim(scores), "incumbent_predictions": slim(inc),
                      "candidate_predictions": [slim(p) for p in preds],
                      "solver_rollouts": len(train) + (1 + len(candidates)) * len(batch)}
            freeze(path, record)
        if record["chosen"] is not None:
            skill = record["candidates"][record["chosen"]]
            checkpoints.append(skill)
    select(session, job, [tc["contract"], *checkpoints], split, cfg)


def worker(cfg, wid):
    session = Session(cfg)
    order = jobs(cfg)
    # Spread long AIME jobs across workers.
    random.Random(wid).shuffle(order)
    order.sort(key=lambda j: j["task"] != "aime")
    (OUT / "locks").mkdir(parents=True, exist_ok=True)
    while True:
        enabled(cfg)
        progressed = False
        for job in order:
            done = (OUT / "skills" / (job["job"] + ".json")).exists() or \
                   (OUT / "pools" / job["job"] / "infeasible.json").exists()
            if done:
                continue
            lock = open(OUT / "locks" / (job["job"].replace("/", "__") + ".lock"), "a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                status("job", worker=wid, job=job["job"])
                split = build_pool(session, job, cfg)
                if split is not None:
                    p2s(session, job, split, cfg)
                progressed = True
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
        remaining = [j for j in order if not (OUT / "skills" / (j["job"] + ".json")).exists()
                     and not (OUT / "pools" / j["job"] / "infeasible.json").exists()]
        if not remaining:
            return
        if not progressed:
            time.sleep(30)


# --------------------------------------------------------------------- test
def all_frozen(cfg, phase):
    return all((OUT / "skills" / (j["job"] + ".json")).exists() or
               (OUT / "pools" / j["job"] / "infeasible.json").exists() for j in jobs(cfg, phase))


def terminal(cfg, phase, shuffle=None):
    if not all_frozen(cfg, phase):
        raise RuntimeError("Optimization incomplete; refusing to load test labels")
    if not (OUT / f"optimization.{phase}.complete.json").exists():
        freeze(OUT / f"optimization.{phase}.complete.json", {"at": time.time(), "jobs": [j["job"] for j in jobs(cfg, phase)]})
    session = Session(cfg)
    by_task = {}
    for job in jobs(cfg, phase):
        path = OUT / "skills" / (job["job"] + ".json")
        if path.exists():
            rec = read(path)
            by_task.setdefault(job["task"], set()).update({rec["skill"], rec["last_checkpoint"]})
    for task in by_task:
        by_task[task].update({cfg["tasks"][task]["contract"], seed_skill(session, task, cfg)})
    order = [(task, skill) for task, skills in sorted(by_task.items()) for skill in sorted(skills)]
    if shuffle is not None:
        # Parallel test processes take skills in different orders, one lock per skill.
        random.Random(shuffle).shuffle(order)
    items_by_task = {task: test_items(task, cfg) for task in by_task}
    (OUT / "locks").mkdir(parents=True, exist_ok=True)
    for task, skill in order:
        items = items_by_task[task]
        path = OUT / "test" / task / (skill_key(skill) + ".json")
        if path.exists():
            continue
        lock = open(OUT / "locks" / f"test-{task}-{skill_key(skill)}.lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        if path.exists():
            lock.close()
            continue
        status("test", task=task, skill=skill_key(skill))
        preds = session.evaluate(task, skill, items)
        write(path, {"task": task, "skill": skill, "n": len(preds),
                     "em": sum(p["ok"] for p in preds) / len(preds),
                     "f1": sum(p["f1"] for p in preds) / len(preds), "predictions": slim(preds)})


# ------------------------------------------------------------------- report
def aggregate(cfg, task, res, metric):
    """Per-arm mean ± sample SD over seeds; for SQuAD, 1x1000 vs 2x500 vs 10x100."""
    import statistics as st

    def val(skill):
        r = res.get(skill_key(skill))
        return 100 * r["em"] if r else None
    groups = {}
    for job in jobs(cfg, None) + jobs(cfg, "gate"):
        sp = OUT / "skills" / (job["job"] + ".json")
        if job["task"] != task or not sp.exists():
            continue
        rec = read(sp)
        s, l = val(rec["skill"]), val(rec["last_checkpoint"])
        if s is None or l is None:
            continue
        key = job["arm"] if task != "squad" else ("1x1000 (single source)" if job["arm"].startswith("single_") else
                                                   "2x500 (pair)" if job["arm"].startswith("pair_") else "10x100 (all ten)")
        groups.setdefault(key, []).append((s, l, job["arm"]))
    if not groups:
        return []

    def ms(xs):
        return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"
    out = [f"### {task}: aggregate (mean ± sample SD over runs)", "",
           f"| Group | Runs | Test {metric} selected | Test {metric} last | Range (last) |", "|---|---:|---:|---:|---|"]
    for key, v in groups.items():
        lasts = [x[1] for x in v]
        out.append(f"| {key} | {len(v)} | {ms([x[0] for x in v])} | {ms(lasts)} | {min(lasts):.1f}–{max(lasts):.1f} |")
    if task == "squad" and "1x1000 (single source)" in groups:
        singles = sorted(groups["1x1000 (single source)"], key=lambda x: x[1])
        out += ["", f"Single-source worst: {singles[0][2]} ({singles[0][1]:.1f}); best: {singles[-1][2]} ({singles[-1][1]:.1f})."]
    return out + [""]


def report(cfg):
    lines = ["# Data-acquisition study (Qwen3-32B solver, GPT-5.5 reflector)", "",
             "P2S optimizer, schedule, seed skill, scorer and solver are fixed within each target; only the acquired data differs. "
             "`selected` = final skill chosen on the pool's own validation split (contract, seed, accepted checkpoints); "
             "`last` = last accepted checkpoint (no terminal selection). Pool val = selected skill's score on the pool's own validation split.", ""]
    for task in ("aime", "drop", "squad"):
        tdir = OUT / "test" / task
        if not tdir.exists():
            continue
        res = {p.stem: read(p) for p in tdir.glob("*.json")}
        seed = read(OUT / "skills" / task / "gpt55_one_shot.json")["skill"]
        contract = cfg["tasks"][task]["contract"]
        metric = "acc" if task == "aime" else "EM"

        def score(skill):
            r = res.get(skill_key(skill))
            return f"{100 * r['em']:.1f}" if r else "pending"
        lines += [f"## Target: {task}", "", f"Direct (contract) {metric}: {score(contract)}; GPT-5.5 one-shot seed: {score(seed)}", "",
                  f"| Study | Arm | Seed | Pool val (seed -> selected) | Accepted | Selected | Test {metric} selected | Test {metric} last |",
                  "|---|---|---:|---|---:|---|---:|---:|"]
        for job in jobs(cfg, None) + jobs(cfg, "gate"):
            if job["task"] != task:
                continue
            sp = OUT / "skills" / (job["job"] + ".json")
            inf = OUT / "pools" / job["job"] / "infeasible.json"
            if inf.exists():
                lines.append(f"| {job['study']} | {job['arm']} | {job['seed']} | infeasible: {read(inf)['available']} items | | | | |")
                continue
            if not sp.exists():
                continue
            rec = read(sp)
            sc = rec["selection_scores"]
            lines.append(f"| {job['study']} | {job['arm']} | {job['seed']} | {100 * sc[1]:.1f} -> {100 * sc[rec['selected_index']]:.1f} | "
                         f"{len(rec['choices']) - 2} | {rec['labels'][rec['selected_index']]} | {score(rec['skill'])} | {score(rec['last_checkpoint'])} |")
        lines.append("")
        lines += aggregate(cfg, task, res, metric)
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------- launch
def serve(cfg):
    cmd = [cfg["serving_python"], "-m", "vllm.entrypoints.cli.main", "serve", cfg["solver_model"],
           "--revision", cfg["solver_revision"], "--served-model-name", cfg["solver_model"],
           "--host", "127.0.0.1", "--port", cfg["solver_url"].rsplit(":", 1)[1].split("/")[0],
           "--dtype", "bfloat16", "--tensor-parallel-size", str(cfg["tensor_parallel_size"]),
           "--data-parallel-size", str(cfg["data_parallel_size"]), "--data-parallel-backend", "mp",
           "--max-model-len", str(cfg["max_model_len"]), "--gpu-memory-utilization", "0.9",
           "--max-num-seqs", "128", "--enable-prefix-caching", "--generation-config", "vllm",
           "--disable-log-stats"]
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    log = open(OUT / "solver.log", "a")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(OUT / "server-process.json", {"pid": proc.pid, "command": cmd, "at": time.time()})
    import urllib.request
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"solver exited during startup: {proc.returncode}")
        try:
            with urllib.request.urlopen(cfg["solver_url"] + "/models", timeout=5) as r:
                if cfg["solver_model"] in r.read().decode():
                    status("solver_ready", pid=proc.pid)
                    return proc
        except Exception:
            pass
        time.sleep(15)
    proc.terminate()
    raise RuntimeError("solver startup timeout")


def launch(cfg, n_workers, no_serve=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUT / "launcher.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    enabled(cfg)
    prepare_needed = not (OUT / "config.frozen.json").exists()
    # --no-serve reuses the already running solver recorded in server-process.json.
    server = None if no_serve else serve(cfg)
    server_pid = read(OUT / "server-process.json")["pid"] if no_serve else server.pid
    try:
        if prepare_needed:
            prepare(cfg)
        procs = [subprocess.Popen([sys.executable, __file__, "worker", "--id", str(i)],
                                  stdout=open(OUT / f"worker-{i}.log", "a"), stderr=subprocess.STDOUT,
                                  env={**os.environ, "DATA_STUDY_PHASE": PHASE})
                 for i in range(n_workers)]
        write(OUT / "workers.json", {"pids": [p.pid for p in procs], "phase": PHASE, "at": time.time()})
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f"worker failures: {codes}")
        terminal(cfg, PHASE)
        report(cfg)
        status("complete", phase=PHASE)
    finally:
        try:
            os.killpg(server_pid, 15)
            time.sleep(60)
            os.killpg(server_pid, 9)
        except ProcessLookupError:
            pass
        write(OUT / "shutdown.json", {"at": time.time(), "phase": PHASE})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["prepare", "worker", "test", "report", "launch", "jobs"])
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-serve", action="store_true")
    ap.add_argument("--shuffle", type=int, default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    if args.command == "jobs":
        for j in jobs(cfg):
            print(j["job"], j["mix"])
    elif args.command == "prepare":
        prepare(cfg)
    elif args.command == "worker":
        worker(cfg, args.id)
    elif args.command == "test":
        terminal(cfg, PHASE, args.shuffle)
    elif args.command == "report":
        report(cfg)
    elif args.command == "launch":
        launch(cfg, args.workers, args.no_serve)


if __name__ == "__main__":
    main()
