"""Bounded, resumable reviewer pilot. Full requests and source rows are retained.

Commands: prepare (data only), run (optimization then terminal evaluation), report.
Run with the frozen source snapshot and isolated official GEPA 0.1.4 dependency.
Credentials are environment-only; never serialized into configuration or logs.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import string
import sys
import threading
import time
import uuid

ROOT = Path(os.environ.get("P2S_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "runs/reviewer-comparisons"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from prompt2skill.ablation import canonical_item, digest, OverlapIndex, split_pool, gate, best_candidate
from scripts.test_eval_squad import squad_norm, token_f1, extract_answer
from scripts.audit_proxy_sources import TextIndex

SCOPE = "reviewer-comparisons-v1"
ARMS = ["format_only_direct", "gpt55_one_shot", "proxy_fewshot_4", "p2s_proxy", "gepa_proxy", "p2s_benchmark_train"]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def freeze(path, obj):
    if Path(path).exists():
        if read(path) != obj:
            raise RuntimeError(f"Frozen artifact changed: {path}")
    else:
        write(path, obj)


def enabled():
    stop = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if stop.exists() and SCOPE not in read(stop).get("allowed_campaigns", []):
        raise RuntimeError("Reviewer scope is not enabled")
    if (OUT / "STOP").exists():
        raise RuntimeError("Reviewer STOP file present")
    deadline = OUT / "deadline.json"
    if deadline.exists() and time.time() > read(deadline)["deadline"]:
        raise RuntimeError("Reviewer wall-time limit reached")


def status(phase, **details):
    write(OUT / "status.json", {"phase": phase, "at": time.time(), **details})
    print(json.dumps({"phase": phase, **details}), flush=True)


def target_inputs(task):
    path = ROOT / ("data/squad-test.json" if task == "squad" else
                   "third_party/skillopt_data/searchqa_split/test/items.json")
    # This function deliberately discards target labels before acquisition.
    return [{"question": r["question"], "context": r.get("context", "") if task == "squad" else "",
             "input": (f"Passage:\n{r['context']}\n\nQuestion: {r['question']}" if task == "squad" else r["question"]),
             "benchmark_id": str(r["id"])} for r in read(path)]


def source_rows(task, kind, cfg):
    folder = OUT / "data" / task / kind
    path = folder / "raw.json"
    if path.exists():
        return read(path)
    enabled()
    from datasets import load_dataset
    from huggingface_hub import HfApi
    dataset = (cfg["oracle_sources"][task] if kind == "oracle" else cfg["proxy_sources"][task]["dataset"])
    meta_path = folder / "source.json"
    if meta_path.exists():
        meta = read(meta_path)
    else:
        meta = {"dataset": dataset, "config": "", "split": "train",
                "revision": HfApi().dataset_info(dataset).sha,
                "selection": ("benchmark training reference" if kind == "oracle" else
                              cfg["proxy_sources"][task]["selection"])}
        freeze(meta_path, meta)
    ds = load_dataset(dataset, split="train", revision=meta["revision"], streaming=True)
    # Preserve the actual stream offset before a deterministic local shuffle.
    rows = json.loads(json.dumps(list(ds.take(cfg["source_fetch_items"])),
                                 default=str, ensure_ascii=False))
    result = dict(meta, rows=rows)
    freeze(path, result)
    return result


def convert(row, task, source):
    q = row.get("question", "")
    ctx = row.get("context", row.get("support", "")) if task == "squad" else ""
    answers = row.get("answers", row.get("correct_answer", row.get("answer", [])))
    if isinstance(answers, dict):
        answers = answers.get("text", [])
    if isinstance(answers, str):
        answers = [answers]
    inp = f"Passage:\n{ctx}\n\nQuestion: {q}" if task == "squad" else q
    return canonical_item(inp, answers, question=q, context=ctx,
                          source=source, source_id=str(row.get("id", row.get("key", ""))), raw_sha256=digest(row))


def prepare(cfg):
    enabled()
    for task in cfg["tasks"]:
        targets = target_inputs(task)
        freeze(OUT / "data" / task / "test-input-contract.json", {"n": len(targets), "sha256": digest(targets)})
        strict = TextIndex(targets)
        target_index = OverlapIndex(targets)
        for kind in ["proxy", "oracle"]:
            path = OUT / "data" / task / kind / "split.json"
            if path.exists() and path.with_name("manifest.json").exists():
                if digest(read(path)) != read(path.with_name("manifest.json"))["split_sha256"]:
                    raise RuntimeError("Frozen data split hash mismatch")
                continue
            status("data_acquisition", task=task, kind=kind)
            raw = source_rows(task, kind, cfg)
            source = {k: v for k, v in raw.items() if k != "rows"}
            indexed = list(enumerate(raw["rows"]))
            random.Random(cfg["seed"] + 8147).shuffle(indexed)
            selected, excluded = [], []
            within = OverlapIndex()
            for offset, row in indexed:
                item = convert(row, task, source)
                item["source_row_offset"] = offset
                reason = None
                if not item["question"].strip() or not item["answers"] or (task == "squad" and not item["context"].strip()):
                    reason = "missing_input_or_reference"
                elif task == "squad" and not any(squad_norm(a) in squad_norm(item["context"]) for a in item["answers"]):
                    reason = "reference_not_in_passage"
                flags = strict.check(item) if not reason else {}
                if not reason and (flags or target_index.overlaps(item)):
                    reason = "target_input_overlap"
                if not reason and within.overlaps(item):
                    reason = "within_pool_question_or_passage_overlap"
                if reason:
                    excluded.append({"source_row_offset": offset, "raw_sha256": item["raw_sha256"],
                                     "reason": reason, "target_matches": flags})
                    continue
                selected.append(item)
                within.add(item)
                if len(selected) == 1600:
                    break
            if len(selected) < 1600:
                raise RuntimeError(f"Insufficient disjoint {task}/{kind} items: {len(selected)}")
            split = split_pool(selected, cfg, cfg["seed"])
            freeze(path, split)
            freeze(path.with_name("manifest.json"), {"source": source, "raw_file_sha256": hashlib.sha256((path.parent / "raw.json").read_bytes()).hexdigest(),
                   "raw_rows": len(raw["rows"]), "selected": len(selected), "split_sha256": digest(split),
                   "excluded": excluded, "selected_target_overlap_flags": 0,
                   "screen": "audit_proxy_sources.TextIndex plus ablation.OverlapIndex; target input only; within-pool question and 25-token passage deduplication",
                   "limitations": "Lexical screening cannot rule out all paraphrases or pretraining contamination. SearchQA proxy shares the Jeopardy source family."})
        split = read(OUT / "data" / task / "proxy/split.json")
        demos = random.Random(cfg["seed"]).sample(split["train"], 4)
        freeze(OUT / "data" / task / "fewshot-4.json", demos)
    freeze(OUT / "data/complete.json", {"config_hash": digest(cfg), "tasks": cfg["tasks"]})


class BudgetPause(RuntimeError):
    pass


def rate_limit_delay(headers, attempt):
    """Honor explicit retry delays; otherwise allow a full minute to recover."""
    import email.utils
    value = headers.get("retry-after", "")
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, AttributeError):
            delay = min(300, 60 * (attempt + 1))
    return max(1, min(900, delay))


def interruptible_delay(seconds):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        enabled()
        time.sleep(min(15, max(0, until - time.monotonic())))


class Session:
    def __init__(self, cfg):
        from openai import OpenAI
        self.cfg = cfg
        self.local = OpenAI(base_url=cfg["solver_url"], api_key="EMPTY", timeout=300, max_retries=0)
        self.author = OpenAI(base_url=os.environ["P2S_AGENT_BASE_URL"], api_key=os.environ["P2S_AGENT_API_KEY"], timeout=300, max_retries=0)
        self.lock = threading.Lock()

    def guard(self):
        from scripts.proxy_budget_guard import proxy_reader
        enabled()
        try:
            spend = proxy_reader()()
        except Exception:
            raise BudgetPause("Budget lookup failed; paid calls paused") from None
        budget = read(OUT / "budget-contract.json")
        write(OUT / "spend-check.json", {"spend_usd": spend, "ceiling_usd": budget["account_ceiling_usd"], "at": time.time()})
        if spend >= budget["account_ceiling_usd"] - 5:
            raise BudgetPause("Conservative shared-account spending ceiling reached")

    def chat(self, messages, *, author=False, max_tokens=600, key="", temperature=0):
        request = {"model": self.cfg["author_model"] if author else self.cfg["solver_model"],
                   "messages": messages, "max_tokens": max_tokens, "key": key,
                   "temperature": None if author else temperature, "seed": None if author else 0}
        path = OUT / "calls" / (digest(request) + ".json")
        if path.exists():
            record = read(path)
            assert record["request"] == request
            return record["response"]
        from openai import BadRequestError, RateLimitError
        token_field = "max_tokens"
        max_attempts = 20 if author else 5
        for attempt in range(max_attempts):
            enabled()
            if author:
                self.guard()
            kwargs = {"model": request["model"], "messages": messages, token_field: max_tokens}
            if not author:
                kwargs.update(temperature=temperature, seed=0, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            try:
                response = (self.author if author else self.local).chat.completions.create(**kwargs)
                result = response.choices[0].message.content or ""
                usage = response.usage.model_dump() if response.usage else {}
                write(path, {"request": request, "response": result, "usage": usage,
                             "finish_reason": response.choices[0].finish_reason, "at": time.time()})
                return result
            except RateLimitError as exc:
                # Never persist exception bodies or request headers: they can
                # contain credentials. Only safe scheduling metadata is saved.
                headers = getattr(getattr(exc, "response", None), "headers", {})
                delay = rate_limit_delay(headers, attempt)
                write(OUT / "retry-status.json", {"status": "waiting_rate_limit",
                    "request_sha256": path.stem, "author": author,
                    "attempt": attempt + 1, "max_attempts": max_attempts,
                    "delay_seconds": delay, "retry_at": time.time() + delay})
                if attempt == max_attempts - 1:
                    raise RuntimeError("Persistent rate limit; request " + path.stem) from None
                interruptible_delay(delay)
            except BadRequestError as exc:
                if author and token_field == "max_tokens" and "max_tokens" in str(exc):
                    token_field = "max_completion_tokens"
                    continue
                raise RuntimeError("Completion rejected; see request hash " + path.stem) from None
            except Exception as exc:
                if attempt == max_attempts - 1:
                    raise RuntimeError(f"Completion failed ({type(exc).__name__}); request {path.stem}") from None
                interruptible_delay(min(60, 2 ** (attempt + 1)))
        raise RuntimeError("Completion retries exhausted")

    def evaluate(self, task, skill, items, key, *, demos=(), test=False):
        cfg = self.cfg["tasks_config"][task]
        messages = [{"role": "system", "content": skill}]
        for row in demos:
            messages.extend([{"role": "user", "content": row["input"]},
                             {"role": "assistant", "content": "<answer>" + row["answers"][0] + "</answer>"}])
        def one(item):
            result = self.chat(messages + [{"role": "user", "content": item["input"]}],
                               key=key + "/" + item["id"], max_tokens=cfg["test_max_tokens"] if test else 600)
            pred = extract_answer(result)
            if task == "squad":
                em = any(squad_norm(g) == squad_norm(pred) for g in item["answers"])
            else:
                def norm(s):
                    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower().strip())
                    return " ".join(s.translate(str.maketrans("", "", string.punctuation)).split())
                em = any(norm(g) and norm(g) in norm(pred) for g in item["answers"])
            return {"id": item["id"], "benchmark_id": item.get("benchmark_id"), "ok": bool(em),
                    "f1": max(token_f1(g, pred) for g in item["answers"]), "prediction": pred,
                    "response": result, "answer_tokens": len(squad_norm(pred).split())}
        with ThreadPoolExecutor(self.cfg["concurrency"]) as ex:
            return list(ex.map(one, items))


def seed_skill(session, task, cfg):
    path = OUT / "skills" / task / "gpt55_one_shot.json"
    if path.exists():
        return read(path)["skill"]
    tc = cfg["tasks_config"][task]
    prompt = cfg["one_shot_prompt"] + "\nTask: " + tc["prompt"] + "\nInput/output contract: " + tc["contract"]
    skill = session.chat([{"role": "user", "content": prompt}], author=True, max_tokens=1600, key="seed/" + task).strip()
    if len(skill) < 40:
        raise RuntimeError("Empty or malformed one-shot seed")
    freeze(path, {"skill": skill, "author": cfg["author_model"], "data_access": "task and output contract only"})
    return skill


def select(session, task, arm, choices, split):
    path = OUT / "skills" / task / (arm + ".json")
    if path.exists():
        return read(path)
    choices = list(dict.fromkeys(choices))
    values = []
    for i, skill in enumerate(choices):
        preds = session.evaluate(task, skill, split["validation"], f"selection/{task}/{arm}/{i}")
        values.append(sum(p["ok"] for p in preds) / len(preds))
    winner = max(range(len(values)), key=values.__getitem__)
    record = {"skill": choices[winner], "choices": choices, "selection_scores": values,
              "selected_index": winner, "selection_rollouts": len(choices) * len(split["validation"]),
              "split_hash": digest(split)}
    freeze(path, record)
    return record


def p2s(session, task, arm, seed, split, cfg):
    if (OUT / "skills" / task / (arm + ".json")).exists():
        return
    skill, checkpoints = seed, [seed]
    for rnd in range(cfg["rounds"]):
        enabled()
        status("p2s_optimization", task=task, arm=arm, round=rnd)
        path = OUT / "optimization" / task / arm / f"round-{rnd}.json"
        train = split["train"][:cfg["initial_train"] + rnd * cfg["grow_train"]]
        batch = split["acceptance"][rnd]
        if path.exists():
            record = read(path)
            assert record["incumbent"] == skill
        else:
            prefix = f"opt/{task}/{arm}/{rnd}"
            scores = session.evaluate(task, skill, train, prefix + "/train")
            failures = [dict(it, got=p["prediction"]) for it, p in zip(train, scores) if not p["ok"]]
            candidates = []
            for k in range(cfg["candidates"]):
                shown = list(failures)
                random.Random(cfg["seed"] * 100000 + rnd * 100 + k).shuffle(shown)
                evidence = "\n".join(f"- input: {f['input']!r}\n  correct: {f['answers'][0]!r}; model said: {f['got']!r}" for f in shown[:8])
                prompt = cfg["reflect_prompt"].format(prompt=cfg["tasks_config"][task]["prompt"],
                    input_desc=cfg["tasks_config"][task]["contract"], skill=skill,
                    score=sum(p["ok"] for p in scores) / len(scores), failures=evidence)
                candidate = session.chat([{"role": "user", "content": prompt}], author=True, max_tokens=6000, key=prefix + f"/proposal{k}").strip()
                if len(candidate) < 40:
                    raise RuntimeError("Malformed reflection proposal")
                candidates.append(candidate)
            inc = session.evaluate(task, skill, batch, prefix + "/incumbent")
            preds = [session.evaluate(task, c, batch, prefix + f"/candidate{k}") for k, c in enumerate(candidates)]
            stats = [gate([p["ok"] for p in pr], [p["ok"] for p in inc], threshold=1.0) for pr in preds]
            record = {"incumbent": skill, "candidates": candidates, "stats": stats, "chosen": best_candidate(stats),
                      "train_ids": [x["id"] for x in train], "acceptance_ids": [x["id"] for x in batch],
                      "train_predictions": scores, "incumbent_predictions": inc, "candidate_predictions": preds,
                      "solver_rollouts": len(train) + (1 + len(candidates)) * len(batch)}
            freeze(path, record)
        if record["chosen"] is not None:
            skill = record["candidates"][record["chosen"]]
            checkpoints.append(skill)
    select(session, task, arm, [cfg["tasks_config"][task]["contract"], *checkpoints], split)


class GepaAdapter:
    propose_new_texts = None

    def __init__(self, session, task, folder):
        self.session, self.task, self.folder = session, task, folder
        self.calls = 0

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch
        self.calls += 1
        key = "gepa/" + self.task + "/" + digest({"candidate": candidate, "ids": [r["id"] for r in batch]})
        preds = self.session.evaluate(self.task, candidate["SKILL.md"], batch, key)
        freeze(self.folder / "evaluations" / (digest(key) + ".json"),
               {"candidate": candidate, "ids": [r["id"] for r in batch], "predictions": preds})
        return EvaluationBatch(outputs=preds, scores=[float(p["ok"]) for p in preds],
                               trajectories=[{"item": item, "prediction": p} for item, p in zip(batch, preds)] if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        rows = [{"Inputs": t["item"]["input"], "Generated Outputs": t["prediction"]["response"],
                 "Feedback": "Correct." if t["prediction"]["ok"] else "Incorrect. Accepted answers: " + json.dumps(t["item"]["answers"])}
                for t in eval_batch.trajectories]
        return {component: rows for component in components_to_update}


def gepa_run(session, task, seed, split, cfg):
    if (OUT / "skills" / task / "gepa_proxy.json").exists():
        return
    import gepa
    folder = OUT / "optimization" / task / "gepa_proxy"
    path = folder / "result.json"
    if path.exists():
        data = read(path)
    else:
        status("gepa_optimization", task=task)
        def reflect(prompt):
            messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
            return session.chat(messages, author=True, max_tokens=6000, key="gepa-reflect/" + task)
        def stopper(state):
            enabled()
            # Leave room for a complete 8+8+600-evaluation next iteration.
            return state.i >= 24 or state.total_num_evals + 616 > 6350
        result = gepa.optimize(seed_candidate={"SKILL.md": seed}, trainset=split["train"],
            valset=[row for batch in split["acceptance"] for row in batch],
            adapter=GepaAdapter(session, task, folder), reflection_lm=reflect,
            candidate_selection_strategy="pareto", reflection_minibatch_size=8,
            max_metric_calls=6350, stop_callbacks=stopper, use_merge=False,
            seed=cfg["seed"], run_dir=str(folder / "state"), cache_evaluation=False,
            raise_on_exception=True, display_progress_bar=False)
        data = {"candidates": result.candidates, "scores": result.val_aggregate_scores,
                "total_metric_calls": result.total_metric_calls,
                "package": "gepa==0.1.4", "selection_policy": "top six by GEPA development score, plus format-only Direct; shared terminal selection set"}
        assert data["total_metric_calls"] <= 6350
        freeze(path, data)
    order = sorted(range(len(data["scores"])), key=lambda i: (-data["scores"][i], i))[:6]
    choices = [cfg["tasks_config"][task]["contract"]] + [data["candidates"][i]["SKILL.md"] for i in order]
    select(session, task, "gepa_proxy", choices, split)


def terminal(session, task, cfg):
    # All six optimization artifacts for both tasks are frozen before labels load.
    assert (OUT / "optimization.complete.json").exists()
    source = ROOT / ("data/squad-test.json" if task == "squad" else "third_party/skillopt_data/searchqa_split/test/items.json")
    rows = read(source)
    items = []
    for r in rows:
        item = convert(r, task, {"split": "test"})
        item["benchmark_id"] = str(r["id"])
        # Benchmark IDs, unlike input hashes, preserve duplicated questions.
        item["id"] = str(r["id"])
        items.append(item)
    assert len(items) == cfg["tasks_config"][task]["test_n"]
    assert len({r["id"] for r in items}) == len(items)
    for arm in ARMS:
        path = OUT / "evaluations" / task / (arm + ".json")
        if path.exists():
            continue
        status("terminal_evaluation", task=task, arm=arm)
        skill = cfg["tasks_config"][task]["contract"] if arm in ["format_only_direct", "proxy_fewshot_4"] else read(OUT / "skills" / task / (arm + ".json"))["skill"]
        demos = read(OUT / "data" / task / "fewshot-4.json") if arm == "proxy_fewshot_4" else []
        preds = session.evaluate(task, skill, items, f"test/{task}/{arm}", demos=demos, test=True)
        freeze(path, {"task": task, "arm": arm, "n": len(items), "em": sum(p["ok"] for p in preds) / len(items),
                      "f1": sum(p["f1"] for p in preds) / len(items), "predictions": preds,
                      "mean_answer_tokens": sum(p["answer_tokens"] for p in preds) / len(items),
                      "test_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "skill_sha256": digest(skill), "demo_sha256": digest(demos), "config_sha256": digest(cfg)})
        report(cfg)


def report(cfg):
    labels = {"format_only_direct": "Format-only Direct", "gpt55_one_shot": "GPT-5.5 one-shot skill",
              "proxy_fewshot_4": "Four retrieved examples", "p2s_proxy": "P2S / proxy data",
              "gepa_proxy": "GEPA + terminal selection / proxy data", "p2s_benchmark_train": "P2S / benchmark training data"}
    lines = ["# Reviewer comparison pilot", "", "Qwen3-8B, one seed, frozen BF16 backbone, thinking disabled. Percentages; no standard deviation is inferred.", "",
             "| Condition | SearchQA EM | SQuAD EM | SQuAD token F1 |", "|---|---:|---:|---:|"]
    tex = [r"% Generated by scripts/reviewer_comparisons.py; requires booktabs.", r"\begin{table}[t]", r"\centering\small",
           r"\caption{Controlled reviewer pilot with Qwen3-8B (one seed; \%). All optimized conditions share GPT-5.5 authorship and decoding. Pending cells are not results.}",
           r"\label{tab:reviewer_comparisons}", r"\begin{tabular}{lrrr}", r"\toprule Condition & SearchQA EM & SQuAD EM & SQuAD F1 \\", r"\midrule"]
    for arm in ARMS:
        cells = []
        for task, metric in [("searchqa", "em"), ("squad", "em"), ("squad", "f1")]:
            path = OUT / "evaluations" / task / (arm + ".json")
            cells.append(f"{100 * read(path)[metric]:.2f}" if path.exists() else "pending")
        lines.append("| " + labels[arm] + " | " + " | ".join(cells) + " |")
        tex.append(labels[arm] + " & " + " & ".join(cells) + r" \\")
    lines += ["", "Both optimizers use the same 850 reflection, 600 acceptance/development, and 150 terminal-selection proxy items. GEPA reuses its development set; P2S uses five fresh acceptance batches. Both start from the same GPT-5.5 one-shot skill. The oracle arm changes only the source to benchmark training data.", "",
              "Each P2S arm uses 6,350 optimization rollouts and at most 1,050 final-selection rollouts; GEPA is capped at the same allocation and at 25 iterations. Actual counts may be lower and are archived. GEPA is the pinned official full optimizer (Pareto selection, reflection, default merge disabled), with shared external terminal selection.", "",
              "The proxy sources were identified in prior automatic retrieval runs and are reused for this controlled comparison. This is conditional on those sources, not a fresh end-to-end retrieval replicate. SearchQA proxy and target share the Jeopardy source family. Lexical exclusion does not establish universal semantic independence. The benchmark-training arm is a reference, not a guaranteed upper bound.", "",
              "All variants and data partitions were fixed before these test results. Historical results informed the choice of this follow-up. The format-only and one-shot baselines receive the same explicit answer contract as the optimizers. All full predictions and requests are retained.", ""]
    (ROOT / "paper/reviewer_comparisons.md").write_text("\n".join(lines))
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ROOT / "paper/reviewer_comparisons.tex").write_text("\n".join(tex) + "\n")
    (OUT / "MORNING_REPORT.md").write_text("\n".join(lines) + "\nCurrent state: " + json.dumps(read(OUT / "status.json") if (OUT / "status.json").exists() else {}) + "\n")
    sources = ["# Frozen reviewer-pilot sources", "", "One seed (0); all sources use their train split. Each retained pool has 850 reflection, 600 acceptance/development and 150 final-selection items.", "",
               "| Task / pool | Source | Revision | Retained | Target-overlap exclusions | Other exclusions |",
               "|---|---|---|---:|---:|---:|"]
    for task in cfg["tasks"]:
        for kind in ["proxy", "oracle"]:
            path = OUT / "data" / task / kind / "manifest.json"
            if not path.exists():
                continue
            manifest = read(path)
            overlaps = sum(x["reason"] == "target_input_overlap" for x in manifest["excluded"])
            source = manifest["source"]
            sources.append(f"| {task} / {kind} | {source['dataset']} | `{source['revision']}` | {manifest['selected']} | {overlaps} | {len(manifest['excluded']) - overlaps} |")
    sources += ["", "P2S/proxy and GEPA/proxy use the identical retained proxy pools; the few-shot baseline uses four frozen reflection examples from those pools. The P2S/training reference uses the oracle pool. Direct and one-shot construction receive no dataset examples. Counts cover the prefix inspected until 1,600 disjoint items were admitted, not every row in the archived raw download. Every admitted item has a source-row offset and content hash. All model-exposed requests are archived. Exclusion uses only target inputs, never target answers.", "",
                "The full source training split is used for SearchQA because the project-local training subset contains only 400 items. Project-held-out questions are excluded even when present in the source repository's train split. Zero post-exclusion lexical flags do not rule out semantic variants, shared source domains, or pretraining exposure.", ""]
    (ROOT / "paper/reviewer_sources.md").write_text("\n".join(sources))


def run(cfg):
    prepare(cfg)
    for name, expected in read(OUT / "data-integrity.json").items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Frozen data file changed: " + name)
    session = Session(cfg)
    for task in cfg["tasks"]:
        seed = seed_skill(session, task, cfg)
        proxy = read(OUT / "data" / task / "proxy/split.json")
        oracle = read(OUT / "data" / task / "oracle/split.json")
        p2s(session, task, "p2s_proxy", seed, proxy, cfg)
        gepa_run(session, task, seed, proxy, cfg)
        p2s(session, task, "p2s_benchmark_train", seed, oracle, cfg)
    manifests = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT / "skills").glob("*/*.json")}
    freeze(OUT / "optimization.complete.json", {"skills": manifests, "config_hash": digest(cfg)})
    for task in cfg["tasks"]:
        terminal(session, task, cfg)
    status("complete", evaluations=12)
    report(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "report"])
    args = parser.parse_args()
    cfg = read(OUT / "config.json")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "report":
        return report(cfg)
    with (OUT / ".worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            (prepare if args.command == "prepare" else run)(cfg)
        except BaseException as exc:
            status("paused_budget" if isinstance(exc, BudgetPause) else "failed", error=str(exc))
            report(cfg)
            raise


if __name__ == "__main__":
    main()
