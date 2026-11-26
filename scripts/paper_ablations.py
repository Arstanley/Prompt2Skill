"""Resume-safe, controlled paper ablations. No main-table artifacts are modified.

Use /usr/bin/python scripts/paper_ablations.py {plan,preflight,run,status,report}.
Load configs/frontier.env into the environment for live model calls. Each
remote call checks the shared spending ceiling; no credential is persisted.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from prompt2skill.ablation import (ARMS, OverlapIndex, best_candidate,
    canonical_item, digest, gate, item_id, norm, pool_size, question,
    read_json, round_items, run_plan, split_pool, write_json)
from prompt2skill.budget import BudgetLedger
from prompt2skill.llm_bridge import LLMBridge
from closedloop_auto import (SPEC_PROMPT, DIAGNOSE, REFLECT, REPHRASE,
                             AutoLoop, _answers, matches)
from closedloop_qa_v2 import solver_config


class BudgetPause(RuntimeError):
    pass


class AcquisitionFailure(RuntimeError):
    pass


def parse_json(text, expected_type=None):
    decoder = json.JSONDecoder()
    for pos in range(len(text)):
        if text[pos] not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[pos:])
        except ValueError:
            continue
        if expected_type is not None and not isinstance(value, expected_type):
            raise ValueError("unexpected JSON response type")
        return value
    raise ValueError("no complete JSON object or array in response")


def valid_spec(spec):
    if not isinstance(spec, dict):
        return False
    fields = ["task_description", "input_desc", "request_language",
              "expected_answer_style", "task_type", "seed_skill", "match_mode"]
    if not all(isinstance(spec.get(f), str) and spec[f].strip() for f in fields):
        return False
    style, mode = spec["expected_answer_style"], spec["match_mode"]
    return (mode in {"containment", "numeric", "span_exact"}
            and len(spec["request_language"]) == 2
            and style in {"short-text", "number", "option-letter", "long-text", "code", "label"}
            and (mode != "span_exact" or style not in {"long-text", "code"})
            and (mode != "numeric" or style == "number"))


def source_fits(spec, facts, sample_size):
    # Some solvers return one judgment per displayed item. Require every
    # judgment to conform; never silently select just the first item.
    rows = [facts] if isinstance(facts, dict) else facts
    if not isinstance(rows, list) or len(rows) not in {1, sample_size}:
        return False
    for row in rows:
        if not isinstance(row, dict) or not all(isinstance(row.get(f), str) for f in
                ["item_language", "item_answer_style", "item_task_type"]):
            return False
        style = {spec["expected_answer_style"], row["item_answer_style"]}
        types = {spec["task_type"], row["item_task_type"]}
        if not (row["item_language"].strip().lower() == spec["request_language"].lower()
                and (len(style) == 1 or style == {"short-text", "number"})
                and (len(types) == 1 or types == {"factual-recall", "reading-comprehension"})
                and row.get("input_complete") is True):
            return False
    return True


def extract_answer(text):
    tags = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return (tags[-1] if tags else text).strip()


def score(mode, golds, pred):
    if mode == "searchqa_containment":
        # Match the existing SearchQA evaluator: remove punctuation rather
        # than replacing it with spaces (SQuAD uses the latter convention).
        import string
        def normalize(s):
            s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower().strip())
            return " ".join(s.translate(str.maketrans("", "", string.punctuation)).split())
        got = normalize(pred)
        return any(normalize(g) and normalize(g) in got for g in golds)
    return matches(mode, golds, pred)


def endpoint_health(base):
    req = urllib.request.Request(base.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=15) as response:
        return [m["id"] for m in json.load(response)["data"]]


class Session:
    def __init__(self, out: Path, cfg: dict):
        self.out, self.cfg = out, cfg
        self.ledger = BudgetLedger(out / "budget.jsonl")
        self.solver = LLMBridge(solver_config(cfg["solver_base_url"],
                                            cfg["solver_model"]), self.ledger)
        base = cfg.get("reflector_base_url") or os.environ.get("P2S_AGENT_BASE_URL", "")
        if not base:
            raise ValueError("P2S_AGENT_BASE_URL is required")
        self.author = LLMBridge(solver_config(base, cfg["reflector_model"]),
                                self.ledger)
        self.guard_lock = threading.Lock()
        self.last_guard = 0.0

    def guard(self):
        if self.author.cfg.vllm_extras:
            return
        from proxy_budget_guard import proxy_reader
        with self.guard_lock:
            if time.monotonic() - self.last_guard < 3:
                return
            try:
                spend = proxy_reader()()
            except Exception:
                raise BudgetPause("proxy spend lookup failed; no new remote call made") from None
            ceiling = self.cfg["proxy_spend_ceiling_usd"]
            # Respect a lower ceiling established by the existing guard.
            existing = ROOT / "runs/domain-baselines/proxy-budget-guard.json"
            if existing.exists():
                other = read_json(existing)
                ceiling = min(ceiling, other.get("ceiling_usd", ceiling))
            row = {"spend_usd": spend, "ceiling_usd": ceiling,
                   "checked_at": time.time()}
            write_json(self.out / "spend-check.json", row)
            if spend >= ceiling - self.cfg["proxy_headroom_usd"]:
                raise BudgetPause("shared proxy spending ceiling reached (including headroom)")
            self.last_guard = time.monotonic()

    def chat(self, key, messages, *, actor="solver", kind="operator_llm",
             max_tokens=1500, temperature=0.0, seed=0):
        bridge = self.author if actor == "author" else self.solver
        request = {"key": key, "messages": messages, "actor": actor,
                   "model": bridge.cfg.model, "max_tokens": max_tokens,
                   "temperature": temperature, "seed": seed, "kind": kind}
        path = self.out / "calls" / (digest(request) + ".json")
        if path.exists():
            cached = read_json(path)
            if cached["request"] != request:
                raise RuntimeError("request cache mismatch")
            return cached["response"]
        if actor == "author":
            self.guard()
        text, usage = bridge.chat(messages, kind=kind, max_tokens=max_tokens,
                                  temperature=temperature, seed=seed)
        write_json(path, {"request": request, "response": text,
                          "usage": usage, "completed_at": time.time()})
        return text

    def evaluate(self, skill, items, key, *, mode, max_tokens=1200, demos=()):
        prefix = [{"role": "system", "content": skill}]
        for demo in demos:
            prefix.extend([{"role": "user", "content": demo["input"]},
                           {"role": "assistant", "content":
                            "<answer>" + demo["answers"][0] + "</answer>"}])

        def one(item):
            response = self.chat(key + "/" + item["id"], prefix +
                                 [{"role": "user", "content": item["input"]}],
                                 kind="rollout", max_tokens=max_tokens)
            pred = extract_answer(response)
            return {"id": item["id"], "ok": bool(score(mode, item["answers"], pred)),
                    "prediction": pred, "response": response}
        with ThreadPoolExecutor(self.cfg["concurrency"]) as executor:
            return list(executor.map(one, items))


def test_inputs(task):
    """Benchmark input-only exclusion material. No labels are returned."""
    if task == "searchqa":
        path = ROOT / "third_party/skillopt_data/searchqa_split/test/items.json"
        return [canonical_item(r["question"], [], question=r["question"])
                for r in read_json(path)]
    return [canonical_item(f"Passage:\n{r['context']}\n\nQuestion: {r['question']}",
                           [], question=r["question"], context=r["context"])
            for r in read_json(ROOT / "data/squad-test.json")]


def test_items(task, n):
    # Called only by the terminal evaluation phase.
    if task == "searchqa":
        path = ROOT / "third_party/skillopt_data/searchqa_split/test/items.json"
        rows = sorted(read_json(path), key=lambda r: str(r["id"]))[:n]
        return [canonical_item(r["question"], r["answers"],
                               benchmark_id=str(r["id"])) for r in rows]
    rows = read_json(ROOT / "data/squad-test.json")[:n]
    return [canonical_item(f"Passage:\n{r['context']}\n\nQuestion: {r['question']}",
                           r["answers"], benchmark_id=str(r["id"])) for r in rows]


def hf_worker(args):
    """Native dataset loading stays in the healthy local-disk interpreter."""
    from datasets import load_dataset, get_dataset_config_names
    cfg = args.hf_config or None
    try:
        ds = load_dataset(args.hf_dataset, cfg, split="train", streaming=True,
                          revision=args.hf_revision or None)
    except ValueError as exc:
        if "config" not in str(exc).lower() or cfg:
            raise
        configs = get_dataset_config_names(args.hf_dataset,
                                          revision=args.hf_revision or None)
        cfg = sorted(configs)[0]
        ds = load_dataset(args.hf_dataset, cfg, split="train", streaming=True,
                          revision=args.hf_revision or None)
    rows = list(ds.shuffle(seed=args.hf_seed, buffer_size=4000).take(args.hf_n))
    # Supported experiments use text; unsupported binary cells become strings.
    rows = json.loads(json.dumps(rows, default=str, ensure_ascii=False))
    write_json(args.hf_output, {"dataset": args.hf_dataset, "config": cfg or "",
                               "revision": args.hf_revision, "rows": rows})


class Experiment:
    def __init__(self, out, cfg):
        self.out, self.cfg = out, cfg
        self.session = Session(out, cfg)

    def progress(self, **values):
        write_json(self.out / "progress.json", {"updated_at": time.time(), **values})
        print(json.dumps(values), flush=True)

    def fetch(self, dataset, seed, n, scope, *, revision="", config=""):
        key = {"dataset": dataset, "revision": revision, "config": config,
               "seed": seed, "n": n, "scope": scope}
        path = self.out / "source-cache" / (digest(key) + ".json")
        if not path.exists():
            command = [self.cfg["worker_python"], str(Path(__file__).resolve()),
                       "hf-worker", "--hf-dataset", dataset, "--hf-seed", str(seed),
                       "--hf-n", str(n), "--hf-output", str(path),
                       "--hf-revision", revision, "--hf-config", config]
            result = subprocess.run(command, capture_output=True, text=True, timeout=900)
            if not path.exists():
                # Avoid persisting network exception bodies containing credentials.
                raise AcquisitionFailure(f"dataset worker failed for {dataset}; exit={result.returncode}")
        return read_json(path)

    def demos(self, task, seed):
        path = self.out / "artifacts" / task / f"rep{seed}" / "demonstrations.json"
        if path.exists():
            return read_json(path)
        if task == "searchqa":
            source = ROOT / "third_party/skillopt_data/searchqa_split/train/items.json"
            rows = [canonical_item(r["question"], r["answers"],
                                   question=r["question"], source="searchqa/train",
                                   source_id=str(r["id"])) for r in read_json(source)]
            provenance = {"source": str(source.relative_to(ROOT)),
                          "sha256": digest(read_json(source))}
        else:
            from huggingface_hub import HfApi
            revision = HfApi().dataset_info("rajpurkar/squad").sha
            raw = self.fetch("rajpurkar/squad", seed+7100, 256,
                             f"demos/{seed}", revision=revision)
            rows = [canonical_item(f"Passage:\n{r['context']}\n\nQuestion: {r['question']}",
                                   r["answers"]["text"], question=r["question"],
                                   context=r["context"], source="rajpurkar/squad/train",
                                   source_id=str(r["id"])) for r in raw["rows"]]
            provenance = {"source": "rajpurkar/squad/train", "revision": revision}
        blocked = OverlapIndex(test_inputs(task))
        random.Random(seed+7143).shuffle(rows)
        selected = []
        for item in rows:
            if not blocked.overlaps(item):
                selected.append(item)
                blocked.add(item)
            if len(selected) == max(self.cfg["example_counts"]):
                break
        if len(selected) < max(self.cfg["example_counts"]):
            raise AcquisitionFailure("insufficient disjoint demonstrations")
        write_json(path.with_name("demonstration-source.json"), provenance)
        write_json(path, selected)
        return selected

    def specification(self, task, seed, k, demos):
        folder = self.out / "artifacts" / task / f"rep{seed}" / f"k{k}"
        path = folder / "spec.json"
        if path.exists():
            return read_json(path)
        prompt = self.cfg["tasks_config"][task]["prompt"]
        text = SPEC_PROMPT.format(prompt=prompt)
        text += ("\nKeep fields consistent: span_exact requires a short reference "
                 "(short-text, number, option-letter, or label), never long-text or code. "
                 "numeric requires answer style number. Choose answer style from what "
                 "the task requires, not from the grammatical form of the input.")
        if k:
            text += ("\n\nUser-supplied examples: authoritative illustrations of the "
                     "input and answer format. Do not put their answers in the skill.\n" +
                     json.dumps([{"input": d["input"], "answers": d["answers"]}
                                 for d in demos[:k]], ensure_ascii=False))
        for attempt in range(4):
            response = self.session.chat(f"spec/{task}/{seed}/{k}/{attempt}",
                [{"role": "user", "content": text}], temperature=.3,
                seed=10000*seed+attempt, max_tokens=1600)
            try:
                spec = parse_json(response, dict)
                if not valid_spec(spec):
                    continue
            except (ValueError, AttributeError):
                continue
            write_json(path, spec)
            return spec
        raise AcquisitionFailure("task specification did not validate")

    def candidates(self, task, seed, k, spec):
        path = self.out / "artifacts" / task / f"rep{seed}" / f"k{k}" / "discovery.json"
        if path.exists():
            return read_json(path)
        from huggingface_hub import HfApi
        response = self.session.chat(f"search/{task}/{seed}/{k}", [{"role": "user",
            "content": "Suggest public dataset search queries for this task. "
             "Return JSON {\"queries\":[four short search keywords],\"tags\":[one or two "
             "HuggingFace task tags]}. Search matches dataset repository names, not "
             "documents: use a single distinctive word or common name fragment per "
             "query, not a descriptive sentence. Do not name evaluation benchmarks as a source.\n" +
             spec["task_description"]}], actor="author", temperature=.3,
             seed=seed, max_tokens=600)
        plan = parse_json(response, dict)
        api = HfApi()
        found = []
        for tag in plan.get("tags", [])[:2]:
            found.extend(d.id for d in api.list_datasets(filter="task_categories:" + str(tag),
                         sort="downloads", direction=-1, limit=8))
        for query in plan.get("queries", [])[:4]:
            found.extend(d.id for d in api.list_datasets(search=str(query),
                         sort="downloads", direction=-1, limit=8))
        names = list(dict.fromkeys(found))
        excluded = self.cfg["tasks_config"][task]["exclude_datasets"]
        names = [n for n in names if not any(x in n.lower() for x in excluded)]
        random.Random(seed+5300+k).shuffle(names)
        selected = []
        for name in names[:self.cfg["max_sources"]]:
            try:
                info = api.dataset_info(name)
                selected.append({"id": name, "revision": info.sha})
            except Exception:
                selected.append({"id": name, "unavailable": True})
        result = {"search_plan": plan, "sources": selected}
        write_json(path, result)
        return result

    @staticmethod
    def map_record(record, plan, source, index):
        cols = plan.get("input_columns", [])
        out_col = plan.get("output_column")
        if (not cols or not isinstance(cols, list) or any(c not in record for c in cols)
            or out_col not in record or out_col in cols):
            return None
        cells = {c: AutoLoop._flatten_cell(str(record[c]).strip()) for c in cols}
        if any(not cells[c] for c in cols):
            return None
        inp = (next(iter(cells.values())) if len(cols) == 1 else
               "\n\n".join(c.replace("_", " ").title() + ":\n" + cells[c] for c in cols))
        answers = _answers(str(record[out_col]))
        if not answers or max(map(len, answers)) >= 300 or len(inp) > 24000:
            return None
        metadata = {"source": source["id"], "source_revision": source["revision"],
                    "source_row": index}
        for key in record:
            if key.lower() in {"question", "query"}:
                metadata["question"] = str(record[key])
            if key.lower() in {"context", "passage", "article"}:
                metadata["context"] = str(record[key])
        return canonical_item(inp, answers, **metadata)

    def inspect_source(self, task, seed, k, spec, source):
        folder = self.out / "artifacts" / task / f"rep{seed}" / f"k{k}"
        path = folder / "source-decisions" / (digest(source) + ".json")
        if path.exists():
            return read_json(path)
        if source.get("unavailable"):
            result = {"source": source, "usable": False, "reason": "unavailable"}
            write_json(path, result)
            return result
        try:
            raw = self.fetch(source["id"], seed+3400, 8,
                             f"inspect/{task}/{seed}/{k}", revision=source["revision"])
        except (AcquisitionFailure, subprocess.TimeoutExpired):
            result = {"source": source, "usable": False, "reason": "fetch failed"}
            write_json(path, result)
            return result
        rows = raw["rows"]
        response = self.session.chat(f"columns/{task}/{seed}/{k}/{digest(source)}",
            [{"role": "user", "content": "Map this dataset to the task. Return JSON "
              "{\"verdict\":\"relevant\"|\"irrelevant\",\"input_columns\":[...],"
              "\"output_column\":\"...\",\"reason\":\"...\"}. Every selected column "
              "must exist. Reject incompatible sources; do not invent missing fields.\nTASK:\n" +
              spec["task_description"] + "\nSCHEMA:\n" + json.dumps(list(rows[0]) if rows else []) +
              "\nROWS:\n" + json.dumps(rows[:3], ensure_ascii=False)[:12000]}],
            actor="author", temperature=.2, seed=seed, max_tokens=1200)
        try:
            plan = parse_json(response, dict)
            sample = [self.map_record(r, plan, source, i) for i, r in enumerate(rows)]
            sample = [x for x in sample if x]
        except (ValueError, AttributeError, TypeError):
            plan, sample = {}, []
        result = {"source": source, "config": raw["config"], "plan": plan,
                  "usable": plan.get("verdict") == "relevant" and len(sample) >= 4}
        if result["usable"]:
            facts = self.session.chat(f"fit/{task}/{seed}/{k}/{digest(source)}",
                [{"role": "user", "content": "Report observed facts about these items. "
                  "Return one aggregate JSON object for the displayed items. Choose "
                  "one value from each enum; input_complete must hold for every item. "
                  "Schema: {\"item_language\":\"ISO 639-1\","
                  "\"item_answer_style\":\"short-text|number|option-letter|long-text|code|label\","
                  "\"item_task_type\":\"factual-recall|reading-comprehension|math-problem-solving|"
                  "coding|translation|classification|summarization|other\","
                  "\"input_complete\":true|false,\"reason\":\"...\"}. Required input: " +
                  spec["input_desc"] + "\nITEMS:\n" + json.dumps(sample[:3], ensure_ascii=False)[:18000]}],
                  max_tokens=900, seed=seed)
            try:
                facts = parse_json(facts)
            except ValueError:
                facts = {}
            fits = source_fits(spec, facts, len(sample[:3]))
            probes = self.session.evaluate(spec["seed_skill"], sample[:6],
                f"source-probe/{task}/{seed}/{k}/{digest(source)}", mode=spec["match_mode"])
            result.update(facts=facts, fits=fits, sample_ids=[s["id"] for s in sample],
                          answerable=any(p["ok"] for p in probes))
        write_json(path, result)
        return result

    def retrieval(self, task, seed, k, spec, demos, *, no_gate=False, audit_block=()):
        folder = self.out / "artifacts" / task / f"rep{seed}" / f"k{k}"
        arm = "no-fit" if no_gate else "full"
        path = folder / f"pool-{arm}.json"
        if path.exists():
            return read_json(path)
        target = pool_size(self.cfg, audit=(k == 0 and not no_gate))
        blocked = OverlapIndex(test_inputs(task) + list(demos) + list(audit_block))
        discovery = self.candidates(task, seed, k, spec)
        items, seen, sources = [], set(), []
        inspected_ids = set()
        for source in discovery["sources"]:
            decision = self.inspect_source(task, seed, k, spec, source)
            inspected_ids.update(decision.get("sample_ids", []))
            if not decision["usable"] or not decision.get("answerable"):
                continue
            if not no_gate and not decision.get("fits"):
                continue
            self.progress(stage="acquisition", task=task, seed=seed, examples=k,
                          condition=arm, source=source["id"], have=len(items), need=target)
            try:
                raw = self.fetch(source["id"], seed+3400, self.cfg["max_rows_per_source"],
                    f"bulk/{task}/{seed}/{k}", revision=source["revision"],
                    config=decision["config"])
            except (AcquisitionFailure, subprocess.TimeoutExpired):
                continue
            source_items = []
            for i, record in enumerate(raw["rows"]):
                item = self.map_record(record, decision["plan"], source, i)
                if item and item["id"] not in seen and not blocked.overlaps(item):
                    seen.add(item["id"])
                    source_items.append(item)
            sources.append({"source": source["id"], "n": len(source_items),
                            "fit_gate": decision.get("fits")})
            # Balance sources instead of allowing one large corpus to hide
            # the gate intervention. All eligible discovered sources enter.
            items.append(source_items)
        interleaved = []
        for index in range(max((len(xs) for xs in items), default=0)):
            for rows in items:
                if index < len(rows):
                    interleaved.append(rows[index])
        # Samples shown to schema selection, fit judgments, or seed probes
        # cannot become the supposedly unseen audit/acceptance items.
        interleaved = [it for it in interleaved if it["id"] not in inspected_ids]
        if len(interleaved) < target:
            raise AcquisitionFailure(f"{task}/{seed}/{k}/{arm}: {len(interleaved)} of {target} items")
        selected = interleaved[:target]
        write_json(path.with_name(f"yield-{arm}.json"), {"sources": sources,
                    "usable": len(interleaved), "retained": len(selected)})
        write_json(path, selected)
        return selected

    def synthesis(self, task, seed, spec, demos, audit):
        folder = self.out / "artifacts" / task / f"rep{seed}" / "synthetic"
        path = folder / "pool.json"
        if path.exists():
            return read_json(path)
        target = pool_size(self.cfg)
        blocked = OverlapIndex(test_inputs(task) + list(demos) + list(audit))
        accepted, seen = [], set()
        direct = "Give the final answer inside <answer></answer> tags."
        for batch in range(self.cfg["max_synthesis_calls"]):
            batch_path = folder / "batches" / f"{batch:03d}.json"
            if batch_path.exists():
                accepted.extend(read_json(batch_path))
                seen.update(i["id"] for i in accepted)
            else:
                prompt = ("Create 25 NEW diverse practice items for this task. "
                  "Use only the specification below; no corpus or examples are provided. "
                  "Each input must contain every component required by the task. "
                  "For passage QA, write a complete passage and a question answerable "
                  "from it. Verify proposed answers. For factual questions use only "
                  "facts you are confident are correct. Vary topics, phrasing and "
                  "difficulty; avoid repetitive templates. Return JSON array "
                  "[{\"input\":\"complete model input\",\"answers\":[\"answer\"]}].\n" +
                  json.dumps(spec, ensure_ascii=False) +
                  f"\nIndependent batch identifier: {seed}-{batch}.")
                response = self.session.chat(f"synth/{task}/{seed}/{batch}",
                    [{"role": "user", "content": prompt}], actor="author",
                    temperature=1.0, seed=seed*10000+batch, max_tokens=16000)
                try:
                    generated = parse_json(response)
                except ValueError:
                    generated = []
                new = []
                for r in generated if isinstance(generated, list) else []:
                    if (not isinstance(r, dict) or not isinstance(r.get("input"), str)
                        or not isinstance(r.get("answers"), list)):
                        continue
                    it = canonical_item(r["input"], r["answers"], source="synthetic")
                    if (it["input"] and it["answers"] and len(it["input"]) <= 24000
                        and it["id"] not in seen and not blocked.overlaps(it)):
                        seen.add(it["id"])
                        new.append(it)
                probes = self.session.evaluate(spec["seed_skill"], new,
                    f"synth-probe/{task}/{seed}/{batch}", mode=spec["match_mode"])
                good = [it for it, p in zip(new, probes) if p["ok"]]
                failed = [it for it, p in zip(new, probes) if not p["ok"]]
                retry = self.session.evaluate(direct, failed,
                    f"synth-direct/{task}/{seed}/{batch}", mode=spec["match_mode"])
                good += [it for it, p in zip(failed, retry) if p["ok"]]
                write_json(batch_path, good)
                accepted.extend(good)
            self.progress(stage="synthesis", task=task, seed=seed,
                          batch=batch, retained=len(accepted), need=target)
            if len(accepted) >= target:
                write_json(path, accepted[:target])
                return accepted[:target]
        raise AcquisitionFailure(f"synthesis cap exhausted: {len(accepted)}/{target}")

    def prepare(self, task, seed):
        base = self.out / "artifacts" / task / f"rep{seed}"
        demos = self.demos(task, seed)
        spec = self.specification(task, seed, 0, demos)
        split_path = base / "split-full.json"
        if not split_path.exists():
            items = self.retrieval(task, seed, 0, spec, demos)
            write_json(split_path, split_pool(items, self.cfg, seed+1700, audit=True))
        full = read_json(split_path)
        return base, demos, spec, full

    def arm_data(self, task, seed, arm, base, demos, spec, full):
        if arm.startswith("examples_"):
            k = int(arm.split("_")[-1])
            spec = self.specification(task, seed, k, demos)
            path = base / f"split-{arm}.json"
            if not path.exists():
                items = self.retrieval(task, seed, k, spec, demos,
                                       audit_block=full["audit"])
                write_json(path, split_pool(items, self.cfg, seed+1700))
            return spec, read_json(path)
        if arm in {"data_no_fit_gate", "data_synthetic"}:
            path = base / f"split-{arm}.json"
            if not path.exists():
                items = (self.retrieval(task, seed, 0, spec, demos, no_gate=True,
                                        audit_block=full["audit"])
                         if arm == "data_no_fit_gate" else
                         self.synthesis(task, seed, spec, demos, full["audit"]))
                write_json(path, split_pool(items, self.cfg, seed+1700))
            return spec, read_json(path)
        return spec, full

    def propose(self, task, seed, arm, rnd, spec, skill, train, scores):
        task_cfg = self.cfg["tasks_config"][task]
        failures = [dict(it, got=p["prediction"]) for it, p in zip(train, scores)
                    if not p["ok"]]
        candidates = []
        for k in range(self.cfg["candidates"]):
            sample = list(failures)
            random.Random(seed*100000+rnd*100+k).shuffle(sample)
            shown = "\n".join(f"- input: {f['input'][:200]!r}\n  correct: "
                     f"{f['answers'][0]!r}; model said: {f['got'][:60]!r}"
                     for f in sample[:8])
            fields = dict(prompt=task_cfg["prompt"], input_desc=spec["input_desc"],
                          skill=skill, score=sum(p["ok"] for p in scores)/len(scores),
                          failures=shown)
            key = f"propose/{task}/{seed}/{arm}/{rnd}/{k}"
            if task_cfg["diagnose"]:
                diagnosis = self.session.chat(key+"/diagnosis", [{"role": "user",
                    "content": DIAGNOSE.format(**fields)}], actor="author",
                    temperature=.9, seed=seed*100000+rnd*100+k, max_tokens=6000)
                text = self.session.chat(key+"/rewrite", [{"role": "user",
                    "content": REPHRASE.format(skill=skill, diagnosis=diagnosis)}],
                    temperature=.9, seed=seed*100000+rnd*100+k, max_tokens=1500)
            else:
                text = self.session.chat(key, [{"role": "user",
                    "content": REFLECT.format(**fields)}], actor="author",
                    temperature=.9, seed=seed*100000+rnd*100+k, max_tokens=6000)
            candidates.append(text.strip() if len(text.strip()) > 40 else None)
        return candidates

    def optimize(self, task, seed, arm, spec, split):
        folder = self.out / "runs" / task / f"rep{seed}" / arm
        summary_path = folder / "selection.json"
        input_path = folder / "inputs.json"
        inputs = {"spec": spec, "split_hash": digest(split), "config_hash": digest(self.cfg)}
        if input_path.exists() and read_json(input_path) != inputs:
            raise RuntimeError("run inputs changed; cannot resume with different data")
        if summary_path.exists():
            return read_json(summary_path)
        write_json(input_path, inputs)
        skill = spec["seed_skill"]
        checkpoints = [skill]
        mode = spec["match_mode"]
        for rnd in range(self.cfg["rounds"]):
            self.progress(stage="optimization", task=task, seed=seed, arm=arm, round=rnd)
            path = folder / "rounds" / f"{rnd}.json"
            if path.exists():
                record = read_json(path)
                if record["incumbent"] != skill:
                    raise RuntimeError("incumbent changed on resume")
            else:
                train, batch = round_items(split, self.cfg, rnd, arm)
                key = f"opt/{task}/{seed}/{arm}/{rnd}"
                res = self.session.evaluate(skill, train, key+"/train", mode=mode)
                cands = self.propose(task, seed, arm, rnd, spec, skill, train, res)
                inc = self.session.evaluate(skill, batch, key+"/incumbent", mode=mode)
                stats, predictions = [], []
                for k, cand in enumerate(cands):
                    if cand is None:
                        # Record failure, do not silently claim all K proposals
                        # were evaluated. The report exposes the realized budget.
                        stats.append({"qualifies": False, "gain": None,
                                      "missing_proposal": True})
                        predictions.append([])
                        continue
                    pred = self.session.evaluate(cand, batch, key+f"/candidate{k}", mode=mode)
                    stats.append(gate([p["ok"] for p in pred], [p["ok"] for p in inc],
                        threshold=self.cfg["threshold"], statistical=not arm.endswith("gain"),
                        test=self.cfg.get("acceptance_test", "z"),
                        alpha=self.cfg.get("acceptance_alpha", 0.05)))
                    predictions.append(pred)
                chosen = best_candidate(stats)
                record = {"incumbent": skill, "candidates": cands, "stats": stats,
                          "chosen": chosen, "train_ids": [i["id"] for i in train],
                          "batch_ids": [i["id"] for i in batch], "train_predictions": res,
                          "incumbent_predictions": inc, "candidate_predictions": predictions}
                write_json(path, record)
            if record["chosen"] is not None:
                skill = record["candidates"][record["chosen"]]
                if skill not in checkpoints:
                    checkpoints.append(skill)
        prompt_skill = self.cfg["tasks_config"][task]["prompt"] + \
                       " Put the final answer inside <answer></answer> tags."
        choices = list(dict.fromkeys([prompt_skill, *checkpoints]))
        # Terminal selection only. Scores do not enter a later proposal.
        values = []
        for candidate in choices:
            preds = self.session.evaluate(candidate, split["validation"],
                f"selection/{task}/{seed}/{arm}/{digest(candidate)}", mode=mode)
            values.append(sum(p["ok"] for p in preds)/len(preds))
        winner = max(range(len(choices)), key=lambda i: values[i])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(choices[winner] + "\n")
        seed_index = choices.index(spec["seed_skill"])
        summary = {"task": task, "seed": seed, "arm": arm, "skill": choices[winner],
                   "seed_skill": spec["seed_skill"], "mode": mode,
                   "validation_score": values[winner], "seed_validation_score": values[seed_index],
                   "checkpoints": [{"skill": c, "score": v} for c, v in zip(choices, values)],
                   "selected_index": winner}
        write_json(summary_path, summary)
        return summary

    def terminal(self, task, seed, arm):
        folder = self.out / "runs" / task / f"rep{seed}" / arm
        path = folder / "evaluation.json"
        if path.exists():
            return read_json(path)
        selection_path = folder / "selection.json"
        if not selection_path.exists():
            return None
        selection = read_json(selection_path)
        tc = self.cfg["tasks_config"][task]
        items = test_items(task, tc["test_n"])
        target = {}
        for label in ["skill", "seed_skill"]:
            preds = self.session.evaluate(selection[label], items,
                f"test/{task}/{digest(selection[label])}",
                mode=tc["test_metric"], max_tokens=tc["test_max_tokens"])
            target[label] = {"score": sum(p["ok"] for p in preds)/len(preds),
                             "n": len(preds), "predictions": preds}
        base = self.out / "artifacts" / task / f"rep{seed}"
        audit = read_json(base / "split-full.json")["audit"]
        audit_mode = read_json(base / "k0/spec.json")["match_mode"]
        audit_rows = []
        for rnd in range(self.cfg["rounds"]):
            record = read_json(folder / "rounds" / f"{rnd}.json")
            def evaluate(s):
                return self.session.evaluate(s, audit,
                    f"audit/{task}/{seed}/{digest(s)}", mode=audit_mode)
            inc = evaluate(record["incumbent"])
            for k, candidate in enumerate(record["candidates"]):
                if candidate is None:
                    continue
                pred = evaluate(candidate)
                stat = gate([p["ok"] for p in pred], [p["ok"] for p in inc])
                audit_rows.append({"round": rnd, "candidate": k,
                    "accepted": record["chosen"] == k, "acceptance": record["stats"][k],
                    "audit": stat})
        result = {"selection": selection, "target": target, "audit": audit_rows}
        write_json(path, result)
        return result

    def fewshot(self, task, seed, k):
        path = self.out / "fewshot" / task / f"rep{seed}" / f"k{k}.json"
        if path.exists():
            return read_json(path)
        demos = self.demos(task, seed)[:k]
        tc = self.cfg["tasks_config"][task]
        prompt = "Answer the question. Reply with only the answer, inside <answer></answer> tags."
        preds = self.session.evaluate(prompt, test_items(task, tc["test_n"]),
            f"fewshot/{task}/{digest(demos)}", mode=tc["test_metric"],
            max_tokens=tc["test_max_tokens"], demos=demos)
        result = {"task": task, "seed": seed, "examples": k, "demo_hash": digest(demos),
                  "score": sum(p["ok"] for p in preds)/len(preds), "n": len(preds),
                  "predictions": preds}
        write_json(path, result)
        return result

    def quality_audit(self, task, seed, arm):
        folder = self.out / "runs" / task / f"rep{seed}" / arm
        if arm not in {"full", "data_no_fit_gate", "data_synthetic"}:
            return
        if not (folder / "selection.json").exists():
            return
        base = self.out / "artifacts" / task / f"rep{seed}"
        split = read_json(base / ("split-full.json" if arm == "full" else f"split-{arm}.json"))
        items = split["train"] + split["validation"] + [i for b in split["acceptance"] for i in b]
        sample = random.Random(seed+1910).sample(items, self.cfg["quality_audit_size"])
        judgments = []
        for start in range(0, len(sample), 5):
            shown = [{"id": x["id"], "input": x["input"], "answers": x["answers"]}
                     for x in sample[start:start+5]]
            # No source, condition, or model-performance labels are shown.
            response = self.session.chat(f"quality/{task}/{seed}/{digest(shown)}",
                [{"role": "user", "content": "Audit these practice items for the user's task: " +
                  self.cfg["tasks_config"][task]["prompt"] +
                  "\nReturn JSON array [{\"id\":...,\"input_fits\":true|false,"
                  "\"reference\":\"supported\"|\"incorrect\"|\"uncertain\",\"reason\":...}]. "
                  "For factual answers without evidence, use uncertain unless you can justify "
                  "the answer. Do not infer correctness from confidence or answer format.\n" +
                  json.dumps(shown, ensure_ascii=False)}], actor="author", max_tokens=3000)
            judgments.append({"items": shown, "response": response})
        write_json(folder / "quality-audit.json", {"type": "blinded LLM audit",
            "model": self.cfg["reflector_model"], "not_human_verified": True,
            "batches": judgments})

    def run(self):
        # All adaptive work precedes every diagnostic audit and target test.
        for seed in self.cfg["seeds"]:
            for task in self.cfg["tasks"]:
                self.progress(stage="prepare", task=task, seed=seed)
                try:
                    base, demos, spec, full = self.prepare(task, seed)
                except AcquisitionFailure as exc:
                    write_json(self.out / "failures" / f"{task}-{seed}-prepare.json",
                               {"stage": "prepare", "reason": str(exc)})
                    continue
                # Do the four gate controls before potentially costly synthesis.
                order = ["full", "accept_fresh_gain", "accept_reused_stat", "accept_reused_gain",
                         "data_no_fit_gate", "data_synthetic", "examples_1", "examples_4", "examples_16"]
                for arm in order:
                    try:
                        arm_spec, split = self.arm_data(task, seed, arm, base, demos, spec, full)
                        self.optimize(task, seed, arm, arm_spec, split)
                    except AcquisitionFailure as exc:
                        write_json(self.out / "failures" / f"{task}-{seed}-{arm}.json",
                                   {"stage": "acquisition", "reason": str(exc)})
        self.progress(stage="terminal_evaluation")
        for row in run_plan(self.cfg):
            task, seed, arm = row["task"], row["seed"], row["arm"]
            self.progress(stage="audit_and_test", task=task, seed=seed, arm=arm)
            self.terminal(task, seed, arm)
            self.quality_audit(task, seed, arm)
        for seed in self.cfg["seeds"]:
            for task in self.cfg["tasks"]:
                for k in self.cfg["example_counts"]:
                    self.progress(stage="fewshot", task=task, seed=seed, examples=k)
                    self.fewshot(task, seed, k)
        report(self.out, self.cfg)
        result = status(self.out, self.cfg)
        self.progress(stage="complete_with_acquisition_failures" if result["failures"] else "complete",
                      **result)


def status(out, cfg):
    plan = run_plan(cfg)
    optimized = sum((out / "runs" / r["task"] / f"rep{r['seed']}" / r["arm"] /
                     "selection.json").exists() for r in plan)
    evaluated = sum((out / "runs" / r["task"] / f"rep{r['seed']}" / r["arm"] /
                     "evaluation.json").exists() for r in plan)
    return {"optimization_total": len(plan), "optimized": optimized,
            "evaluated": evaluated, "fewshot_completed": len(list((out / "fewshot").glob("*/*/*.json"))),
            "failures": len(list((out / "failures").glob("*.json")))}


def report(out, cfg):
    import csv
    import statistics
    rows = []
    for run in run_plan(cfg):
        path = out / "runs" / run["task"] / f"rep{run['seed']}" / run["arm"] / "evaluation.json"
        if not path.exists():
            continue
        r = read_json(path)
        accepts = [a for a in r["audit"] if a["accepted"]]
        rows.append({**run, "test_score": r["target"]["skill"]["score"],
            "seed_test_score": r["target"]["seed_skill"]["score"],
            "proxy_gain": r["selection"]["validation_score"]-r["selection"]["seed_validation_score"],
            "test_gain": r["target"]["skill"]["score"]-r["target"]["seed_skill"]["score"],
            "accepted_edits": len(accepts),
            "accepted_negative_audit": (sum(a["audit"]["gain"] < 0 for a in accepts)/len(accepts)
                                        if accepts else None)})
    write_json(out / "results.json", rows)
    if rows:
        with (out / "results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        aggregated = []
        for task in cfg["tasks"]:
            for arm in ARMS:
                scores = [r["test_score"] for r in rows if r["task"] == task and r["arm"] == arm]
                if scores:
                    aggregated.append({"task": task, "arm": arm, "n_runs": len(scores),
                        "mean": statistics.mean(scores),
                        "std": statistics.stdev(scores) if len(scores) > 1 else None})
        write_json(out / "aggregate.json", aggregated)
        figures(out, rows)
    print(json.dumps(status(out, cfg)), flush=True)


def figures(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    for arm in ["full", "data_no_fit_gate", "data_synthetic"]:
        subset = [r for r in rows if r["arm"] == arm]
        if subset:
            ax.scatter([100*r["proxy_gain"] for r in subset],
                       [100*r["test_gain"] for r in subset], label=arm)
    ax.axhline(0, color="gray", lw=.7)
    ax.axvline(0, color="gray", lw=.7)
    ax.set(xlabel="Proxy gain over seed (percentage points)",
           ylabel="Target-test gain over seed (percentage points)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figdir / f"proxy-transfer.{ext}", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), squeeze=False)
    for ax, task in zip(axes[0], ["searchqa", "squad"]):
        for arm in ["full", "accept_fresh_gain", "accept_reused_stat", "accept_reused_gain"]:
            points = []
            for row in rows:
                if row["task"] == task and row["arm"] == arm:
                    path = out / "runs" / task / f"rep{row['seed']}" / arm / "evaluation.json"
                    points.extend(read_json(path)["audit"])
            if points:
                ax.scatter([100*p["acceptance"]["gain"] for p in points],
                           [100*p["audit"]["gain"] for p in points],
                           label=arm, alpha=.45, s=14)
        ax.axhline(0, color="gray", lw=.7)
        ax.axvline(0, color="gray", lw=.7)
        ax.set(title=task, xlabel="Acceptance gain (percentage points)",
               ylabel="Independent audit gain (percentage points)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figdir / f"acceptance-audit.{ext}", dpi=200)
    plt.close(fig)
    import statistics
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), squeeze=False)
    for ax, task in zip(axes[0], ["searchqa", "squad"]):
        for method in ["P2S", "Direct few-shot"]:
            xs, ys, errors = [], [], []
            for x, k in enumerate([0, 1, 4, 16]):
                if method == "P2S":
                    arm = "full" if k == 0 else f"examples_{k}"
                    values = [r["test_score"] for r in rows if r["task"] == task and r["arm"] == arm]
                else:
                    values = [read_json(p)["score"] for p in
                              (out / "fewshot" / task).glob(f"rep*/k{k}.json")]
                if values:
                    xs.append(x)
                    ys.append(100*statistics.mean(values))
                    errors.append(100*statistics.stdev(values) if len(values) > 1 else 0)
                    ax.scatter([x]*len(values), [100*v for v in values], s=14, alpha=.5)
            if xs:
                ax.errorbar(xs, ys, yerr=errors, marker="o", capsize=3, label=method)
        ax.set(title=task, xlabel="Number of examples", ylabel="Target score (%)")
        ax.set_xticks(range(4), ["0", "1", "4", "16"])
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(figdir / f"example-count.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["plan", "preflight", "prepare-inputs", "smoke", "launch",
                                        "run", "status", "report", "hf-worker"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/paper_ablations.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/paper-ablations-r2")
    for field in ["dataset", "config", "revision"]:
        ap.add_argument("--hf-"+field, default="")
    ap.add_argument("--hf-seed", type=int, default=0)
    ap.add_argument("--hf-n", type=int, default=8)
    ap.add_argument("--hf-output", type=Path)
    args = ap.parse_args()
    if args.command == "hf-worker":
        hf_worker(args)
        return
    cfg = read_json(args.config)
    out = args.out.resolve()
    if args.command == "plan":
        print(json.dumps({"runs": run_plan(cfg), "count": len(run_plan(cfg)),
                          "pool_size": pool_size(cfg), "audit_size": cfg["audit_size"]}, indent=2))
        return
    if args.command == "status":
        print(json.dumps(status(out, cfg), indent=2))
        progress = out / "progress.json"
        if progress.exists():
            print(json.dumps(read_json(progress), indent=2))
        return
    if args.command == "report":
        report(out, cfg)
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "smoke":
        # Tests local model access only; never substitutes a local author in
        # a scientific run. The calls are outside all experiment artifacts.
        bridge = LLMBridge(solver_config(cfg["solver_base_url"], cfg["solver_model"]),
                           BudgetLedger(out / "smoke-budget.jsonl"))
        response = bridge.chat_text([{"role": "user", "content":
            "What is 2 + 3? Put only the answer inside <answer></answer> tags."}],
            kind="rollout", max_tokens=64, temperature=0.0, seed=0)
        result = {"local_model": cfg["solver_model"], "answer": extract_answer(response),
                  "passed": extract_answer(response) == "5", "included_in_experiment": False}
        write_json(out / "smoke.json", result)
        print(json.dumps(result))
        if not result["passed"]:
            raise SystemExit(1)
        return
    if args.command == "preflight":
        session = Session(out, cfg)
        session.guard()
        print(json.dumps({"solver_models": endpoint_health(cfg["solver_base_url"]),
                           "budget": (read_json(out / "spend-check.json")
                                      if (out / "spend-check.json").exists() else "local author"),
                           "tasks": {t: len(test_inputs(t)) for t in cfg["tasks"]}}))
        return
    if args.command == "launch":
        session = Session(out, cfg)
        session.guard()
        if cfg["solver_model"] not in endpoint_health(cfg["solver_base_url"]):
            raise RuntimeError("target solver does not match the serving endpoint")
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "run",
                   "--config", str(args.config.resolve()), "--out", str(out)]
        with (out / "run.log").open("ab") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, cwd=ROOT)
        receipt = {"pid": proc.pid, "command": command, "started_at": time.time()}
        write_json(out / "process.json", receipt)
        print(json.dumps(receipt))
        return
    if args.command == "prepare-inputs":
        experiment = Experiment(out, cfg)
        for seed in cfg["seeds"]:
            for task in cfg["tasks"]:
                experiment.progress(stage="prepare_examples_and_specs", task=task, seed=seed)
                demos = experiment.demos(task, seed)
                for k in cfg["example_counts"]:
                    experiment.specification(task, seed, k, demos)
        experiment.progress(stage="inputs_prepared", paid_calls=0)
        return
    # One scheduler per output directory. Keep receipt config immutable.
    import fcntl
    lock = (out / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = out / "manifest.json"
    code_hashes = {str(p.relative_to(ROOT)): digest(p.read_text()) for p in
                  [Path(__file__).resolve(), ROOT / "prompt2skill/ablation.py",
                   ROOT / "scripts/closedloop_auto.py", ROOT / "prompt2skill/llm_bridge.py"]}
    benchmark_hashes = {str(p.relative_to(ROOT)): digest(read_json(p)) for p in [
        ROOT / "data/squad-test.json",
        ROOT / "third_party/skillopt_data/searchqa_split/test/items.json",
        ROOT / "third_party/skillopt_data/searchqa_split/train/items.json"]}
    manifest = {"config": cfg, "code": code_hashes, "benchmark_artifacts": benchmark_hashes}
    if receipt.exists() and read_json(receipt) != manifest:
        raise RuntimeError("configuration/code changed; use a new output directory")
    write_json(receipt, manifest)
    experiment = Experiment(out, cfg)
    try:
        experiment.run()
    except BudgetPause as exc:
        experiment.progress(stage="paused_budget", reason=str(exc))
        raise SystemExit(75)
    except Exception as exc:
        # Tracebacks stay in the local run log; do not print HTTP response
        # bodies or keys in status artifacts.
        experiment.progress(stage="failed", error_type=type(exc).__name__)
        import traceback
        print(json.dumps({"error_type": type(exc).__name__, "frames": [
            {"file": f.filename, "line": f.lineno, "function": f.name}
            for f in traceback.extract_tb(exc.__traceback__)]}), flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
