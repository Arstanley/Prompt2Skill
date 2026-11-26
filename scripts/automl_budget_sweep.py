"""Measured P2S vs modified Prompt2Model training-data-budget sweep.

Commands: prepare, train --method p2s|p2m, evaluate --method p2s|p2m,
report, run. The shared adaptation pool and plan are frozen before training.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/automl-budget-sweep"
CONFIG = ROOT / "configs/automl_budget_sweep.json"
SCOPE = "automl-data-budget-v1"
sys.path.insert(0, str(OUT / "runtime-deps"))
TASKS = {
    "mconala": {"test": "data/mconala-ja-test.json", "input": "intent", "gold": "snippet",
                "prompt": "data/mconala-pe-prompt.txt", "name": "MCoNaLa-ja"},
    "temporal": {"test": "data/temporal-test.json", "input": "sentence", "gold": "target",
                 "prompt": "data/temporal-pe-prompt.txt", "name": "Temporal"},
}


def digest(value) -> str:
    raw = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def freeze(path: Path, value) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen configuration differs: {path}")
    else:
        write_json(path, value)


def ensure_enabled() -> None:
    path = ROOT / "runs/EXPERIMENTS_STOPPED.json"
    if path.exists() and SCOPE not in json.loads(path.read_text()).get("allowed_campaigns", []):
        raise RuntimeError("AutoML budget campaign is stopped")


def config() -> dict:
    cfg = json.loads(CONFIG.read_text())
    if cfg["scope"] != SCOPE:
        raise ValueError("Unexpected experiment scope")
    freeze(OUT / "config.json", cfg)
    return cfg


def canonical(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def trigrams(text: str) -> set[str]:
    return {text[i:i + 3] for i in range(max(0, len(text) - 2))}


def overlaps(text: str, blocked: list[str]) -> bool:
    value = canonical(text)
    a = trigrams(value)
    for other in blocked:
        if value == other:
            return True
        if min(len(value), len(other)) >= 30 and (value in other or other in value):
            return True
        if min(len(value), len(other)) >= 20:
            b = trigrams(other)
            if a and b and len(a & b) / len(a | b) >= 0.85:
                return True
    return False


def parse_json(text: str):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char in "[{":
            try:
                return decoder.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                pass
    raise ValueError("No JSON object or array in response")


def extract_answer(text: str, task: str) -> str:
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    value = (matches[-1] if matches else text).strip()
    if task == "mconala":
        value = re.sub(r"^```(?:python|py)?\s*\n?", "", value)
        value = re.sub(r"\n?```\s*$", "", value)
    return value.strip()


def prompt(task: str) -> str:
    return (ROOT / TASKS[task]["prompt"]).read_text().strip()


def examples(task: str) -> list[dict]:
    return [{"input": a.strip(), "output": b.strip()}
            for a, b in re.findall(r"Input: (.*?)\nOutput: (.*?)(?=\n\nInput:|\Z)", prompt(task), re.S)]


def test_rows(task: str) -> list[dict]:
    spec = TASKS[task]
    rows = json.loads((ROOT / spec["test"]).read_text())
    excluded = set(json.loads((ROOT / "data/mconala-pe-exclude-ids.json").read_text())) if task == "mconala" else set()
    return [{"id": r["id"], "input": r[spec["input"]], "output": r[spec["gold"]]}
            for r in rows if r["id"] not in excluded]


def partitions(pool: list[dict], budget: int, seed: int) -> dict[str, list[dict]]:
    if budget < 20 or budget > len(pool):
        raise ValueError("Invalid adaptation-data budget")
    ordered = list(pool)
    random.Random(seed).shuffle(ordered)
    selected = ordered[:budget]
    # Interleaved roles retain the same role for an item across nested budgets.
    reflection = [r for i, r in enumerate(selected) if i % 10 < 5]
    acceptance = [r for i, r in enumerate(selected) if 5 <= i % 10 < 8]
    selection = [r for i, r in enumerate(selected) if i % 10 >= 8]
    return {"reflection": reflection, "acceptance": acceptance, "selection": selection}


class Client:
    def __init__(self, directory: Path, cfg: dict):
        from openai import OpenAI
        self.cfg = cfg
        self.directory = directory
        self.cache = directory / "calls"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.api = OpenAI(base_url=cfg["solver_url"], api_key="EMPTY", timeout=600, max_retries=3)
        self.lock = threading.Lock()

    def complete(self, messages: list[dict], *, kind: str, seed: int = 0,
                 temperature: float = 0.0, max_tokens: int = 512) -> str:
        ensure_enabled()
        request = dict(model=self.cfg["solver"], messages=messages, seed=seed,
                       temperature=temperature, max_tokens=max_tokens,
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        key = digest(request)
        file = self.cache / f"{key}.json"
        cached = file.exists()
        if cached:
            saved = json.loads(file.read_text())
        else:
            start = time.monotonic()
            response = self.api.chat.completions.create(**request)
            saved = {"request": request, "text": response.choices[0].message.content or "",
                     "usage": response.usage.model_dump(), "finish_reason": response.choices[0].finish_reason,
                     "seconds": time.monotonic() - start}
            write_json(file, saved)
        with self.lock:
            with (self.directory / "budget.jsonl").open("a") as stream:
                stream.write(json.dumps({"ts": time.time(), "kind": kind, "key": key, "cached": cached,
                                         "usage": saved["usage"], "finish_reason": saved["finish_reason"]}) + "\n")
        return saved["text"]


def metric(predictions: list[str], references: list[str]) -> float:
    import sacrebleu
    return sacrebleu.CHRF(word_order=2).corpus_score(predictions, [references]).score


def sentence_scores(predictions: list[str], references: list[str]) -> list[float]:
    import sacrebleu
    scorer = sacrebleu.CHRF(word_order=2)
    return [scorer.sentence_score(p, [g]).score for p, g in zip(predictions, references)]


def infer(client: Client, task: str, skill: str, rows: list[dict], kind: str) -> list[str]:
    system = prompt(task) + "\n\n" + skill + "\nReturn the final output inside <answer></answer> tags."
    def one(row):
        raw = client.complete([{"role": "system", "content": system},
                               {"role": "user", "content": row["input"]}],
                              kind=kind, max_tokens=client.cfg["inference_max_output_tokens"])
        return extract_answer(raw, task)
    with ThreadPoolExecutor(client.cfg["concurrency"]) as executor:
        return list(executor.map(one, rows))


def source_constant(name: str) -> str:
    tree = ast.parse((ROOT / "scripts/closedloop_auto.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def prepare_task(task: str, cfg: dict) -> None:
    directory = OUT / "data" / task
    directory.mkdir(parents=True, exist_ok=True)
    client = Client(directory, cfg)
    target = test_rows(task)
    demos = examples(task)
    if len(demos) != 3 or len(target) != {"mconala": 207, "temporal": 400}[task]:
        raise ValueError("Unexpected demonstration or target split")
    blocked = [canonical(r["input"]) for r in target + demos]
    provenance = {"task": task, "prompt_sha256": digest(prompt(task).encode()),
                  "test_source_sha256": digest((ROOT / TASKS[task]["test"]).read_bytes()),
                  "test_ids_sha256": digest([r["id"] for r in target]), "test_n": len(target),
                  "demonstrations": demos, "config_sha256": digest(cfg)}
    freeze(directory / "provenance.json", provenance)
    pool_path = directory / "pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text())
    else:
        raw_path = directory / "generated_batches.json"
        batches = json.loads(raw_path.read_text()) if raw_path.exists() else []
        pool, seen = [], set()
        def absorb(items):
            if not isinstance(items, list):
                return
            for row in items:
                if not isinstance(row, dict) or not isinstance(row.get("input"), str) or not isinstance(row.get("output"), str):
                    continue
                x, y = row["input"].strip(), row["output"].strip()
                key = canonical(x)
                if not x or not y or key in seen or overlaps(x, blocked):
                    continue
                if task == "mconala" and not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", x):
                    continue
                if task == "temporal" and y != "N/A" and " == " not in y:
                    continue
                seen.add(key)
                pool.append({"id": "synth-" + digest(x.encode())[:20], "input": x, "output": y})
        for batch in batches:
            absorb(batch["items"])
        while len(pool) < cfg["pool_size"]:
            ensure_enabled()
            begin = len(batches)
            if begin >= cfg["generation_max_calls"]:
                raise RuntimeError(f"Could only construct {len(pool)} clean {task} examples")
            def make(index):
                rng = random.Random(index + 7241)
                previous = rng.sample(pool, min(5, len(pool)))
                request = ("Create diverse, objectively answerable synthetic training examples for this task.\n"
                           + prompt(task) + "\n\nMatch the demonstration output convention exactly. "
                           "Use fresh inputs and varied operations/expressions, not paraphrases of the demonstrations. "
                           "Verify each answer before returning it. "
                           + ("Include Python standard library, NumPy, pandas, strings, containers, and file/text operations. "
                              if task == "mconala" else
                              "Vary absolute and relative dates, times, durations, multiple expressions, and sentences with no temporal expression. Preserve exact expression text. ")
                           + f"Batch identifier {index}. Avoid repeating these previous inputs:\n"
                           + json.dumps([r["input"] for r in previous], ensure_ascii=False)
                           + f"\nReturn exactly {cfg['generation_batch_size']} JSON objects in an array, "
                           'each with keys "input" and "output". No commentary.')
                raw = client.complete([{"role": "user", "content": request}], kind="data_generation",
                                      seed=index, temperature=0.7 + (index % 4) * 0.15, max_tokens=3500)
                try:
                    items = parse_json(raw)
                except ValueError:
                    items = []
                return {"index": index, "items": items}
            stop = min(begin + cfg["generation_concurrency"], cfg["generation_max_calls"])
            with ThreadPoolExecutor(cfg["generation_concurrency"]) as executor:
                new = list(executor.map(make, range(begin, stop)))
            for batch in new:
                batches.append(batch)
                absorb(batch["items"])
            write_json(raw_path, batches)
            print(f"[prepare {task}] {len(pool)} clean examples from {len(batches)} generation calls", flush=True)
        pool = pool[:cfg["pool_size"]]
        freeze(pool_path, pool)
    seed_path = directory / "seed.json"
    if not seed_path.exists():
        raw = client.complete([{"role": "user", "content": source_constant("SPEC_PROMPT").format(prompt=prompt(task))}],
                              kind="seed_construction", temperature=0.0, max_tokens=1500)
        spec = parse_json(raw)
        if not isinstance(spec, dict) or not isinstance(spec.get("seed_skill"), str):
            raise ValueError("Failed to construct initial skill")
        freeze(seed_path, spec)
    for seed in cfg["seeds"]:
        for budget in cfg["budgets"]:
            split = partitions(pool, budget, seed)
            freeze(directory / f"split-s{seed}-n{budget}.json", split)
    freeze(directory / "ready.json", {"pool_sha256": digest(pool), "seed_sha256": digest(json.loads(seed_path.read_text())),
                                      "n": len(pool), "provenance_sha256": digest(provenance)})


def prepare(cfg: dict) -> None:
    ensure_enabled()
    for task in cfg["tasks"]:
        prepare_task(task, cfg)
    print("Shared pools and all nested splits are frozen.", flush=True)


def cells(cfg: dict, method: str):
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            for budget in cfg["budgets"]:
                yield task, seed, budget, OUT / "cells" / method / task / f"s{seed}-n{budget}"


def load_split(task: str, seed: int, budget: int) -> dict:
    directory = OUT / "data" / task
    if not (directory / "ready.json").exists():
        raise RuntimeError(f"Shared data not ready for {task}")
    split = json.loads((directory / f"split-s{seed}-n{budget}.json").read_text())
    ids = [row["id"] for values in split.values() for row in values]
    if len(ids) != budget or len(set(ids)) != budget:
        raise ValueError("Adaptation budget or split disjointness mismatch")
    return split


def usage(directory: Path) -> dict:
    path = directory / "budget.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    unique = {}
    for row in rows:
        if not row["cached"]:
            unique.setdefault(row["key"], row)
    physical = list(unique.values())
    return {"logical_calls": len(rows), "physical_calls": len(physical),
            "solver_rollouts": sum(r["kind"] in ("reflection_rollout", "acceptance_rollout", "selection_rollout") for r in physical),
            "prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in physical),
            "completion_tokens": sum(r["usage"].get("completion_tokens", 0) for r in physical),
            "length_limited_calls": sum(r["finish_reason"] == "length" for r in physical)}


def train_p2s(task: str, seed: int, budget: int, directory: Path, cfg: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    split = load_split(task, seed, budget)
    seed_spec = json.loads((OUT / "data" / task / "seed.json").read_text())
    initial = seed_spec["seed_skill"]
    manifest = {"task": task, "seed": seed, "budget": budget, "method": "p2s",
                "config_sha256": digest(cfg), "split_sha256": digest(split), "initial_skill_sha256": digest(initial)}
    freeze(directory / "manifest.json", manifest)
    if (directory / "trained.json").exists():
        return
    client = Client(directory, cfg)
    state_path = directory / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "round": 0, "skill": initial, "accepted": {}, "history": []}
    started = time.monotonic()
    for rnd in range(state["round"], cfg["p2s_rounds"]):
        ensure_enabled()
        incumbent = state["skill"]
        train = split["reflection"]
        train_preds = infer(client, task, incumbent, train, "reflection_rollout")
        train_scores = sentence_scores(train_preds, [r["output"] for r in train])
        failing = [dict(r, got=p, score=s) for r, p, s in zip(train, train_preds, train_scores) if s < 100 - 1e-8]
        failing.sort(key=lambda r: r["score"])
        candidates = []
        for j in range(cfg["p2s_candidates"]):
            shown = list(failing[:32])
            random.Random(seed * 10000 + rnd * 100 + j).shuffle(shown)
            failures = "\n".join(f"- input: {r['input']!r}\n  correct: {r['output']!r}; model said: {r['got']!r}"
                                 for r in shown[:8])
            reflection = source_constant("REFLECT").replace("held-out real examples", "synthetic reflection examples")
            request = reflection.format(prompt=prompt(task), input_desc=seed_spec.get("input_desc", ""),
                                        skill=incumbent, score=sum(train_scores) / len(train_scores) / 100,
                                        failures=failures or "No errors in this reflection batch; preserve valid behavior.")
            candidate = client.complete([{"role": "user", "content": request}], kind="reflection",
                                        seed=seed * 10000 + rnd * 100 + j, temperature=0.9,
                                        max_tokens=cfg["p2s_reflector_max_tokens"]).strip()
            if len(candidate) >= 40 and candidate not in candidates:
                candidates.append(candidate)
        fresh = split["acceptance"][rnd::cfg["p2s_rounds"]]
        if not fresh:
            raise ValueError("Empty acceptance batch")
        gold = [r["output"] for r in fresh]
        inc_preds = infer(client, task, incumbent, fresh, "acceptance_rollout")
        inc_scores = sentence_scores(inc_preds, gold)
        best, best_gain, best_stats = incumbent, 0.0, None
        trials = []
        for index, candidate in enumerate(candidates):
            predictions = infer(client, task, candidate, fresh, "acceptance_rollout")
            scores = sentence_scores(predictions, gold)
            wins = sum(a > b + 1e-8 for a, b in zip(scores, inc_scores))
            losses = sum(b > a + 1e-8 for a, b in zip(scores, inc_scores))
            z = (abs(wins - losses) - 1) / math.sqrt(wins + losses) if wins + losses else 0.0
            gain = metric(predictions, gold) - metric(inc_preds, gold)
            trial = {"candidate": index, "wins": wins, "losses": losses, "z": z, "chrf_gain": gain}
            trials.append(trial)
            if wins > losses and z >= cfg["p2s_acceptance_z"] and gain > best_gain:
                best, best_gain, best_stats = candidate, gain, trial
        if best != incumbent:
            state["accepted"][f"round{rnd}"] = best
        state["skill"] = best
        state["round"] = rnd + 1
        state["history"].append({"round": rnd, "reflection_n": len(train), "acceptance_n": len(fresh),
                                 "reflection_chrf_pp": metric(train_preds, [r["output"] for r in train]),
                                 "trials": trials, "accepted": best_stats, "usage": usage(directory)})
        write_json(state_path, state)
        print(f"[P2S {task} n={budget}] round {rnd + 1}/{cfg['p2s_rounds']}, accepted={best_stats is not None}", flush=True)
    choices = {"prompt": "", "seed": initial, **state["accepted"], "final": state["skill"]}
    unique = {}
    for name, skill in choices.items():
        if skill not in unique.values():
            unique[name] = skill
    gold = [r["output"] for r in split["selection"]]
    selection = {name: metric(infer(client, task, skill, split["selection"], "selection_rollout"), gold)
                 for name, skill in unique.items()}
    winner = max(selection, key=lambda name: (selection[name], name == "prompt", name == "seed"))
    artifact = directory / "SKILL.md"
    artifact.write_text(unique[winner])
    write_json(directory / "trained.json", {**manifest, "selected": winner, "selection_chrf_pp": selection,
                "artifact_sha256": digest(artifact.read_bytes()), "wall_seconds": time.monotonic() - started,
                "usage": usage(directory), "completed_at": time.time()})
    print(f"[P2S {task} n={budget}] frozen selected artifact: {winner}", flush=True)


def student_source(cfg: dict) -> Path:
    return OUT / "model-cache" / ("models--" + cfg["student"].replace("/", "--")) / "snapshots" / cfg["student_revision"]


def student_inputs(task: str, rows: list[dict]) -> list[str]:
    return [prompt(task) + "\n\nInput: " + row["input"] + "\nOutput:" for row in rows]


def student_predict(model, tokenizer, task: str, rows: list[dict], cfg: dict) -> list[str]:
    import torch
    model.eval()
    predictions = []
    with torch.inference_mode():
        for begin in range(0, len(rows), cfg["student_batch_size"]):
            ensure_enabled()
            batch = rows[begin:begin + cfg["student_batch_size"]]
            encoded = tokenizer(student_inputs(task, batch), return_tensors="pt", padding=True,
                                truncation=True, max_length=cfg["student_max_input_tokens"]).to(model.device)
            generated = model.generate(**encoded, max_new_tokens=cfg["inference_max_output_tokens"], do_sample=False)
            predictions.extend(extract_answer(s, task) for s in tokenizer.batch_decode(generated, skip_special_tokens=True))
    return predictions


def train_p2m(task: str, seed: int, budget: int, directory: Path, cfg: dict) -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    directory.mkdir(parents=True, exist_ok=True)
    split = load_split(task, seed, budget)
    manifest = {"task": task, "seed": seed, "budget": budget, "method": "p2m",
                "config_sha256": digest(cfg), "split_sha256": digest(split), "student_revision": cfg["student_revision"]}
    freeze(directory / "manifest.json", manifest)
    if (directory / "trained.json").exists():
        return
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable for baseline training")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    source = student_source(cfg)
    model = AutoModelForSeq2SeqLM.from_pretrained(source, local_files_only=True).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    train = split["reflection"] + split["acceptance"]
    inputs = tokenizer(student_inputs(task, train), truncation=True, max_length=cfg["student_max_input_tokens"])
    targets = tokenizer(text_target=[r["output"] for r in train], truncation=True, max_length=cfg["student_max_output_tokens"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["student_learning_rate"],
                                 weight_decay=cfg["student_weight_decay"])
    steps = cfg["student_epochs"] * math.ceil(len(train) / cfg["student_batch_size"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / steps))
    best, best_epoch, history = -math.inf, None, []
    started = time.monotonic()
    train_seconds = 0.0
    for epoch in range(cfg["student_epochs"]):
        ensure_enabled()
        model.train()
        indices = list(range(len(train)))
        random.Random(seed * 100 + epoch).shuffle(indices)
        losses = []
        epoch_start = time.monotonic()
        for begin in range(0, len(indices), cfg["student_batch_size"]):
            ensure_enabled()
            batch_ids = indices[begin:begin + cfg["student_batch_size"]]
            encoded = tokenizer.pad([{k: inputs[k][i] for k in inputs} for i in batch_ids],
                                    return_tensors="pt").to("cuda")
            length = max(len(targets["input_ids"][i]) for i in batch_ids)
            labels = torch.full((len(batch_ids), length), -100, dtype=torch.long, device="cuda")
            for row, index in enumerate(batch_ids):
                tokens = targets["input_ids"][index]
                labels[row, :len(tokens)] = torch.tensor(tokens, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = model(**encoded, labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        train_seconds += time.monotonic() - epoch_start
        predictions = student_predict(model, tokenizer, task, split["selection"], cfg)
        score = metric(predictions, [r["output"] for r in split["selection"]])
        history.append({"epoch": epoch + 1, "mean_training_loss": sum(losses) / len(losses), "selection_chrf_pp": score})
        if score > best:
            best, best_epoch = score, epoch + 1
            model.save_pretrained(directory / "model", safe_serialization=True)
            tokenizer.save_pretrained(directory / "model")
        write_json(directory / "training_history.json", history)
        print(f"[P2M {task} n={budget}] epoch {epoch + 1}, dev ChrF++={score:.2f}", flush=True)
    write_json(directory / "trained.json", {**manifest, "selected_epoch": best_epoch,
                "selection_chrf_pp": best, "train_examples": len(train),
                "selection_examples": len(split["selection"]), "epochs": cfg["student_epochs"],
                "training_gpu_seconds": train_seconds, "wall_seconds": time.monotonic() - started,
                "dtype": str(model.dtype), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "model_sha256": digest((directory / "model/model.safetensors").read_bytes()),
                "completed_at": time.time()})
    del model, optimizer, scheduler
    torch.cuda.empty_cache()


def train(cfg: dict, method: str) -> None:
    function = train_p2s if method == "p2s" else train_p2m
    for task, seed, budget, directory in cells(cfg, method):
        ensure_enabled()
        function(task, seed, budget, directory, cfg)
    print(f"All {method} artifacts frozen; no benchmark evaluation performed yet.", flush=True)


def evaluate(cfg: dict, method: str) -> None:
    # A global gate prevents early test feedback while any method is adapting.
    for other in ("p2s", "p2m"):
        for _, _, _, directory in cells(cfg, other):
            if not (directory / "trained.json").exists():
                raise RuntimeError("Every method/budget artifact must be frozen before test evaluation")
    for task, seed, budget, directory in cells(cfg, method):
        ensure_enabled()
        trained = json.loads((directory / "trained.json").read_text())
        result_path = directory / "result.json"
        if result_path.exists():
            continue
        rows = test_rows(task)
        prediction_path = directory / "predictions.json"
        started = time.monotonic()
        if prediction_path.exists():
            records = json.loads(prediction_path.read_text())
            if [r["id"] for r in records] != [r["id"] for r in rows]:
                raise ValueError("Cached prediction ID mismatch")
            predictions = [r["prediction"] for r in records]
        elif method == "p2s":
            artifact = directory / "SKILL.md"
            if digest(artifact.read_bytes()) != trained["artifact_sha256"]:
                raise ValueError("Selected skill changed")
            predictions = infer(Client(directory / "test", cfg), task, artifact.read_text(), rows, "test_rollout")
        else:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            torch.set_num_threads(4)
            if digest((directory / "model/model.safetensors").read_bytes()) != trained["model_sha256"]:
                raise ValueError("Selected student weights changed")
            model = AutoModelForSeq2SeqLM.from_pretrained(directory / "model", local_files_only=True).to("cuda")
            tokenizer = AutoTokenizer.from_pretrained(directory / "model", local_files_only=True)
            predictions = student_predict(model, tokenizer, task, rows, cfg)
            del model
            torch.cuda.empty_cache()
        if len(predictions) != len(rows):
            raise ValueError("Incomplete predictions")
        write_json(prediction_path, [{"id": r["id"], "prediction": p, "reference": r["output"]}
                                    for r, p in zip(rows, predictions)])
        result = {"task": task, "method": method, "seed": seed, "budget": budget,
                  "budget_unit": cfg["budget_unit"], "n": len(rows),
                  "chrf_pp": metric(predictions, [r["output"] for r in rows]),
                  "training": trained, "prediction_sha256": digest(prediction_path.read_bytes()),
                  "inference_wall_seconds": time.monotonic() - started, "completed_at": time.time()}
        import sacrebleu
        result["sacrebleu_version"] = sacrebleu.__version__
        write_json(result_path, result)
        print(f"[test {method} {task} n={budget}] ChrF++={result['chrf_pp']:.2f}", flush=True)


def report(cfg: dict) -> None:
    rows = []
    for method in ("p2s", "p2m"):
        for _, _, _, directory in cells(cfg, method):
            path = directory / "result.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
    expected = len(cfg["tasks"]) * len(cfg["seeds"]) * len(cfg["budgets"]) * 2
    write_json(OUT / "results.json", {"config": cfg, "completed": len(rows), "expected": expected, "results": rows})
    lines = ["# AutoML training-data-budget sweep", "", f"Completed evaluations: {len(rows)}/{expected}.", "",
             "One seed per point. Shared synthetic data and demonstrations; Qwen3-8B skills versus modified Flan-T5-base fine-tuning.", "",
             "| Task | Labeled examples | P2S ChrF++ | Modified Prompt2Model ChrF++ |", "|---|---:|---:|---:|"]
    for task in cfg["tasks"]:
        for budget in cfg["budgets"]:
            values = {r["method"]: f"{r['chrf_pp']:.2f}" for r in rows if r["task"] == task and r["budget"] == budget}
            lines.append(f"| {TASKS[task]['name']} | {budget} | {values.get('p2s', 'pending')} | {values.get('p2m', 'pending')} |")
    (ROOT / "paper/automl_budget_results.md").write_text("\n".join(lines) + "\n")
    print(f"Reported {len(rows)}/{expected} measured points", flush=True)


def live_record(path: Path) -> bool:
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    proc = Path("/proc") / str(record["pid"]) / "cmdline"
    return proc.exists() and proc.read_bytes().rstrip(b"\0").decode().split("\0") == record["command"]


def run(cfg: dict) -> None:
    import fcntl
    import signal
    lock = (OUT / ".supervisor.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    def status(phase, **extra):
        write_json(OUT / "status.json", {"phase": phase, "updated_at": time.time(), "started_at": started, **extra})
    children = []
    try:
        ensure_enabled()
        status("preparing_data")
        while live_record(OUT / "prepare-process.json"):
            ensure_enabled()
            time.sleep(5)
        prepare(cfg)
        freeze(OUT / "implementation.json", {"runner_sha256": digest(Path(__file__).read_bytes()),
                                             "reflection_source_sha256": digest((ROOT / "scripts/closedloop_auto.py").read_bytes())})
        for phase in ("train", "evaluate"):
            status("training" if phase == "train" else "evaluating")
            children = []
            for method in ("p2s", "p2m"):
                record = OUT / f"{phase}-{method}-process.json"
                if live_record(record):
                    raise RuntimeError(f"Existing worker must be adopted, not duplicated: {record}")
                command = [sys.executable, "-u", str(Path(__file__)), phase, "--method", method]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = "1" if method == "p2m" else "0"
                env["TOKENIZERS_PARALLELISM"] = "false"
                with (OUT / f"{phase}-{method}.log").open("a") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                write_json(record, {"pid": child.pid, "command": command, "started_at": time.time()})
                children.append(child)
            while any(child.poll() is None for child in children):
                ensure_enabled()
                for child in children:
                    if child.poll() not in (None, 0):
                        raise RuntimeError(f"{phase} worker {child.pid} failed with code {child.returncode}")
                time.sleep(5)
            if any(child.returncode for child in children):
                raise RuntimeError(f"{phase} worker failed")
        report(cfg)
        # Training dependencies contain CPython 3.12 extensions; the system
        # plotting interpreter is 3.10 and must use its own installed packages.
        plot_env = {**os.environ, "MPLCONFIGDIR": "/tmp/autoskill-automl-mpl"}
        plot_env.pop("PYTHONPATH", None)
        subprocess.run(["/usr/bin/python", str(ROOT / "scripts/plot_automl_budget_sweep.py")], cwd=ROOT,
                       env=plot_env, check=True)
        status("complete")
        if live_record(OUT / "server-process.json"):
            record = json.loads((OUT / "server-process.json").read_text())
            if os.getpgid(record["pid"]) == record["pid"]:
                os.killpg(record["pid"], signal.SIGTERM)
    except BaseException as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "evaluate", "report", "run"])
    parser.add_argument("--method", choices=["p2s", "p2m"])
    args = parser.parse_args()
    cfg = config()
    if args.command == "prepare":
        prepare(cfg)
    elif args.command == "train":
        if not args.method:
            parser.error("train requires --method")
        train(cfg, args.method)
    elif args.command == "evaluate":
        if not args.method:
            parser.error("evaluate requires --method")
        evaluate(cfg, args.method)
    elif args.command == "report":
        report(cfg)
    elif args.command == "run":
        run(cfg)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
