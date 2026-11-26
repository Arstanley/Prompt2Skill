"""Qwen3-32B P2S / full-stage Prompt2Model comparison, with frozen public catalogs.

Commands: index, prepare, train --method p2s|p2m, evaluate --method p2s|p2m,
report, run. Uses upstream prompt templates and a modern execution adapter;
the historical hosted retrieval indexes are replaced by a dated HF snapshot.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import fnmatch
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/automl-full-prompt2model"
CONFIG = ROOT / "configs/automl_full_prompt2model.json"
SCOPE = "automl-full-prompt2model-qwen32b-v1"
PYTHON = "/mnt/localssd/bni-venv-serve/bin/python"
UPSTREAM = ROOT / "third_party/baselines/prompt2model/prompt2model"
sys.path.insert(0, str(OUT / "runtime-deps"))
sys.path.insert(0, str(ROOT))
from scripts import automl_budget_sweep as shared

# Reuse the audited optimizer, data exclusion, scorer and training routines.
# All writes and stop checks are redirected to this separately authorized scope.
shared.OUT, shared.CONFIG, shared.SCOPE = OUT, CONFIG, SCOPE
write, freeze, digest = shared.write_json, shared.freeze, shared.digest


def read_scope_authorization(path, scope):
    """Retry transient file replacement/read errors, but never bypass a stop."""
    error = None
    for attempt in range(6):
        try:
            state = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            error = exc
            if attempt < 5:
                time.sleep(0.25 * 2 ** attempt)
            continue
        if scope not in state.get("allowed_campaigns", []):
            raise RuntimeError("Full AutoML campaign is stopped")
        return
    raise RuntimeError("Could not read experiment-control file; campaign paused") from error


def ensure_enabled():
    read_scope_authorization(ROOT / "runs/EXPERIMENTS_STOPPED.json", SCOPE)


shared.ensure_enabled = ensure_enabled


def configuration():
    cfg = json.loads(CONFIG.read_text())
    if cfg["scope"] != SCOPE:
        raise ValueError("Scope mismatch")
    shared.ensure_enabled()
    freeze(OUT / "config.json", cfg)
    return cfg


def template(relative):
    path = UPSTREAM / relative
    spec = importlib.util.spec_from_file_location("automl_template_" + path.parent.name + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def constant(relative, name):
    for node in ast.parse((UPSTREAM / relative).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def blocked_source(row, cfg, kind):
    text = (row["id"] + " " + row.get("description", "")).casefold()
    return any(part in text for part in cfg[f"blocked_{kind}_patterns"])


def catalog(kind, cfg):
    rows = json.loads((OUT / "catalogs" / (kind + "s.json")).read_text())
    return [r for r in rows if not blocked_source(r, cfg, kind)]


def checkpoint(name, revision):
    return OUT / "model-cache" / ("models--" + name.replace("/", "--")) / "snapshots" / revision


def last_json(raw, required=()):
    decoder, values = json.JSONDecoder(), []
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[i:])
            if isinstance(value, dict) and all(k in value for k in required):
                values.append(value)
        except ValueError:
            pass
    if not values:
        raise ValueError("No valid JSON object with required fields")
    return values[-1]


class Client(shared.Client):
    def ask(self, text, kind, *, seed=0, temperature=0, max_tokens=1500):
        return self.complete([{"role": "user", "content": text}], kind=kind,
                             seed=seed, temperature=temperature, max_tokens=max_tokens)

    def json(self, text, kind, required=(), seed=0, temperature=0, max_tokens=1500):
        for attempt in range(3):
            raw = self.ask(text, kind, seed=seed + attempt * 100000,
                           temperature=temperature, max_tokens=max_tokens)
            try:
                return last_json(raw, required)
            except ValueError:
                text += "\nReturn only a JSON object with the required fields."
        raise ValueError(f"Invalid structured response for {kind}")


def index(cfg):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    rows = catalog("dataset", cfg)
    destination = OUT / "catalogs/dataset-vectors.npy"
    manifest = {"rows_sha256": digest(rows), "retriever_revision": cfg["retriever_revision"],
                "pooling": "CLS", "normalized": False, "max_tokens": 400}
    freeze(OUT / "catalogs/embedding-config.json", manifest)
    if destination.exists() and (OUT / "catalogs/dataset-rankings.json").exists() and (OUT / "catalogs/rankings-config.json").exists():
        return
    torch.set_num_threads(4)
    source = checkpoint(cfg["retriever"], cfg["retriever_revision"])
    model = AutoModel.from_pretrained(source, local_files_only=True).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    values = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            shared.ensure_enabled()
            inputs = tokenizer([r["description"] for r in rows[start:start + 32]], padding=True,
                               truncation=True, max_length=400, return_tensors="pt").to("cuda")
            values.append(model(**inputs).last_hidden_state[:, 0].float().cpu().numpy())
            if start % 512 == 0:
                print("DataFinder indexed", start, "/", len(rows), flush=True)
        prompts = []
        for task in cfg["tasks"]:
            directory = OUT / "data" / task
            directory.mkdir(parents=True, exist_ok=True)
            prompts.append(parse_prompt(task, Client(directory, cfg), directory)["Instruction"])
        inputs = tokenizer(prompts, padding=True, truncation=True, max_length=400, return_tensors="pt").to("cuda")
        query = model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()
    matrix = np.concatenate(values)
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, matrix)
    destination.with_suffix(".tmp").replace(destination)
    # Upstream DataFinder queries use the parsed instruction, without demonstrations.
    rankings = {}
    for task, vector in zip(cfg["tasks"], query):
        scores = matrix @ vector
        order = np.argsort(-scores, kind="stable")[:cfg["dataset_retrieval_top_k"]]
        rankings[task] = [{**rows[i], "score": float(scores[i])} for i in order]
    freeze(OUT / "catalogs/dataset-rankings.json", rankings)
    freeze(OUT / "catalogs/rankings-config.json", {"query_source": "parsed Instruction", "queries": prompts})
    print("Dataset retrieval index and rankings frozen.", flush=True)


def parse_prompt(task, client, directory):
    path = directory / "parsed-prompt.json"
    if not path.exists():
        request = template("prompt_parser/instr_parser_prompt.py").construct_prompt_for_instruction_parsing(shared.prompt(task))
        spec = client.json(request, "prompt_parsing", ("Instruction", "Demonstrations"))
        if not isinstance(spec["Instruction"], str) or not isinstance(spec["Demonstrations"], str):
            raise ValueError("Parsed prompt fields must be strings")
        # Preserve all user-provided information even if the parser compresses it.
        spec["original_prompt"] = shared.prompt(task)
        spec["verified_demonstrations"] = shared.examples(task)
        freeze(path, spec)
    return json.loads(path.read_text())


def model_retrieval(task, client, cfg, directory, spec):
    from rank_bm25 import BM25Okapi
    import numpy as np
    from huggingface_hub import snapshot_download
    path = directory / "model-retrieval.json"
    if not path.exists():
        prefix = constant("model_retriever/generate_hypothetical_document.py", "PROMPT_PREFIX")
        query = client.ask(prefix + '\nInstruction: "' + spec["Instruction"] + '"\nHypothetical model description:\n',
                           "model_hyde", max_tokens=1500)
        rows = catalog("model", cfg)
        tokenize = lambda s: re.findall(r"\w+", s.casefold())
        bm25 = BM25Okapi([tokenize(r["description"]) for r in rows])
        raw = bm25.get_scores(tokenize(query))
        scores = np.array([float(score) * math.log10(r["downloads"] + 2) for r, score in zip(rows, raw)])
        order = np.argsort(-scores, kind="stable")[:5]
        ranked = [{"id": rows[i]["id"], "revision": rows[i]["revision"], "score": float(scores[i]),
                   "bm25": float(raw[i]), "downloads": rows[i]["downloads"],
                   "weight_bytes": rows[i]["weight_bytes"]} for i in order]
        freeze(path, {"hypothetical_description": query, "ranked": ranked, "selected": ranked[0],
                      "catalog_sha256": digest(rows), "bm25_implementation": "rank-bm25 0.2.2, word tokens, k1=1.5 b=0.75"})
    selected = json.loads(path.read_text())["selected"]
    snapshot_download(selected["id"], revision=selected["revision"], cache_dir=str(OUT / "model-cache"),
                      allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "*.spm"], max_workers=8)
    print(task, "retrieved model:", selected["id"], flush=True)
    return selected


def clean_pair(item, task, blocked):
    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("input", "output")):
        return None
    x, y = item["input"].strip(), item["output"].strip()
    if not x or not y or shared.overlaps(x, blocked):
        return None
    if task == "mconala" and not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", x):
        return None
    if task == "temporal" and y != "N/A" and " == " not in y:
        return None
    return {"input": x, "output": y}


def transformation_rejection_certain(total, evaluated, valid):
    """Reject only when even valid outputs for every remaining row cannot pass."""
    return valid + total - evaluated < math.ceil(total * 2 / 3)


def training_parquet_layout(card, filenames):
    """Use only explicitly declared training files from the pinned dataset card."""
    layouts = {}
    for config in card.get("configs", []):
        files = []
        for entry in config.get("data_files", []):
            if not isinstance(entry, dict) or entry.get("split") != "train":
                continue
            patterns = entry["path"] if isinstance(entry["path"], list) else [entry["path"]]
            for pattern in patterns:
                files.extend(f for f in filenames if f.endswith(".parquet") and fnmatch.fnmatchcase(f, pattern))
        if files:
            layouts[config["config_name"]] = sorted(set(files))
    if not layouts:
        raise RuntimeError("Legacy dataset has no declared Parquet training files")
    return layouts


def dataset_configs(repo, revision):
    from datasets import get_dataset_config_names
    from huggingface_hub import HfApi
    try:
        return sorted(get_dataset_config_names(repo, revision=revision)), None
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" not in str(exc):
            raise
        info = HfApi().dataset_info(repo, revision=revision)
        card = info.card_data.to_dict() if info.card_data else {}
        layout = training_parquet_layout(card, [f.rfilename for f in info.siblings])
        return sorted(layout), layout


def load_training_data(repo, revision, name, layout=None):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    if layout is None:
        return load_dataset(repo, name, revision=revision, split="train", streaming=True)
    # Local files avoid a PyArrow/FSSpec shutdown crash with remote range reads.
    def download(filename):
        return hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                               cache_dir=str(OUT / "dataset-cache"))
    with ThreadPoolExecutor(4) as executor:
        paths = list(executor.map(download, layout[name]))
    return load_dataset("parquet", data_files={"train": paths}, split="train", streaming=True)


class DatasetContentRejection(ValueError):
    """A successfully loaded candidate has no content compatible with the task."""


def generated_data(task, client, cfg, directory, spec, blocked):
    path = directory / "generated.json"
    if path.exists():
        return json.loads(path.read_text())
    make_prompt = template("dataset_generator/prompt_template.py").construct_meta_prompt
    raw_path = directory / "generation-responses.json"
    records = json.loads(raw_path.read_text()) if raw_path.exists() else []
    def aggregate():
        labels = defaultdict(Counter)
        originals = {}
        for record in records:
            pair = clean_pair(record.get("pair"), task, blocked)
            if pair:
                key = shared.canonical(pair["input"])
                labels[key][pair["output"]] += 1
                originals.setdefault(key, pair["input"])
        result = []
        for key, votes in labels.items():
            output = min(votes, key=lambda y: (-votes[y], len(y), y))
            result.append({"input": originals[key], "output": output, "provenance": "synthetic",
                           "label_votes": votes[output]})
        return result
    pairs = aggregate()
    while len(pairs) < cfg["generated_rows"]:
        begin = len(records)
        if begin >= cfg["generation_max_responses"]:
            raise RuntimeError(f"Generation exhausted: {len(pairs)} valid rows")
        rng = random.Random(begin)
        previous = rng.sample(pairs, min(10, len(pairs)))
        request = make_prompt(instruction=spec["Instruction"],
                              high_quality_example_string=shared.prompt(task),
                              low_quality_example_string="\n".join(json.dumps(r, ensure_ascii=False) for r in previous) or "N/A",
                              template_type=["SIMPLE", "MIDDLE", "COMPLEX"][(begin // 20) % 3])
        temperature = 0.5 + 1.2 * min(1, len(pairs) / cfg["generated_rows"])
        def one(i):
            raw = client.ask(request, "data_generation", seed=i + 1000, temperature=temperature, max_tokens=700)
            try:
                pair = last_json(raw, ("input", "output"))
            except ValueError:
                pair = None
            return {"index": i, "pair": pair}
        with ThreadPoolExecutor(cfg["concurrency"]) as executor:
            records.extend(executor.map(one, range(begin, min(begin + 40, cfg["generation_max_responses"]))))
        write(raw_path, records)
        pairs = aggregate()
        print(task, "generated", len(pairs), "clean rows from", len(records), "responses", flush=True)
    freeze(path, pairs[:cfg["generated_rows"]])
    return pairs[:cfg["generated_rows"]]


def dataset_retrieval(task, client, cfg, directory, spec, blocked):
    path = directory / "retrieved.json"
    if path.exists():
        return json.loads(path.read_text())
    ranked = json.loads((OUT / "catalogs/dataset-rankings.json").read_text())[task]
    rerank = template("dataset_retriever/reranking_prompt.py")
    transform = template("dataset_transformer/prompt_template.py")
    candidates = {r["id"]: r for r in ranked}
    records, attempts = [], []
    previous_path = directory / "dataset-retrieval.json"
    previous = json.loads(previous_path.read_text()).get("attempts", []) if previous_path.exists() else []
    for attempt in range(cfg["dataset_max_candidates"]):
        if not candidates or len(records) >= cfg["retrieved_max_rows"]:
            break
        old = next((r for r in previous if r["attempt"] == attempt), None)
        if old and old.get("rejected") == "Transformation failure rate exceeds 1/3" and old.get("selected") in candidates:
            candidates.pop(old["selected"])
            attempts.append(old)
            print(task, "retained completed rejection", attempt, old["selected"], flush=True)
            continue
        descriptions = {name: {"description": r["description"][:1200], "tags": r["tags"][:15]}
                        for name, r in candidates.items()}
        request = rerank.construct_prompt_for_dataset_reranking(spec["Instruction"], shared.prompt(task), descriptions)
        request += '\nReturn only JSON {"name": "one of the listed dataset IDs"}, or {"name": null} if none is relevant.'
        votes = []
        for vote in range(cfg["dataset_retrieval_votes"]):
            answer = client.json(request, "dataset_reranking", ("name",), seed=attempt * 100 + vote,
                                 temperature=0.3, max_tokens=400)
            votes.append(answer["name"] if isinstance(answer["name"], str) and answer["name"] in candidates else None)
        winner = sorted(set(votes), key=lambda n: (-votes.count(n), n is not None, str(n)))[0]
        receipt = {"attempt": attempt, "votes": votes, "selected": winner}
        attempts.append(receipt)
        write(directory / "dataset-retrieval.json", {"ranked": ranked, "attempts": attempts})
        if winner is None:
            break
        chosen = candidates.pop(winner)
        try:
            configs, parquet_layout = dataset_configs(winner, chosen["revision"])
            if len(configs) > 1:
                answer = client.json("Select a dataset configuration relevant to this task. Return JSON {\"name\": name} or null name.\n"
                                     + shared.prompt(task) + "\nDataset: " + winner + "\nConfigs: " + json.dumps(configs[:100]),
                                     "dataset_config", ("name",), max_tokens=400)
                name = answer["name"]
                if name is None:
                    raise DatasetContentRejection("No relevant dataset configuration selected")
                if name not in configs:
                    raise ValueError("No relevant dataset config")
            else:
                name = configs[0]
            receipt["config"] = name
            if parquet_layout is not None:
                receipt["loader"] = {"format": "parquet", "revision": chosen["revision"],
                                     "files": parquet_layout[name], "split": "train"}
            data = load_training_data(winner, chosen["revision"], name, parquet_layout)
            # Reservoir-like buffered shuffle is seeded and only touches the train split.
            raw_rows = []
            for row in data.shuffle(seed=0, buffer_size=1000):
                text = json.dumps(row, ensure_ascii=False, default=str)
                if len(text) > 12000 or shared.overlaps(text, blocked):
                    continue
                # Check individual string fields too, before exposing them to the teacher.
                def strings(value):
                    if isinstance(value, str): yield value
                    elif isinstance(value, dict):
                        for v in value.values(): yield from strings(v)
                    elif isinstance(value, list):
                        for v in value: yield from strings(v)
                if any(shared.overlaps(s, blocked) for s in strings(row)):
                    continue
                raw_rows.append(row)
                if len(raw_rows) >= cfg["retrieved_max_rows"] - len(records):
                    break
            if not raw_rows:
                raise DatasetContentRejection("No rows pass the declared size and overlap filters")
            selected_columns = client.json(template("dataset_retriever/column_selection_prompt.py").construct_prompt_for_column_selection(
                shared.prompt(task), winner, chosen["description"][:2000], json.dumps(list(raw_rows[0])), raw_rows[0]),
                "column_selection", ("input", "output"))
            receipt["columns"] = selected_columns
            # Transformation can map an adjacent task; keep the original row and plan.
            task_description = spec["Instruction"]
            plan = client.ask(transform.construct_prompt_for_plan(task_description, shared.prompt(task), raw_rows[:5]),
                              "transformation_plan", max_tokens=1000)
            raw_path = directory / f"retrieved-source-{attempt}.json"
            freeze(raw_path, {"id": winner, "revision": chosen["revision"], "config": name,
                              "split": "train", "plan": plan, "rows": raw_rows})
            def convert(pair):
                i, row = pair
                raw = client.ask(transform.construct_prompt_for_transform_data(task_description, row, plan, shared.prompt(task)),
                                 "data_transformation", seed=i, max_tokens=700)
                try:
                    result = clean_pair(last_json(raw, ("input", "output")), task, blocked)
                except ValueError:
                    result = None
                if result:
                    result.update(provenance="retrieved_transformed", source=winner,
                                  source_revision=chosen["revision"], source_row_sha256=digest(row))
                return result
            transformed = []
            with ThreadPoolExecutor(cfg["concurrency"]) as executor:
                for begin in range(0, len(raw_rows), 32):
                    batch = list(enumerate(raw_rows))[begin:begin + 32]
                    transformed.extend(executor.map(convert, batch))
                    valid = sum(r is not None for r in transformed)
                    print(task, "transformed", len(transformed), "/", len(raw_rows), "valid", valid, flush=True)
                    if transformation_rejection_certain(len(raw_rows), len(transformed), valid):
                        receipt["stop_reason"] = "Even all remaining rows valid cannot meet the two-thirds threshold"
                        break
            usable = [r for r in transformed if r]
            receipt.update(source_rows=len(raw_rows), evaluated_rows=len(transformed), valid_transforms=len(usable))
            if len(usable) / len(raw_rows) >= 2 / 3:
                records.extend(usable)
            else:
                receipt["rejected"] = "Transformation failure rate exceeds 1/3"
        except DatasetContentRejection as exc:
            receipt["rejected"] = str(exc)
        except Exception as exc:
            receipt["error"] = type(exc).__name__ + ": " + str(exc)[:1000]
        write(directory / "dataset-retrieval.json", {"ranked": ranked, "attempts": attempts})
        print(task, "retrieval attempt", attempt, winner, receipt.get("error", f"{len(records)} rows"), flush=True)
    if not records and any("error" in r for r in attempts):
        raise RuntimeError("Selected datasets could not be processed; inspect dataset-retrieval.json before continuing")
    freeze(path, records[:cfg["retrieved_max_rows"]])
    return records[:cfg["retrieved_max_rows"]]


def prepare(cfg):
    for task in cfg["tasks"]:
        directory = OUT / "data" / task
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "ready.json").exists():
            continue
        client = Client(directory, cfg)
        targets, demos = shared.test_rows(task), shared.examples(task)
        blocked = [shared.canonical(r["input"]) for r in targets + demos]
        freeze(directory / "provenance.json", {"prompt_sha256": digest(shared.prompt(task)),
                "test_ids": [r["id"] for r in targets], "demonstrations": demos,
                "test_source_sha256": digest((ROOT / shared.TASKS[task]["test"]).read_bytes()),
                "catalog_manifest": json.loads((OUT / "catalogs/manifest.json").read_text())})
        spec = parse_prompt(task, client, directory)
        model_retrieval(task, client, cfg, directory, spec)
        retrieved = dataset_retrieval(task, client, cfg, directory, spec, blocked)
        generated = generated_data(task, client, cfg, directory, spec, blocked)
        seen, pool = set(), []
        for row in retrieved + generated:
            key = shared.canonical(row["input"])
            if key not in seen:
                seen.add(key)
                pool.append({**row, "id": "adapt-" + digest(key)[:20]})
        freeze(directory / "pool.json", pool)
        if not (directory / "seed.json").exists():
            seed_spec = client.json(shared.source_constant("SPEC_PROMPT").format(prompt=shared.prompt(task)),
                                    "seed_construction", ("seed_skill",), max_tokens=1800)
            freeze(directory / "seed.json", seed_spec)
        for seed in cfg["seeds"]:
            freeze(directory / f"split-s{seed}-n{len(pool)}.json", shared.partitions(pool, len(pool), seed))
        freeze(directory / "ready.json", {"n": len(pool), "pool_sha256": digest(pool),
                                          "retrieved_rows": len(retrieved), "synthetic_rows": len(generated)})


def task_config(task, cfg):
    chosen = json.loads((OUT / "data" / task / "model-retrieval.json").read_text())["selected"]
    n = json.loads((OUT / "data" / task / "ready.json").read_text())["n"]
    return {**cfg, "student": chosen["id"], "student_revision": chosen["revision"], "budgets": [n],
            "tasks": [task], "budget_unit": "shared retrieved and generated labeled examples, including development"}


def cells(cfg, method):
    for task in cfg["tasks"]:
        local = task_config(task, cfg)
        yield from shared.cells(local, method)


def train(cfg, method):
    for task in cfg["tasks"]:
        local = task_config(task, cfg)
        shared.train(local, method)


def evaluate(cfg, method):
    for other in ("p2s", "p2m"):
        for _, _, _, directory in cells(cfg, other):
            if not (directory / "trained.json").exists():
                raise RuntimeError("All twelve artifacts must be frozen before any target evaluation")
    for task in cfg["tasks"]:
        shared.evaluate(task_config(task, cfg), method)


def report(cfg):
    results = []
    for method in ("p2s", "p2m"):
        for _, _, _, directory in cells(cfg, method):
            results.append(json.loads((directory / "result.json").read_text()))
    latest_training = max(r["training"]["completed_at"] for r in results)
    earliest_evaluation = min(r["completed_at"] - r["inference_wall_seconds"] for r in results)
    if latest_training > earliest_evaluation:
        raise ValueError("Target evaluation began before all adaptation artifacts were frozen")
    validated = []
    for method in ("p2s", "p2m"):
        for task, seed, _, directory in cells(cfg, method):
            prediction_path = directory / "predictions.json"
            records = json.loads(prediction_path.read_text())
            golds = shared.test_rows(task)
            if [r["id"] for r in records] != [r["id"] for r in golds]:
                raise ValueError("Evaluation IDs differ")
            if [r["reference"] for r in records] != [r["output"] for r in golds]:
                raise ValueError("Evaluation references differ")
            score = shared.metric([r["prediction"] for r in records], [r["output"] for r in golds])
            recorded = json.loads((directory / "result.json").read_text())
            if abs(score - recorded["chrf_pp"]) > 1e-9 or digest(prediction_path.read_bytes()) != recorded["prediction_sha256"]:
                raise ValueError("Score or prediction hash differs")
            validated.append({"task": task, "seed": seed, "method": method, "n": len(golds), "chrf_pp": score})
    write(OUT / "results.json", {"config": cfg, "results": results, "completed": len(results), "expected": 12})
    write(OUT / "validation.json", {"passed": True, "checked": validated,
          "latest_training": latest_training, "earliest_evaluation": earliest_evaluation, "at": time.time()})
    plot_env = dict(os.environ)
    plot_env.pop("PYTHONPATH", None)
    plot_env["MPLCONFIGDIR"] = "/tmp/autoskill-automl-mpl"
    subprocess.run(["/usr/bin/python", str(ROOT / "scripts/plot_automl_full_prompt2model.py")],
                   env=plot_env, cwd=ROOT, check=True)
    print("Completed", len(results), "evaluations.", flush=True)


def run(cfg):
    import fcntl
    with (OUT / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = [Path(__file__).resolve(), ROOT / "scripts/automl_full_catalog.py",
                   ROOT / "scripts/automl_budget_sweep.py", ROOT / "scripts/closedloop_auto.py", CONFIG]
        sources += sorted(UPSTREAM.glob("*/prompt_template.py"))
        sources += sorted(UPSTREAM.glob("dataset_retriever/*prompt.py"))
        sources += [UPSTREAM / "prompt_parser/instr_parser_prompt.py",
                    UPSTREAM / "model_retriever/generate_hypothetical_document.py"]
        manifest = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources}
        freeze(OUT / "implementation.json", manifest)
        for source in sources:
            destination = OUT / "source" / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(source.read_bytes())
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TOKENIZERS_PARALLELISM": "false"}
        def child(args, label, wait=True):
            with (OUT / (label + ".log")).open("a") as log:
                proc = subprocess.Popen([PYTHON, "-u", str(Path(__file__).resolve()), *args], cwd=ROOT,
                                        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write(OUT / (label + "-process.json"), {"pid": proc.pid, "args": args})
            if wait and proc.wait():
                raise RuntimeError(label + " failed; inspect log")
            return proc
        try:
            write(OUT / "status.json", {"phase": "preparing", "updated_at": time.time()})
            child(["index"], "index")
            child(["prepare"], "prepare")
            write(OUT / "status.json", {"phase": "adapting", "updated_at": time.time()})
            jobs = [child(["train", "--method", method], "train-" + method, wait=False) for method in ("p2s", "p2m")]
            for job in jobs:
                if job.wait():
                    raise RuntimeError("Adaptation failed; test gate remains closed")
            write(OUT / "status.json", {"phase": "evaluating", "updated_at": time.time()})
            jobs = [child(["evaluate", "--method", method], "eval-" + method, wait=False) for method in ("p2s", "p2m")]
            for job in jobs:
                if job.wait():
                    raise RuntimeError("Evaluation failed")
            report(cfg)
            write(OUT / "status.json", {"phase": "complete", "completed": 12, "updated_at": time.time()})
        except Exception as exc:
            write(OUT / "status.json", {"phase": "failed", "error": str(exc), "updated_at": time.time()})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["index", "prepare", "train", "evaluate", "report", "run"])
    parser.add_argument("--method", choices=["p2s", "p2m"])
    args = parser.parse_args()
    cfg = configuration()
    if args.command in ("train", "evaluate"):
        if not args.method:
            parser.error("--method is required")
        globals()[args.command](cfg, args.method)
    else:
        globals()[args.command](cfg)
