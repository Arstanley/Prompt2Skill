"""Matched BF16 Qwen inference: supervised LoRA versus frozen-model skills.

The overnight driver runs smoke/train/evaluate/report in separate processes.
Only development data choose checkpoints; all adaptations freeze before test.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "runs/automl-matched-backbone"
SOURCE = ROOT / "runs/automl-full-prompt2model"
SCOPE = "automl-matched-backbone-v1"
sys.path.insert(0, str(ROOT))
from scripts import automl_full_prompt2model as full
shared = full.shared
write, freeze, digest = shared.write_json, shared.freeze, shared.digest
MODELS = {
    "32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", SOURCE / "model-cache"),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", ROOT / "runs/optional-examples/model-cache"),
}


def enabled():
    full.read_scope_authorization(ROOT / "runs/EXPERIMENTS_STOPPED.json", SCOPE)
    deadline = CAMPAIGN / "deadline.json"
    if deadline.exists() and time.time() > json.loads(deadline.read_text())["deadline"]:
        raise TimeoutError("Overnight campaign wall-time budget exhausted")


def configuration(backbone):
    cfg = json.loads((ROOT / "configs/automl_matched_backbone.json").read_text())
    name, revision, cache = MODELS[backbone]
    cfg.update(backbone=backbone, solver=name, solver_revision=revision,
               checkpoint=str(cache / ("models--" + name.replace("/", "--")) / "snapshots" / revision))
    return cfg


def setup(backbone):
    enabled()
    cfg = configuration(backbone)
    out = CAMPAIGN / backbone
    out.mkdir(parents=True, exist_ok=True)
    freeze(out / "config.json", cfg)
    freeze(out / "implementation.json", {
        "script_sha256": digest(Path(__file__).read_bytes()),
        "shared_script_sha256": digest((ROOT / "scripts/automl_budget_sweep.py").read_bytes()),
        "versions": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "peft", "accelerate", "sacrebleu"]},
        "original_test_scores_seen": True,
        "test_rule": "No current campaign test evaluation until all twelve adaptation artifacts are frozen.",
        "teacher": "Qwen/Qwen3-32B", "retrieved_training_examples": 0,
        "data_retrieval": "Reuse frozen original discovery outcome, including unsuccessful retrievals.",
        "model_retrieval": "Disabled for this explicitly fixed-backbone variant.",
    })
    for task in cfg["tasks"]:
        target = out / "data" / task
        target.mkdir(parents=True, exist_ok=True)
        for name in ["pool.json", "seed.json", "ready.json", "provenance.json"] + [f"split-s{s}-n1000.json" for s in cfg["seeds"]]:
            payload = json.loads((SOURCE / "data" / task / name).read_text())
            freeze(target / name, payload)
        freeze(target / "prompt.json", {"prompt": shared.prompt(task), "sha256": digest(shared.prompt(task))})
        if backbone == "32b":
            for seed in cfg["seeds"]:
                original = SOURCE / "cells/p2s" / task / f"s{seed}-n1000"
                cell = out / "cells/p2s" / task / f"s{seed}-n1000"
                cell.mkdir(parents=True, exist_ok=True)
                skill = original.joinpath("SKILL.md").read_bytes()
                trained = json.loads(original.joinpath("trained.json").read_text())
                assert digest(skill) == trained["artifact_sha256"]
                destination = cell / "SKILL.md"
                if destination.exists():
                    assert destination.read_bytes() == skill
                else:
                    destination.write_bytes(skill)
                freeze(cell / "trained.json", {**trained, "reused_from": str(original),
                    "inference_backbone": cfg["solver"], "solver_revision": cfg["solver_revision"]})
    shared.OUT, shared.SCOPE, shared.ensure_enabled = out, SCOPE, enabled
    return cfg, out


def messages(task, row, skill=""):
    return [{"role": "system", "content": shared.prompt(task) + "\n\n" + skill +
             "\nReturn the final output inside <answer></answer> tags."},
            {"role": "user", "content": row["input"]}]


def render(tokenizer, task, row, skill=""):
    return tokenizer.apply_chat_template(messages(task, row, skill), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def encode_training(tokenizer, task, rows, cfg):
    encoded = []
    for row in rows:
        prefix = tokenizer(render(tokenizer, task, row), add_special_tokens=False)["input_ids"]
        answer = tokenizer("<answer>" + row["output"] + "</answer>", add_special_tokens=False)["input_ids"]
        answer += [tokenizer.eos_token_id]
        ids = prefix + answer
        if len(ids) > cfg["max_training_tokens"]:
            raise ValueError("Training example exceeds frozen length limit; do not silently truncate")
        encoded.append({"input_ids": ids, "labels": [-100] * len(prefix) + answer})
    return encoded


def collate(rows, tokenizer, device):
    import torch
    size = max(len(r["input_ids"]) for r in rows)
    inputs = torch.full((len(rows), size), tokenizer.pad_token_id, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    attention = torch.zeros_like(inputs)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        inputs[i, :n] = torch.tensor(row["input_ids"])
        labels[i, :n] = torch.tensor(row["labels"])
        attention[i, :n] = 1
    return {"input_ids": inputs.to(device), "attention_mask": attention.to(device), "labels": labels.to(device)}


def load_base(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    enabled()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["checkpoint"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    return model, tokenizer


def attach_lora(base, cfg, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_targets"], bias="none"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name, p in model.named_parameters() if p.requires_grad)
    return model, trainable


def predict(model, tokenizer, task, rows, cfg, skill="", artifact=None):
    import torch
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    predictions, lengths = [], []
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), cfg["eval_batch_size"]):
                enabled()
                batch = rows[start:start + cfg["eval_batch_size"]]
                texts = [render(tokenizer, task, r, skill) for r in batch]
                tokenized = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
                if tokenized.input_ids.shape[1] > cfg["max_input_tokens"]:
                    raise ValueError("Evaluation input exceeds frozen limit; no silent truncation")
                tokenized = tokenized.to(model.device)
                output = model.generate(**tokenized, do_sample=False, num_beams=1,
                    min_length=0, max_new_tokens=cfg["inference_max_output_tokens"],
                    repetition_penalty=1.0, no_repeat_ngram_size=0, use_cache=True,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                generated = output[:, tokenized.input_ids.shape[1]:]
                lengths.extend(int((r != tokenizer.pad_token_id).sum()) for r in generated)
                raw = tokenizer.batch_decode(generated, skip_special_tokens=True)
                predictions.extend(shared.extract_answer(x, task) for x in raw)
                if artifact:
                    write(artifact.with_name(artifact.stem + "-progress.json"),
                          {"completed": len(predictions), "total": len(rows), "at": time.time()})
    finally:
        tokenizer.padding_side = old_side
    if artifact:
        write(artifact, [{"id": r["id"], "prediction": p, "reference": r["output"], "generated_tokens": n}
                         for r, p, n in zip(rows, predictions, lengths)])
    return predictions


def smoke(backbone):
    import torch
    cfg = configuration(backbone)
    out = CAMPAIGN / "preflight" / backbone
    out.mkdir(parents=True, exist_ok=True)
    base, tokenizer = load_base(cfg)
    model, params = attach_lora(base, cfg, 991)
    rows = json.loads((SOURCE / "data/temporal/split-s0-n1000.json").read_text())["reflection"]
    encoded = encode_training(tokenizer, "temporal", rows, cfg)
    encoded.sort(key=lambda r: len(r["input_ids"]), reverse=True)
    batch = collate(encoded[:cfg["microbatch_size"]], tokenizer, model.device)
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    timings, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(4):
        enabled()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        loss = model(**batch).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        optimizer.step()
        torch.cuda.synchronize()
        timings.append(time.monotonic() - start)
        losses.append(float(loss.detach()))
    train_steps = len(cfg["tasks"]) * len(cfg["seeds"]) * cfg["epochs"] * math.ceil(800 / cfg["microbatch_size"])
    report = {"passed": True, "backbone": backbone, "source_sha256": digest(Path(__file__).read_bytes()),
        "microstep_seconds": timings, "losses": losses, "max_sequence_length": batch["input_ids"].shape[1],
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "trainable_parameters": sum(p.numel() for p in params),
        "projected_training_hours": statistics.median(timings[1:]) * train_steps / 3600,
        "selection_data_only": True, "at": time.time()}
    write(out / "smoke.json", report)
    print(json.dumps(report), flush=True)


def train(backbone):
    import torch
    cfg, out = setup(backbone)
    base, tokenizer = load_base(cfg)
    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            enabled()
            cell = out / "cells/p2m" / task / f"s{seed}-n1000"
            cell.mkdir(parents=True, exist_ok=True)
            if (cell / "trained.json").exists():
                continue
            split = shared.load_split(task, seed, 1000)
            freeze(cell / "manifest.json", {"config_sha256": digest(cfg), "split_sha256": digest(split)})
            encoded = encode_training(tokenizer, task, split["reflection"] + split["acceptance"], cfg)
            best, best_epoch, history = -math.inf, 0, []
            started = time.time()
            initial = predict(base, tokenizer, task, split["selection"], cfg,
                              artifact=cell / "dev-epoch0.json")
            best = shared.metric(initial, [r["output"] for r in split["selection"]])
            history.append({"epoch": 0, "development_chrf_pp": best})
            write(cell / "history.json", history)
            model, params = attach_lora(base, cfg, seed)
            optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            microsteps = math.ceil(len(encoded) / cfg["microbatch_size"])
            total = cfg["epochs"] * math.ceil(microsteps / cfg["gradient_accumulation"])
            warmup = max(1, math.ceil(total * cfg["warmup_fraction"]))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                lambda step: min((step + 1) / warmup, max(0.0, (total - step) / max(1, total - warmup))))
            train_seconds = 0.0
            for epoch in range(1, cfg["epochs"] + 1):
                enabled()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.config.use_cache = False
                model.train()
                order = list(range(len(encoded)))
                random.Random(seed * 100 + epoch).shuffle(order)
                losses = []
                optimizer.zero_grad(set_to_none=True)
                epoch_started = time.monotonic()
                for step in range(microsteps):
                    enabled()
                    ids = order[step * cfg["microbatch_size"]:(step + 1) * cfg["microbatch_size"]]
                    batch = collate([encoded[i] for i in ids], tokenizer, model.device)
                    loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite LoRA training loss")
                    group_start = step // cfg["gradient_accumulation"] * cfg["gradient_accumulation"]
                    divisor = min(cfg["gradient_accumulation"], microsteps - group_start)
                    (loss / divisor).backward()
                    losses.append(float(loss.detach()))
                    if (step + 1) % cfg["gradient_accumulation"] == 0 or step + 1 == microsteps:
                        torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    if step % 20 == 0:
                        progress = {"task": task, "seed": seed, "epoch": epoch,
                            "microstep": step + 1, "microsteps": microsteps,
                            "loss": losses[-1], "at": time.time()}
                        write(out / "training-progress.json", progress)
                        print(json.dumps(progress), flush=True)
                torch.cuda.synchronize()
                train_seconds += time.monotonic() - epoch_started
                predictions = predict(model, tokenizer, task, split["selection"], cfg,
                                      artifact=cell / f"dev-epoch{epoch}.json")
                score = shared.metric(predictions, [r["output"] for r in split["selection"]])
                history.append({"epoch": epoch, "loss": statistics.mean(losses), "development_chrf_pp": score})
                if score > best + 1e-10:
                    best, best_epoch = score, epoch
                    model.save_pretrained(cell / "adapter", safe_serialization=True)
                write(cell / "history.json", history)
                print(f"{task} seed={seed} epoch={epoch} dev={score:.4f}", flush=True)
            checkpoint_hash = (digest((cell / "adapter/adapter_model.safetensors").read_bytes())
                               if best_epoch else None)
            write(cell / "trained.json", {"task": task, "method": "p2m", "seed": seed,
                "budget": 1000, "selected_epoch": best_epoch, "development_chrf_pp": best,
                "adapter_sha256": checkpoint_hash, "config_sha256": digest(cfg),
                "split_sha256": digest(split), "base_revision": cfg["solver_revision"],
                "trainable_parameters": sum(p.numel() for p in params),
                "training_seconds": train_seconds, "wall_seconds": time.time() - started,
                "completed_at": time.time(), "history": history})
            # Unload without merging: each seed starts from the identical frozen base.
            base = model.unload()
            del model, params, optimizer, scheduler, batch, loss
            torch.cuda.empty_cache()


def frozen_cells(cfg, out):
    for method in ["p2s", "p2m"]:
        for task in cfg["tasks"]:
            for seed in cfg["seeds"]:
                yield method, task, seed, out / "cells" / method / task / f"s{seed}-n1000"


def evaluate(backbone):
    import torch
    from peft import PeftModel
    cfg, out = setup(backbone)
    cells = list(frozen_cells(cfg, out))
    if any(not (d / "trained.json").exists() for _, _, _, d in cells):
        raise RuntimeError("All twelve adaptations must be frozen before any target evaluation")
    latest = max(json.loads((d / "trained.json").read_text())["completed_at"] for _, _, _, d in cells)
    freeze(out / "evaluation-gate.json", {"latest_adaptation": latest,
        "artifact_hashes": {str(d.relative_to(out)): digest((d / "trained.json").read_bytes()) for _, _, _, d in cells}})
    base, tokenizer = load_base(cfg)
    for method, task, seed, cell in cells:
        if (cell / "result.json").exists():
            continue
        enabled()
        trained = json.loads((cell / "trained.json").read_text())
        skill = cell.joinpath("SKILL.md").read_text() if method == "p2s" else ""
        if method == "p2s":
            assert digest(cell.joinpath("SKILL.md").read_bytes()) == trained["artifact_sha256"]
        adapter = method == "p2m" and trained["selected_epoch"] > 0
        if adapter:
            assert digest((cell / "adapter/adapter_model.safetensors").read_bytes()) == trained["adapter_sha256"]
            model = PeftModel.from_pretrained(base, cell / "adapter", is_trainable=False)
        else:
            model = base
        started = time.time()
        rows = shared.test_rows(task)
        predictions = predict(model, tokenizer, task, rows, cfg, skill=skill,
                              artifact=cell / "predictions.json")
        score = shared.metric(predictions, [r["output"] for r in rows])
        write(cell / "result.json", {"task": task, "method": method, "seed": seed,
            "n": len(rows), "budget": 1000, "chrf_pp": score,
            "backbone": cfg["solver"], "revision": cfg["solver_revision"],
            "training": trained, "prediction_sha256": digest((cell / "predictions.json").read_bytes()),
            "inference_started_at": started, "completed_at": time.time()})
        print(f"TEST {task} {method} seed={seed}: {score:.4f}", flush=True)
        if adapter:
            base = model.unload()
            del model
            torch.cuda.empty_cache()
    for task in cfg["tasks"]:
        cell = out / "controls" / task
        cell.mkdir(parents=True, exist_ok=True)
        if (cell / "result.json").exists():
            continue
        rows = shared.test_rows(task)
        predictions = predict(base, tokenizer, task, rows, cfg, artifact=cell / "predictions.json")
        write(cell / "result.json", {"task": task, "method": "prompt_only", "n": len(rows),
            "chrf_pp": shared.metric(predictions, [r["output"] for r in rows]),
            "prediction_sha256": digest((cell / "predictions.json").read_bytes()), "at": time.time()})


def report(backbone):
    cfg, out = setup(backbone)
    gate = json.loads((out / "evaluation-gate.json").read_text())
    results, checked = [], []
    for method, task, seed, cell in frozen_cells(cfg, out):
        record = json.loads((cell / "result.json").read_text())
        rows = json.loads((cell / "predictions.json").read_text())
        gold = shared.test_rows(task)
        assert [r["id"] for r in rows] == [r["id"] for r in gold]
        assert [r["reference"] for r in rows] == [r["output"] for r in gold]
        assert digest((cell / "trained.json").read_bytes()) == gate["artifact_hashes"][str(cell.relative_to(out))]
        assert digest((cell / "predictions.json").read_bytes()) == record["prediction_sha256"]
        score = shared.metric([r["prediction"] for r in rows], [r["output"] for r in gold])
        assert abs(score - record["chrf_pp"]) < 1e-9
        assert record["inference_started_at"] >= gate["latest_adaptation"]
        results.append(record)
        checked.append({"task": task, "method": method, "seed": seed, "chrf_pp": score})
    controls = []
    for task in cfg["tasks"]:
        cell = out / "controls" / task
        result = json.loads((cell / "result.json").read_text())
        rows = json.loads((cell / "predictions.json").read_text())
        gold = shared.test_rows(task)
        assert [r["id"] for r in rows] == [r["id"] for r in gold]
        assert [r["reference"] for r in rows] == [r["output"] for r in gold]
        assert digest((cell / "predictions.json").read_bytes()) == result["prediction_sha256"]
        score = shared.metric([r["prediction"] for r in rows], [r["output"] for r in gold])
        assert abs(score - result["chrf_pp"]) < 1e-9
        controls.append(result)
    write(out / "results.json", {"config": cfg, "results": results, "controls": controls,
                                  "completed": 12, "expected": 12})
    write(out / "validation.json", {"passed": True, "checked": checked,
        "all_adaptations_frozen_before_current_test": True, "at": time.time()})
    summary = []
    for task in cfg["tasks"]:
        for method in ["p2m", "p2s"]:
            values = [r["chrf_pp"] for r in results if r["task"] == task and r["method"] == method]
            summary.append({"task": task, "method": method, "runs": values,
                            "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)})
    write(out / "summary.json", summary)
    lines = ["# Matched-backbone AutoML results", "", f"Backbone: {cfg['solver']} (BF16), shared by both methods.",
             "Prompt2Model uses LoRA fine-tuning; P2S uses a frozen base with its learned skill.", "",
             "| Dataset | Method | Run 1 | Run 2 | Run 3 | Mean | Sample SD |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary:
        lines.append("| " + row["task"] + " | " + row["method"] + " | " +
                     " | ".join(f"{x:.4f}" for x in row["runs"] + [row["mean"], row["sample_sd"]]) + " |")
    lines += ["", "Plain-Qwen controls: " + "; ".join(f"{r['task']}: {r['chrf_pp']:.4f}" for r in controls), "",
        "All twelve scores and the two controls were recomputed from saved predictions. "
        "Both methods use identical initial backbone revisions, task descriptions, demonstrations, data pools, "
        "development partitions, greedy decoding and output limits. Checkpoint selection includes the unadapted "
        "base as epoch 0. All selected artifacts were frozen before current test evaluation.", "",
        "This is a fixed-backbone, LoRA Prompt2Model variant, not full-weight tuning or the original model-retrieval "
        "pipeline. The shared Qwen3-32B discovery pool contains 1,000 generated examples per task; retrieval "
        "previously ran but retained no examples. Three adaptation seeds condition on that shared discovery. "
        "Prior benchmark results were seen before this follow-up was designed. "
        "Existing 32B skills are reused and freshly evaluated; an 8B fallback requires newly optimized 8B skills.", "",
        "Selected Prompt2Model epochs: " + "; ".join(f"{r['task']}/seed{r['seed']}: {r['training']['selected_epoch']}" for r in results if r["method"] == "p2m"), "",
        "Figure: ../../../figures/automl_matched_backbone_" + backbone + "/comparison.pdf",
        "Complete provenance: config.json, implementation.json, evaluation-gate.json, validation.json, and cells/."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    shutil.copyfile(out / "REPORT.md", CAMPAIGN / "MORNING_REPORT.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "train", "evaluate", "report"])
    parser.add_argument("--backbone", choices=MODELS, default="32b")
    args = parser.parse_args()
    {"smoke": smoke, "train": train, "evaluate": evaluate, "report": report}[args.command](args.backbone)


if __name__ == "__main__":
    main()
