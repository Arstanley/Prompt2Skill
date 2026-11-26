"""Correct only BART's inherited minimum output length for the AutoML comparison.

This is a documented post-run implementation correction, not a parameter
search. Retrain all three Temporal student seeds and select checkpoints
using its original beam/repetition settings with no minimum length before test evaluation.
Previously frozen P2S and MCoNaLa artifacts remain unchanged.
"""
from pathlib import Path
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import automl_full_prompt2model as full

SOURCE = full.OUT
OUT = ROOT / "runs/automl-full-prompt2model-minlength-correction"
shared = full.shared
DECODE = {"do_sample": False, "min_length": 0, "min_new_tokens": 0}



def predict(model, tokenizer, task, rows, cfg):
    import torch
    model.eval()
    result = []
    with torch.inference_mode():
        for begin in range(0, len(rows), cfg["student_batch_size"]):
            full.ensure_enabled()
            batch = rows[begin:begin + cfg["student_batch_size"]]
            encoded = tokenizer(shared.student_inputs(task, batch), return_tensors="pt", padding=True,
                                truncation=True, max_length=cfg["student_max_input_tokens"]).to(model.device)
            outputs = model.generate(**encoded, max_new_tokens=cfg["inference_max_output_tokens"], **DECODE)
            result.extend(shared.extract_answer(s, task) for s in tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return result


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.loads((SOURCE / "config.json").read_text())
    cfg = {**full.task_config("temporal", base), "student_decoding_override": DECODE,
           "correction": "Remove only the inherited summarization minimum output length; preserve BART beam search and repetition controls for development selection and held-out evaluation."}
    full.freeze(OUT / "config.json", cfg)
    full.freeze(OUT / "implementation.json", {
        "correction_sha256": full.digest(Path(__file__).read_bytes()),
        "original_execution_manifest": json.loads((SOURCE / "implementation.json").read_text()),
        "observed_raw_decoding": json.loads((SOURCE / "cells/p2m/temporal/s0-n1000/model/generation_config.json").read_text()),
        "original_test_results_were_seen": True,
        "selection_rule": "Minimal minimum-length correction; three seeds retrained and selected on original development data. No corrected test results used to choose this decoder.",
        "preceding_development_only_trial": json.loads((ROOT / "runs/automl-full-prompt2model-decoding-correction/development-trial-stopped.json").read_text()),
        "decoding_choice_used_development_feedback": True})
    shared.OUT = OUT
    shared.student_predict = predict
    shared.student_source = lambda c: SOURCE / "model-cache" / ("models--" + c["student"].replace("/", "--")) / "snapshots" / c["student_revision"]
    shared.load_split = lambda task, seed, budget: json.loads((SOURCE / "data" / task / f"split-s{seed}-n{budget}.json").read_text())
    return base, cfg


def evaluate(cfg):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    cells = list(shared.cells(cfg, "p2m"))
    if any(not (d / "trained.json").exists() for _, _, _, d in cells):
        raise RuntimeError("All corrected students must finish before corrected target evaluation")
    for task, seed, budget, directory in cells:
        if (directory / "result.json").exists():
            continue
        trained = json.loads((directory / "trained.json").read_text())
        if full.digest((directory / "model/model.safetensors").read_bytes()) != trained["model_sha256"]:
            raise ValueError("Corrected selected checkpoint changed")
        start = time.time()
        torch.set_num_threads(4)
        model = AutoModelForSeq2SeqLM.from_pretrained(directory / "model", local_files_only=True).to("cuda")
        tokenizer = AutoTokenizer.from_pretrained(directory / "model", local_files_only=True)
        gold = shared.test_rows(task)
        predictions = predict(model, tokenizer, task, gold, cfg)
        del model
        torch.cuda.empty_cache()
        path = directory / "predictions.json"
        full.write(path, [{"id": row["id"], "prediction": pred, "reference": row["output"]}
                          for row, pred in zip(gold, predictions)])
        result = {"task": task, "method": "p2m", "seed": seed, "budget": budget,
                  "n": len(gold), "chrf_pp": shared.metric(predictions, [r["output"] for r in gold]),
                  "training": trained, "prediction_sha256": full.digest(path.read_bytes()),
                  "inference_started_at": start, "inference_wall_seconds": time.time() - start,
                  "completed_at": time.time(), "student_decoding_override": DECODE}
        full.write(directory / "result.json", result)
        print("Corrected Temporal baseline seed", seed, "ChrF++", result["chrf_pp"], flush=True)


def report(base, cfg):
    original = json.loads((SOURCE / "results.json").read_text())
    results, checked = [], []
    latest_corrected_training = max(json.loads((d / "trained.json").read_text())["completed_at"]
                                    for _, _, _, d in shared.cells(cfg, "p2m"))
    for old in original["results"]:
        task, method, seed = old["task"], old["method"], old["seed"]
        corrected = task == "temporal" and method == "p2m"
        root = OUT if corrected else SOURCE
        directory = root / "cells" / method / task / f"s{seed}-n1000"
        result = json.loads((directory / "result.json").read_text())
        predictions = json.loads((directory / "predictions.json").read_text())
        gold = shared.test_rows(task)
        assert [r["id"] for r in predictions] == [r["id"] for r in gold]
        assert [r["reference"] for r in predictions] == [r["output"] for r in gold]
        score = shared.metric([r["prediction"] for r in predictions], [r["output"] for r in gold])
        assert abs(score - result["chrf_pp"]) < 1e-9
        assert full.digest((directory / "predictions.json").read_bytes()) == result["prediction_sha256"]
        if corrected:
            assert result["inference_started_at"] >= latest_corrected_training
        result["artifact_directory"] = str(directory)
        result["decoding_corrected"] = corrected
        results.append(result)
        checked.append({"task": task, "method": method, "seed": seed, "n": len(gold), "chrf_pp": score})
    full.write(OUT / "results.json", {"config": base, "decoding_correction": DECODE,
                "results": results, "completed": len(results), "expected": 12,
                "source_experiment": str(SOURCE), "post_run_implementation_correction": True})
    full.write(OUT / "validation.json", {"passed": True, "checked": checked,
               "corrected_students_all_frozen_before_corrected_test": True,
               "unchanged_comparators_reused": 9, "at": time.time()})
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["MPLCONFIGDIR"] = "/tmp/autoskill-automl-mpl"
    code = ("from pathlib import Path; from scripts import plot_automl_full_prompt2model as p; "
            f"p.SOURCE=Path({str(OUT)!r}); p.OUT=Path({str(ROOT / 'figures/automl_full_prompt2model_minlength_corrected')!r}); p.main()")
    subprocess.run(["/usr/bin/python", "-c", code], cwd=ROOT, env=env, check=True)
    rows = []
    for task in ["mconala", "temporal"]:
        for method in ["p2m", "p2s"]:
            scores = [r["chrf_pp"] for r in results if r["task"] == task and r["method"] == method]
            rows.append({"task": task, "method": method, "mean": statistics.mean(scores), "sample_sd": statistics.stdev(scores), "runs": scores})
    full.write(OUT / "summary.json", rows)
    print(json.dumps(rows, indent=2), flush=True)


def main():
    import fcntl
    base, cfg = setup()
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            full.write(OUT / "status.json", {"phase": "training_corrected_temporal", "at": time.time()})
            shared.train(cfg, "p2m")
            full.write(OUT / "status.json", {"phase": "evaluating_corrected_temporal", "at": time.time()})
            evaluate(cfg)
            report(base, cfg)
            full.write(OUT / "status.json", {"phase": "complete", "at": time.time(), "completed": 12})
        except Exception as exc:
            full.write(OUT / "status.json", {"phase": "failed", "error": str(exc), "at": time.time()})
            raise


if __name__ == "__main__":
    main()
