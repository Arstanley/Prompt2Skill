"""Headless Prompt2Model runner for the cross-table comparison.

Mirrors prompt2model_demo.py's pipeline (parse -> retrieve dataset ->
generate dataset -> retrieve model -> finetune -> predict) but headless,
LLM = GPT-5.5 via the team proxy (their paper used gpt-3.5-turbo; upgrade
favors the baseline). Predictions on OUR cached test sets are written as
jsonl for scoring by our task metric scripts.

Run inside third_party/baselines/p2m-venv.
Usage: run_p2m.py <task: mconala|ecom|entail|temporal|squad> <out_dir>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TASKS = {
    "mconala": {
        "prompt": "I want a model that writes a short Python code snippet "
                  "from a Japanese instruction.",
        "test": ROOT / "data/mconala-ja-test.json",
        "input_key": "intent", "id_key": "id",
    },
    "ecom": {
        "prompt": "I want a model that classifies e-commerce product "
                  "descriptions into one of four categories: Electronics, "
                  "Household, Books, or Clothing & Accessories.",
        "test": ROOT / "data/ecom-test.json",
        "input_key": "text", "id_key": "id",
    },
    "entail": {
        "prompt": "I want a model that decides whether one sentence entails, "
                  "contradicts, or is neutral toward another sentence.",
        "test": ROOT / "data/te-test.json",
        "input_key": None, "id_key": "id",  # composed below
    },
    "temporal": {
        "prompt": "I want a model that finds the time expressions in a "
                  "sentence and normalizes each one to a standard date or "
                  "period, using the document date when needed.",
        "test": ROOT / "data/temporal-test.json",
        "input_key": "sentence", "id_key": "id",
    },
    "squad": {
        "prompt": "I want a model that reads a passage and answers "
                  "questions about it.",
        "test": ROOT / "data/squad-test-inputs.json",
        "input_key": "input", "id_key": "id",
    },
}


def test_inputs(task: str) -> list[dict]:
    cfg = TASKS[task]
    rows = json.loads(Path(cfg["test"]).read_text())
    out = []
    for r in rows:
        if task == "entail":
            x = f"Sentence 1: {r['text1']}\nSentence 2: {r['text2']}"
        else:
            x = r[cfg["input_key"]]
        out.append({"id": r[cfg["id_key"]], "input": x})
    return out


def main() -> None:
    task, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TASKS[task]

    # Qwen3 emits <think>...</think> reasoning blocks that Prompt2Model's
    # parsers reject; strip them at the litellm layer (backend shim, not a
    # baseline modification) BEFORE prompt2model binds completion fns.
    import re as _re

    import litellm
    _oc, _oa = litellm.completion, litellm.acompletion

    def _strip(resp):
        try:
            for ch in resp.choices:
                c = ch.message.content
                if c:
                    ch.message.content = _re.sub(
                        r"<think>.*?</think>", "", c, flags=_re.S).strip()
        except Exception:
            pass
        return resp

    def _nothink(k):
        msgs = k.get("messages")
        if msgs and isinstance(msgs[-1].get("content"), str) \
                and msgs[-1].get("role") == "user":
            msgs[-1]["content"] = msgs[-1]["content"] + " /no_think"
        return k

    def _comp(*a, **k):
        return _strip(_oc(*a, **_nothink(k)))

    async def _acomp(*a, **k):
        return _strip(await _oa(*a, **_nothink(k)))

    litellm.completion, litellm.acompletion = _comp, _acomp

    from prompt2model.utils import api_tools
    from prompt2model.utils.api_tools import APIAgent
    api_tools.default_api_agent = APIAgent(
        model_name="openai/" + os.environ.get("P2M_LLM", "gpt-5.5"),
        api_base=os.environ["OPENAI_BASE_URL"], max_tokens=4000)

    from prompt2model.prompt_parser import (PromptBasedInstructionParser,
                                            TaskType)
    prompt_spec = PromptBasedInstructionParser(
        task_type=TaskType.TEXT_GENERATION)
    prompt_spec.parse_from_prompt(cfg["prompt"])
    print("[p2m] instruction:", prompt_spec.instruction[:200], flush=True)

    import datasets as _hf
    gen_dir = out_dir / "generated_dataset"
    if gen_dir.exists():
        dataset = _hf.load_from_disk(str(gen_dir))
        print(f"[p2m] resumed {len(dataset)} generated examples", flush=True)
    else:
        from prompt2model.dataset_generator.base import DatasetSplit
        from prompt2model.dataset_generator.prompt_based import (
            PromptBasedDatasetGenerator)
        generator = PromptBasedDatasetGenerator(
            initial_temperature=0.4, max_temperature=1.4,
            responses_per_request=3)
        dataset = generator.generate_dataset_split(
            prompt_spec, 1000, split=DatasetSplit.TRAIN)
        dataset.save_to_disk(gen_dir)
    print(f"[p2m] generated {len(dataset)} examples", flush=True)

    import datasets as hfds
    dataset = dataset.filter(
        lambda r: r["input_col"] not in ("N/A", "", None)
        and r["output_col"] not in ("N/A", "", None))
    print(f"[p2m] {len(dataset)} usable examples", flush=True)

    from prompt2model.model_trainer.generate import GenerationModelTrainer
    trainer = GenerationModelTrainer(
        "google/flan-t5-base", has_encoder=True,
        executor_batch_size=16, tokenizer_max_length=1024,
        sequence_max_length=1280)
    args_output = out_dir / "trained"
    trained_model, trained_tokenizer = trainer.train_model(
        {"output_dir": str(args_output), "num_train_epochs": 3,
         "per_device_train_batch_size": 16, "evaluation_strategy": "no"},
        training_datasets=[hfds.Dataset.from_dict(
            {"model_input": dataset["input_col"],
             "model_output": dataset["output_col"]})],
    )
    trained_model.save_pretrained(out_dir / "final_model")
    trained_tokenizer.save_pretrained(out_dir / "final_model")
    print("[p2m] trained; predicting", flush=True)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trained_model.to(device).eval()
    rows = test_inputs(task)
    preds = []
    B = 32
    for i in range(0, len(rows), B):
        batch = rows[i:i + B]
        enc = trained_tokenizer(
            [r["input"] for r in batch], return_tensors="pt", padding=True,
            truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            gen = trained_model.generate(**enc, max_new_tokens=256)
        for r, g in zip(batch, gen):
            preds.append({"id": r["id"],
                          "pred": trained_tokenizer.decode(
                              g, skip_special_tokens=True)})
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[p2m] wrote {len(preds)} predictions -> "
          f"{out_dir/'predictions.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
