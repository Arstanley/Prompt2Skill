import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import optional_examples_ablation as examples
from prompt2skill.ablation import canonical_item, read_json, write_json


def config():
    return read_json(examples.CONFIG)


def test_authorized_matrix_has_six_optimizations_and_no_extra_replicates():
    cfg = config()
    assert len(examples.plan(cfg)) == 6
    for field, value in [("seeds", [0, 1]), ("example_counts", [0, 1, 4, 16]),
                         ("tasks", ["searchqa", "squad", "spreadsheet"])]:
        with pytest.raises(ValueError, match="authorized"):
            examples.plan({**cfg, field: value})


def test_demo_selection_rejects_test_overlap_and_bad_answer_spans(monkeypatch):
    monkeypatch.setattr(examples.paper, "test_inputs", lambda task: [canonical_item("secret test question", [])])
    demos = [canonical_item(f"different question {i}", ["answer"],
        source="squad/train", context="The answer is here") for i in range(4)]
    examples.validate_demos("squad", demos)
    invalid = copy.deepcopy(demos)
    invalid[0]["input"] = "secret test question"
    with pytest.raises(ValueError, match="test-overlapping"):
        examples.validate_demos("squad", invalid)
    invalid = copy.deepcopy(demos)
    invalid[0]["answers"] = ["not present"]
    with pytest.raises(ValueError, match="full passage"):
        examples.validate_demos("squad", invalid)


def test_spec_receives_complete_nested_input_output_pairs(tmp_path):
    exp = examples.ExampleExperiment.__new__(examples.ExampleExperiment)
    exp.out, exp.cfg = tmp_path, config()
    demos = [canonical_item("full passage " * 90 + str(i), [f"reference answer {i}"]) for i in range(4)]
    seen = []
    spec = dict(task_description="Read a passage", input_desc="passage and question",
        request_language="en", expected_answer_style="short-text", task_type="reading-comprehension",
        seed_skill="Use the provided passage", match_mode="span_exact")
    def chat(key, messages, **kwargs):
        seen.append(messages[0]["content"])
        return json.dumps(spec)
    exp.session = SimpleNamespace(chat=chat)
    for k in [0, 1, 4]:
        exp.specification("squad", 0, k, demos)
    for prompt, k in zip(seen, [0, 1, 4]):
        for i, demo in enumerate(demos):
            assert (demo["input"] in prompt) == (i < k)
            assert (demo["answers"][0] in prompt) == (i < k)


def test_direct_gets_nested_demos_but_p2s_inference_gets_only_skill(tmp_path, monkeypatch):
    exp = examples.ExampleExperiment.__new__(examples.ExampleExperiment)
    exp.out, exp.cfg = tmp_path, config()
    demos = [canonical_item(f"demo question {i}", [f"demo answer {i}"]) for i in range(4)]
    exp.demos = lambda task, seed: demos
    targets = [canonical_item("held-out question", ["target answer"])]
    monkeypatch.setattr(examples.paper, "test_items", lambda *args: targets)
    calls = []
    def evaluate(skill, items, key, **kwargs):
        calls.append((skill, items, kwargs.get("demos", ())))
        return [{"id": items[0]["id"], "ok": True}]
    exp.session = SimpleNamespace(evaluate=evaluate)
    exp.fewshot("squad", 0, 1)
    exp.fewshot("squad", 0, 4)
    folder = tmp_path / "runs/squad/rep0/examples_4"
    write_json(folder / "selection.json", {"skill": "learned skill"})
    exp.terminal("squad", 0, "examples_4")
    assert calls[0][2] == demos[:1]
    assert calls[1][2] == demos
    assert calls[2][0] == "learned skill" and calls[2][2] == ()
    assert all(call[1] == targets for call in calls)


def test_all_skills_are_frozen_before_any_target_evaluation(tmp_path, monkeypatch):
    exp = examples.ExampleExperiment.__new__(examples.ExampleExperiment)
    exp.out, exp.cfg = tmp_path, config()
    events = []
    exp.progress = lambda **kw: None
    exp.measured = lambda task, method, k, stage, fn: fn()
    exp.acquire = lambda task, k, arm: ({}, {})
    def optimize(task, seed, arm, spec, split):
        events.append("optimize")
        write_json(tmp_path / "runs" / task / "rep0" / arm / "selection.json", {})
    exp.optimize = optimize
    exp.terminal = lambda *args: events.append("test")
    exp.fewshot = lambda *args: events.append("direct")
    monkeypatch.setattr(examples, "report", lambda *args: {})
    exp.run()
    assert events[:6] == ["optimize"] * 6
    assert events.count("test") == events.count("direct") == 6
    assert "optimize" not in events[6:]


def test_stage_cost_resume_preserves_prior_calls(tmp_path):
    exp = examples.ExampleExperiment.__new__(examples.ExampleExperiment)
    exp.out = tmp_path
    ledger = tmp_path / "budget.jsonl"
    ledger.write_text(json.dumps({"in_tok": 20, "out_tok": 5, "usd": 0.1}) + "\n")
    exp.session = SimpleNamespace(ledger=SimpleNamespace(path=ledger))
    first = True
    def interrupted():
        nonlocal first
        with ledger.open("a") as handle:
            handle.write(json.dumps({"in_tok": 100, "out_tok": 30, "usd": .2}) + "\n")
        if first:
            first = False
            raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        exp.measured("squad", "P2S", 1, "acquisition", interrupted)
    exp.measured("squad", "P2S", 1, "acquisition", interrupted)
    cost = read_json(tmp_path / "costs/squad/P2S/k1/acquisition.json")
    assert cost["input_tokens"] == 200 and cost["output_tokens"] == 60
    assert cost["ledger_usd"] == .4
