import json
from types import SimpleNamespace

import pytest

from prompt2skill.auto import AutoLoop, _AutoLoop, checked_count, SYNTH, SPEC_PROMPT
from prompt2skill.agents.text_setup import ANSWER_CONTRACT


def test_setup_review_corrects_specification_and_persists(tmp_path):
    loop = AutoLoop.__new__(AutoLoop)
    loop.wd, loop.prompt = tmp_path, "Solve short arithmetic problems."
    candidate = dict(task_description="Compute an answer.", input_desc="An expression.",
                     match_mode="numeric", request_language="en", expected_answer_style="number",
                     task_type="math-problem-solving", seed_skill="Compute the number.")
    loop.state = {"spec": candidate, "skill": "old"}
    (tmp_path / "seed_skill").mkdir()
    reviewed = {"spec": {**candidate, "seed_skill": "Check arithmetic and return the number."},
                "checks": {k: True for k in ("matches_request", "input_components_supported",
                           "type_and_answer_style_consistent", "obeys_answer_contract")}}
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps(reviewed)
    loop.reflect_bridge = SimpleNamespace(chat_text=chat)
    loop.derive_spec()
    assert loop.state["setup_review_complete"]
    assert ANSWER_CONTRACT in loop.state["skill"]
    assert json.loads((tmp_path / "state.json").read_text())["setup_review_complete"]
    loop.derive_spec()
    assert len(calls) == 1
    assert ANSWER_CONTRACT in SPEC_PROMPT and ANSWER_CONTRACT in SYNTH


def test_generation_accumulates_unique_items_and_fails_if_short(tmp_path, monkeypatch):
    loop = AutoLoop.__new__(AutoLoop)
    loop.wd, loop.state = tmp_path, {}
    batches = iter([[{"input": "first", "answers": ["x"]}],
                    [{"input": "first", "answers": ["x"]}, {"input": "second", "answers": ["y"]}]])
    monkeypatch.setattr(_AutoLoop, "synthesize_items", lambda *args: next(batches, []))
    assert len(loop.synthesize_items(2, "")) == 2
    with pytest.raises(RuntimeError, match="Insufficient generated"):
        loop.synthesize_items(1, "")


def test_undersized_retrieval_fails_before_optimization():
    with pytest.raises(RuntimeError, match="Insufficient retrieved"):
        checked_count([], 400, "retrieved")
