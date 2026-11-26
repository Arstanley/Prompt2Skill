import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from prompt2skill.ablation import (OverlapIndex, best_candidate, canonical_item,
    gate, pool_size, read_json, round_items, run_plan, split_pool)

ROOT = Path(__file__).resolve().parents[1]


def config():
    cfg = read_json(ROOT / "configs/paper_ablations.json")
    return {**cfg, "rounds": 2, "candidates": 2, "initial_train": 4,
            "grow_train": 2, "acceptance_size": 6, "validation_size": 3,
            "audit_size": 3}


def items(n):
    return [canonical_item(f"distinct input {i}", ["yes"]) for i in range(n)]


def test_gate_requires_positive_gain_and_evidence():
    assert not gate([True], [False])["qualifies"]  # one discordance is insufficient
    assert gate([True], [False], statistical=False)["qualifies"]
    assert gate([True]*4, [False]*4)["qualifies"]
    assert not gate([False]*4, [True]*4)["qualifies"]
    assert not gate([True]*4, [True]*4)["qualifies"]
    with pytest.raises(ValueError):
        gate([True], [])
    assert best_candidate([gate([True], [False])]) is None


def test_split_hygiene_and_factorial_controls():
    cfg = config()
    split = split_pool(items(pool_size(cfg, audit=True)), cfg, 3, audit=True)
    blocks = [split["audit"], split["validation"], split["train"], *split["acceptance"]]
    ids = [[it["id"] for it in block] for block in blocks]
    assert len(set(sum(ids, []))) == sum(map(len, ids))
    fresh0 = round_items(split, cfg, 0, "full")
    fresh1 = round_items(split, cfg, 1, "full")
    reused0 = round_items(split, cfg, 0, "accept_reused_stat")
    reused1 = round_items(split, cfg, 1, "accept_reused_stat")
    assert fresh0[1] == reused0[1] == reused1[1]
    assert fresh0[1] != fresh1[1]
    assert fresh1[0] == reused1[0]  # unused acceptance data never enters reflection
    with pytest.raises(ValueError):
        split_pool(items(2), cfg, 0)


def test_run_count_and_shared_control():
    cfg = read_json(ROOT / "configs/paper_ablations.json")
    plan = run_plan(cfg)
    assert len(plan) == 54
    assert len({(r["task"], r["seed"], r["arm"]) for r in plan}) == 54
    assert sum(r["arm"] == "full" for r in plan) == 6
    assert pool_size(cfg) == 1600
    assert pool_size(cfg, audit=True) == 1900


def test_overlap_filter_uses_questions_and_evidence_without_labels():
    passage = " ".join(f"word{i}" for i in range(80))
    heldout = canonical_item("Passage: " + passage + "\nQuestion: Where is the city located?", [],
                             question="Where is the city located?", context=passage)
    block = OverlapIndex([heldout])
    assert block.overlaps(canonical_item("WHERE is the city located!", ["secret"]))
    assert block.overlaps(canonical_item("New question about " + passage, ["different"]))
    assert not block.overlaps(canonical_item("How many apples were purchased?", ["12"]))
    # Reference labels must not affect contamination filtering.
    assert block.overlaps(canonical_item("Where is the city located?", []))


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("paper_ablations", ROOT / "scripts/paper_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_optimizer_keeps_validation_terminal_and_audit_unseen(tmp_path, runner):
    cfg = config()
    split = split_pool(items(pool_size(cfg, audit=True)), cfg, 0, audit=True)
    events = []

    def evaluate(skill, batch, key, **kwargs):
        events.append((key, {i["id"] for i in batch}))
        return [{"id": i["id"], "ok": skill == "good", "prediction": "yes",
                 "response": "yes"} for i in batch]

    exp = runner.Experiment.__new__(runner.Experiment)
    exp.out, exp.cfg = tmp_path, cfg
    exp.session = SimpleNamespace(evaluate=evaluate)
    exp.progress = lambda **kwargs: None
    def propose(*args):
        events.append(("proposal", set()))
        return ["good", "bad"]
    exp.propose = propose
    result = exp.optimize("searchqa", 0, "full", {"seed_skill": "seed", "match_mode": "containment"}, split)
    assert result["skill"] == "good"
    audit_ids = {i["id"] for i in split["audit"]}
    assert all(not (ids & audit_ids) for _, ids in events)
    last_proposal = max(i for i, (key, _) in enumerate(events) if key == "proposal")
    validation_ids = {i["id"] for i in split["validation"]}
    for i, (key, ids) in enumerate(events):
        if ids & validation_ids:
            assert i > last_proposal
            assert key.startswith("selection/")
    count = len(events)
    assert exp.optimize("searchqa", 0, "full",
                        {"seed_skill": "seed", "match_mode": "containment"}, split) == result
    assert len(events) == count  # a resumed completed run never reselects
    with pytest.raises(RuntimeError, match="inputs changed"):
        exp.optimize("searchqa", 0, "full",
                     {"seed_skill": "different seed", "match_mode": "containment"}, split)


def test_score_matches_existing_evaluators(runner):
    assert runner.score("searchqa_containment", ["New-York"], "NewYork")
    assert not runner.score("span_exact", ["New-York"], "NewYork")
    assert runner.score("span_exact", ["The Paris"], "Paris")
    assert runner.extract_answer("reason\n<answer>Paris</answer>") == "Paris"


def test_json_recovery_and_schema_mapping(runner):
    assert runner.parse_json('```json\n{"x":1}\n```') == {"x": 1}
    with pytest.raises(ValueError, match="response type"):
        runner.parse_json('[{"x":1}]', dict)
    with pytest.raises(ValueError):
        runner.parse_json("no answer")
    source = {"id": "dataset", "revision": "pinned"}
    assert runner.Experiment.map_record({"question": "hi"},
        {"input_columns": ["question"], "output_column": "missing"}, source, 0) is None
    assert runner.Experiment.map_record({"question": "hi", "answer": "hello"},
        {"input_columns": ["question", "answer"], "output_column": "answer"}, source, 0) is None
    row = runner.Experiment.map_record({"question": "What is this?", "answer": ["test"]},
        {"input_columns": ["question"], "output_column": "answer"}, source, 0)
    assert row["answers"] == ["test"]
    assert row["source_revision"] == "pinned"


def test_item_fit_accepts_aggregate_or_all_item_judgments(runner):
    spec = {"request_language": "en", "expected_answer_style": "short-text",
            "task_type": "reading-comprehension"}
    facts = {"item_language": "en", "item_answer_style": "short-text",
             "item_task_type": "reading-comprehension", "input_complete": True}
    assert runner.source_fits(spec, facts, 3)
    assert runner.source_fits(spec, [facts]*3, 3)
    # This list response previously crashed the live acquisition worker.
    assert not runner.source_fits(spec, [{**facts, "item_language": "ko"}]*3, 3)
    assert not runner.source_fits(spec, [facts, facts, {**facts, "input_complete": False}], 3)
    for malformed in ([], [facts, facts], None, {**facts, "item_task_type": []}):
        assert not runner.source_fits(spec, malformed, 3)


def test_spec_rejects_internally_incompatible_metric_and_style(runner):
    spec = dict(task_description="task", input_desc="input", request_language="en",
                expected_answer_style="short-text", task_type="reading-comprehension",
                seed_skill="seed", match_mode="span_exact")
    assert runner.valid_spec(spec)
    assert not runner.valid_spec({**spec, "expected_answer_style": "long-text"})
    assert not runner.valid_spec({**spec, "match_mode": "numeric"})
    assert not runner.valid_spec({**spec, "expected_answer_style": []})


def test_discovery_uses_qualified_task_category_filters(tmp_path, runner, monkeypatch):
    import huggingface_hub
    queries = []
    class API:
        def list_datasets(self, **kwargs):
            queries.append(kwargs)
            return [SimpleNamespace(id="safe/source"), SimpleNamespace(id="excluded/searchqa")]
        def dataset_info(self, name):
            return SimpleNamespace(sha="frozen-revision")
    monkeypatch.setattr(huggingface_hub, "HfApi", API)
    exp = runner.Experiment.__new__(runner.Experiment)
    exp.out, exp.cfg = tmp_path, config()
    exp.session = SimpleNamespace(chat=lambda *a, **k:
        '{"queries":["quiz"],"tags":["question-answering"]}')
    result = exp.candidates("searchqa", 0, 0, {"task_description": "task"})
    assert queries[0]["filter"] == "task_categories:question-answering"
    assert queries[1]["search"] == "quiz"
    assert result["sources"] == [{"id": "safe/source", "revision": "frozen-revision"}]


def test_paid_calls_fail_closed_on_budget_or_auth_error(tmp_path, runner, monkeypatch):
    import threading
    import proxy_budget_guard
    session = runner.Session.__new__(runner.Session)
    session.out, session.cfg = tmp_path, config()
    called = []
    session.author = SimpleNamespace(cfg=SimpleNamespace(model="paid", vllm_extras=False),
                                      chat=lambda *a, **k: called.append(True))
    session.guard_lock, session.last_guard = threading.Lock(), 0.0
    def invalid():
        raise OSError("do not expose this detail")
    monkeypatch.setattr(proxy_budget_guard, "proxy_reader", lambda: invalid)
    with pytest.raises(runner.BudgetPause, match="lookup failed"):
        session.chat("test", [], actor="author")
    monkeypatch.setattr(proxy_budget_guard, "proxy_reader", lambda: lambda: 1450.0)
    with pytest.raises(runner.BudgetPause, match="ceiling reached"):
        session.chat("test", [], actor="author")
    assert called == []
