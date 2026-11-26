import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def continuation():
    spec = importlib.util.spec_from_file_location("finish_paper_ablations", ROOT / "scripts/finish_paper_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_scope_and_wrapped_judgments(continuation):
    m = continuation
    cfg = m.read_json(ROOT / "configs/paper_ablations.json")
    assert len(m.plan(cfg)) == 36
    assert len({(r["task"], r["seed"], r["arm"]) for r in m.plan(cfg)}) == 36
    assert all(not row["arm"].startswith("examples") for row in m.plan(cfg))
    fact = {"item_language": "en", "item_answer_style": "short-text",
            "item_task_type": "factual-recall", "input_complete": True}
    wrapped = {"items": [fact]*3}
    assert m.valid_facts(wrapped, 3)
    assert m.paper.source_fits({"request_language": "en", "expected_answer_style": "short-text",
                               "task_type": "factual-recall"}, m.fit_rows(wrapped), 3)
    for malformed in (None, {"items": []}, {"items": [fact]*2}, {"items": [None]*3}):
        assert not m.valid_facts(malformed, 3)


def test_frozen_acquisition_cannot_be_recalibrated(tmp_path, continuation):
    m = continuation
    base = tmp_path / "artifacts/squad/rep0"
    original = {"seed_skill": "frozen skill"}
    m.write_json(base / "k0/spec.json", original)
    m.write_json(base / "split-full.json", {"train": []})
    exp = m.Experiment.__new__(m.Experiment)
    exp.out = tmp_path
    exp.session = SimpleNamespace(chat=lambda *a, **k: pytest.fail("must not call a model"))
    assert exp.specification("squad", 0, 0, []) == original
    assert not (base / "calibration-recovery.json").exists()


def test_terminal_evaluation_follows_all_optimization(tmp_path, continuation, monkeypatch):
    m = continuation
    cfg = {"tasks": ["searchqa", "squad"], "seeds": [0, 1]}
    exp = m.Experiment.__new__(m.Experiment)
    exp.out, exp.cfg = tmp_path, cfg
    exp.progress = lambda **kwargs: None
    events = []
    exp.prepare = lambda *a: (None, [], {}, {})
    exp.arm_data = lambda *a: ({}, {})
    exp.optimize = lambda *a: events.append(("optimize", a[:3]))
    exp.terminal = lambda *a: events.append(("terminal", a))
    exp.quality_audit = lambda *a: events.append(("quality", a))
    monkeypatch.setattr(m.paper, "report", lambda *a: None)
    exp.run()
    assert sum(e[0] == "optimize" for e in events) == 24
    assert sum(e[0] == "terminal" for e in events) == 24
    last = max(i for i, e in enumerate(events) if e[0] == "optimize")
    assert all(i > last for i, e in enumerate(events) if e[0] in {"terminal", "quality"})
    assert events[0][1] == ("squad", 0, "full")


def test_synthetic_resume_preserves_cross_batch_deduplication(tmp_path, continuation, monkeypatch):
    m = continuation
    import json
    cfg = m.read_json(ROOT / "configs/paper_ablations.json")
    cfg.update(rounds=1, initial_train=1, acceptance_size=1, validation_size=1,
               max_synthesis_calls=4)
    monkeypatch.setattr(m.paper, "test_inputs", lambda task: [])
    exp = m.Experiment.__new__(m.Experiment)
    exp.out, exp.cfg = tmp_path, cfg
    exp.progress = lambda **kwargs: None
    called = []
    rows = [{"input": f"independent question {i}", "answers": ["<answer>yes</answer>"]}
            for i in range(15)]
    batches = [rows[:8], [rows[7], *rows[8:]], [], []]
    def chat(key, *a, **kw):
        return json.dumps(batches[int(key.split("/")[-1])])
    def evaluate(skill, items, key, **kwargs):
        called.append(key)
        assert all(item["answers"] == ["yes"] for item in items)
        # An admitted source may contain many items the seed cannot solve.
        return [{"ok": i == 0} for i, it in enumerate(items)]
    exp.session = SimpleNamespace(chat=chat, evaluate=evaluate)
    spec = {"seed_skill": "seed", "match_mode": "span_exact"}
    pool = exp.synthesis("searchqa", 0, spec, [], [])
    assert len(pool) == len({it["id"] for it in pool}) == 3
    assert [it["input"] for it in pool] == [rows[i]["input"] for i in (6, 7, 14)]
    assert all(item["answers"] == ["yes"] for item in pool)
    (tmp_path/"artifacts/searchqa/rep0/synthetic/pool.json").unlink()
    called.clear()
    assert exp.synthesis("searchqa", 0, spec, [], []) == pool
    assert called == []


def test_synthetic_answer_only_removes_complete_wrapper(continuation):
    normalize = continuation.synthetic_answer
    assert normalize(" <answer>\nMarch 14\n</answer> ") == "March 14"
    assert normalize("March 14") == "March 14"
    assert normalize("an <answer> tag") == "an <answer> tag"
