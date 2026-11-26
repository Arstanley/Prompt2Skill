import ast
import json
from pathlib import Path

import pytest

from scripts import searchqa_shared_prompts as run


def test_scope_is_two_single_runs():
    cfg = json.loads(run.CONFIG.read_text())
    run.validate_config(cfg)
    for change in ({"repeats": 3}, {"editing_mode": "diagnose"},
                   {"models": cfg["models"][:1]}):
        with pytest.raises(ValueError):
            run.validate_config({**cfg, **change})


def test_undersized_adaptation_data_cannot_silently_complete():
    for count in (0, 119):
        with pytest.raises(RuntimeError, match="Insufficient"):
            run.checked_count([{}] * count, 120, "acceptance")
    items = [{}] * 120
    assert run.checked_count(items, 120, "acceptance") is items


def test_frozen_config_rejects_a_changed_resume(tmp_path):
    path = tmp_path / "plan.json"
    run.freeze(path, {"rounds": 6})
    run.freeze(path, {"rounds": 6})
    with pytest.raises(ValueError, match="differs"):
        run.freeze(path, {"rounds": 12})


def test_prepare_preserves_generic_prompts_and_isolates_selection(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "prompt2skill").mkdir()
    cfg = json.loads(run.CONFIG.read_text())
    (root / "configs/searchqa_shared_prompts.json").write_text(json.dumps(cfg))
    (root / "configs/qwen3_nothink.jinja").write_text("template")
    original = (run.ROOT / "scripts/closedloop_auto.py").read_text()
    (root / "scripts/closedloop_auto.py").write_text(original)
    (root / "prompt2skill/agents").mkdir()
    tools_original = (run.ROOT / "prompt2skill/agents/tools.py").read_text()
    (root / "prompt2skill/agents/tools.py").write_text(tools_original)
    split = root / "third_party/skillopt_data/searchqa_split/test/items.json"
    split.parent.mkdir(parents=True)
    split.write_text(json.dumps([{"id": "test0", "question": "question text", "answers": ["secret label"]}]))
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "OUT", root / "runs/searchqa-shared-prompts")
    monkeypatch.setattr(run, "CONFIG", root / "configs/searchqa_shared_prompts.json")
    run.prepare()
    run.verify_snapshot()
    actual = json.loads((run.OUT / "shared-templates.json").read_text())
    tree = ast.parse(original)
    expected = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Constant) for t in n.targets
                if isinstance(t, ast.Name) and t.id in actual}
    assert actual == expected
    copied = (run.OUT / "source/scripts/closedloop_auto.py").read_text()
    assert 'pool = self.state["train"][-200:]' in copied
    assert 'pool = (self.state["train"][-200:] or self.state["frozen_val"])' not in copied
    assert "secret label" not in (run.OUT / "exclude-questions.json").read_text()
    transport = (run.OUT / "source/prompt2skill/agents/tools.py").read_text()
    assert '''if "temperature" in s and "temperature" in kwargs:''' in transport
    assert (run.OUT / "source/runs").resolve() == root / "runs"
    (run.OUT / "source/scripts/closedloop_auto.py").write_text(copied + "\n# changed")
    with pytest.raises(ValueError, match="Frozen source changed"):
        run.verify_snapshot()
