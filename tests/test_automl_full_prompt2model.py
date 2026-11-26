"""Scientific-integrity checks for the full-stage comparison adapter."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import automl_full_prompt2model as full


def test_source_exclusion_covers_alias_description_and_model_card():
    cfg = json.loads(full.CONFIG.read_text())
    assert full.blocked_source({"id": "someone/mirror", "description": "Copy of MCoNaLa"}, cfg, "dataset")
    assert full.blocked_source({"id": "someone/fine-tuned", "description": "Trained on TimeBank"}, cfg, "model")
    assert not full.blocked_source({"id": "x/code-data", "description": "Python documentation"}, cfg, "dataset")


def test_generated_pair_guard_excludes_demo_input_and_preserves_code_case():
    blocked = [full.shared.canonical("日本語の入力です")]
    assert full.clean_pair({"input": "日本語の入力です", "output": "X"}, "mconala", blocked) is None
    valid = full.clean_pair({"input": "列の名前を取得", "output": "DF.columns"}, "mconala", blocked)
    assert valid["output"] == "DF.columns"
    assert full.clean_pair({"input": "an English-only request", "output": "DF.columns"}, "mconala", []) is None


def test_json_extraction_uses_final_answer_and_rejects_missing_fields():
    raw = 'Example {"input":"example","output":"bad"}. Answer {"input":"real","output":"good"}'
    assert full.last_json(raw, ("input", "output"))["input"] == "real"
    with pytest.raises(ValueError):
        full.last_json('{"name":"abc"}', ("input", "output"))


def test_evaluation_gate_checks_other_task_and_method(tmp_path, monkeypatch):
    first = tmp_path / "ready"
    first.mkdir()
    (first / "trained.json").write_text("{}")
    missing = tmp_path / "missing"
    monkeypatch.setattr(full, "cells", lambda cfg, method: iter([
        ("mconala", 0, 1000, first), ("temporal", 0, 1000, missing)]))
    monkeypatch.setattr(full.shared, "evaluate", lambda *a: pytest.fail("Test gate leaked"))
    with pytest.raises(RuntimeError, match="twelve artifacts"):
        full.evaluate({"tasks": ["mconala", "temporal"]}, "p2s")


def test_adaptation_splits_are_disjoint_and_test_demos_excluded():
    pool = [{"id": str(i)} for i in range(100)]
    for seed in [0, 1, 2]:
        split = full.shared.partitions(pool, 100, seed)
        ids = [r["id"] for rows in split.values() for r in rows]
        assert len(ids) == len(set(ids)) == 100
    excluded = set(json.loads((full.ROOT / "data/mconala-pe-exclude-ids.json").read_text()))
    actual = full.shared.test_rows("mconala")
    assert len(actual) == 207
    assert not excluded.intersection(r["id"] for r in actual)


def test_transform_early_stop_cannot_change_acceptance_decision():
    for total in range(1, 40):
        for evaluated in range(total + 1):
            for valid in range(evaluated + 1):
                rejection = full.transformation_rejection_certain(total, evaluated, valid)
                maximum_final_valid = valid + total - evaluated
                assert rejection == (maximum_final_valid / total < 2 / 3)
    assert not full.transformation_rejection_certain(3000, 1000, 0)
    assert full.transformation_rejection_certain(3000, 1001, 0)


def test_legacy_parquet_fallback_only_loads_declared_training_split():
    card = {"configs": [{"config_name": "ALL", "data_files": [
        {"split": "train", "path": "ALL/train-*"},
        {"split": "test", "path": "ALL/test-*"}]}]}
    layout = full.training_parquet_layout(card, ["TACO.py", "ALL/train-00001.parquet",
                                                "ALL/train-00000.parquet", "ALL/test-00000.parquet"])
    assert layout == {"ALL": ["ALL/train-00000.parquet", "ALL/train-00001.parquet"]}
    with pytest.raises(RuntimeError, match="no declared Parquet training files"):
        full.training_parquet_layout({}, ["train.parquet", "test.parquet"])


def test_legacy_parquet_supports_multiple_declared_patterns():
    card = {"configs": [{"config_name": "v1", "data_files": [
        {"split": "train", "path": ["a/*.parquet", "b/*.parquet"]}]}]}
    assert full.training_parquet_layout(card, ["a/0.parquet", "b/1.parquet", "test/2.parquet"]) == {
        "v1": ["a/0.parquet", "b/1.parquet"]}


def test_authorization_retries_transient_replacement(monkeypatch):
    monkeypatch.setattr(full.time, "sleep", lambda _: None)
    class ReplacedFile:
        reads = 0
        def read_text(self):
            self.reads += 1
            if self.reads <= 2:
                raise FileNotFoundError("file being replaced")
            return json.dumps({"allowed_campaigns": [full.SCOPE]})
    path = ReplacedFile()
    full.read_scope_authorization(path, full.SCOPE)
    assert path.reads == 3


def test_authorization_stop_is_immediate(tmp_path, monkeypatch):
    monkeypatch.setattr(full.time, "sleep", lambda _: pytest.fail("Should not retry an explicit stop"))
    path = tmp_path / "guard.json"
    path.write_text('{"allowed_campaigns": []}')
    with pytest.raises(RuntimeError, match="campaign is stopped"):
        full.read_scope_authorization(path, full.SCOPE)


def test_authorization_unreadable_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(full.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="campaign paused"):
        full.read_scope_authorization(tmp_path / "missing.json", full.SCOPE)
