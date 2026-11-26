import json

from scripts import model_extension as extension
from scripts.model_extension_gpu0 import work_plan, primary_is_elsewhere


def test_gpu0_plan_only_reassigns_existing_local_text_cells():
    cfg = json.loads(extension.CONFIG.read_text())
    plan = work_plan(cfg)
    assert len(plan) == 27
    assert {m["solver"] for m, _, _, _ in plan} == {"gemma4e4b"}
    assert {b for _, b, _, _ in plan} == {"searchqa", "squad", "aime"}
    assert {c for _, _, c, _ in plan} == {"direct", "off-the-shelf", "llm-generated"}
    assert {r for _, _, _, r in plan} == {1, 2, 3}


def test_gpu0_yields_when_primary_moves_to_next_model():
    assert primary_is_elsewhere({"status": "running", "model": "google/gemma-4-31B-it"})
    assert not primary_is_elsewhere({"status": "running", "model": "google/gemma-4-E4B-it"})
    assert not primary_is_elsewhere({"status": "complete"})


def test_worker_checks_shared_completion_before_any_model_call(tmp_path, monkeypatch):
    cfg = json.loads(extension.CONFIG.read_text())
    paths = []
    monkeypatch.setattr(extension, "completed_score", lambda path: paths.append(path) or .5)
    control, results = tmp_path / "control", tmp_path / "shared"
    worker = extension.Campaign(cfg, control, result_out=results)
    monkeypatch.setattr(worker, "run_command", lambda *a, **k: (_ for _ in ()).throw(AssertionError("duplicate call")))
    model = next(m for m in cfg["models"] if m["solver"] == "gemma4e4b")
    worker.evaluate(model, "searchqa", "direct", 1)
    assert paths == [results / "evals/searchqa/gemma4e4b-direct-r1.json"]
    assert not control.exists()
