import json

import pytest

from scripts import model_extension as extension


def test_failed_or_live_current_round_cannot_start_extension(monkeypatch):
    monkeypatch.setattr(extension, "active_process", lambda record: record["live"])
    assert not extension.prerequisites({"completed": 95, "expected": 96}, [])[0]
    assert not extension.prerequisites({"completed": 96, "expected": 96}, [{"live": True}])[0]
    assert not extension.prerequisites({"completed": 216, "expected": 216}, [])[0]
    assert extension.prerequisites({"completed": 96, "expected": 96}, [{"live": False}])[0]


def test_cached_checkpoint_requires_every_weight_shard(tmp_path):
    model = {"model": "owner/model", "revision": "frozen"}
    path = tmp_path / "models--owner--model/snapshots/frozen"
    path.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (path / name).write_text("{}")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}))
    (path / "one.safetensors").write_bytes(b"weights")
    assert extension.cached_snapshot(model, tmp_path) is None
    (path / "two.safetensors").write_bytes(b"weights")
    assert extension.cached_snapshot(model, tmp_path) == path


def test_budget_guard_stops_before_more_paid_work():
    assert extension.check_budget(lambda: 1400.0, 1450.0) == 1400.0
    with pytest.raises(extension.BudgetPause, match="ceiling"):
        extension.check_budget(lambda: 1450.0, 1450.0)

    def unavailable():
        raise OSError("request with sensitive data")

    with pytest.raises(extension.BudgetPause, match="^proxy budget lookup failed$"):
        extension.check_budget(unavailable, 1450.0)


def test_fresh_loop_cannot_inherit_another_solvers_accepted_skill(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "state.json").write_text(json.dumps({"spec": {"seed_skill": "initial"}, "banks": ["bank"],
        "skill": "optimized elsewhere", "history": ["old outcome"], "train": ["old example"]}))
    extension.seed_loop(target, source)
    state = json.loads((target / "state.json").read_text())
    assert state["skill"] == "initial"
    assert state["train"] == state["history"] == state["accepted"] == state["frozen_val"] == []
    state["round"] = 2
    (target / "state.json").write_text(json.dumps(state))
    extension.seed_loop(target, source)
    assert json.loads((target / "state.json").read_text())["round"] == 2


def test_selected_spreadsheet_artifact_cannot_change_mid_campaign(tmp_path):
    source, target = tmp_path / "source", tmp_path / "frozen"
    source.mkdir()
    (source / "SKILL.md").write_text("original")
    extension.freeze_skill(source, target)
    (source / "SKILL.md").write_text("revised after evaluation")
    with pytest.raises(ValueError, match="Configuration changed"):
        extension.freeze_skill(source, target)


def test_gemma12_uses_exact_checkpoint_and_text_only_serving(tmp_path):
    cfg = json.loads(extension.CONFIG.read_text())
    model = next(m for m in cfg["models"] if m["solver"] == "gemma412b")
    command = extension.server_command(model, tmp_path, cfg)
    assert command[command.index("--served-model-name") + 1] == "google/gemma-4-12B-it"
    assert "--language-model-only" in command
    assert "--quantization" not in command
    assert command[command.index("--max-model-len") + 1] == "32768"


def test_slow_frontend_cleanup_does_not_block_a_freed_gpu(monkeypatch):
    from types import SimpleNamespace
    signals = []
    monkeypatch.setattr(extension, "active_process", lambda record: True)
    monkeypatch.setattr(extension.os, "kill", lambda pid, sig: signals.append(pid))
    monkeypatch.setattr(extension, "gpu_memory_used", lambda gpu: 0)
    campaign = SimpleNamespace(cfg={"serving": {"gpu": 1}})
    extension.wait_for_gpu(campaign, {"pid": 123})
    assert signals == [123]


def test_gpu_handoff_waits_for_other_work_without_signaling_it(monkeypatch):
    from types import SimpleNamespace
    memory = iter([42000, 18000, 0])
    statuses = []
    monkeypatch.setattr(extension, "active_process", lambda record: False)
    monkeypatch.setattr(extension, "gpu_memory_used", lambda gpu: next(memory))
    monkeypatch.setattr(extension.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(extension.os, "kill", lambda *args: pytest.fail("unrelated processes must not be signaled"))
    campaign = SimpleNamespace(cfg={"serving": {"gpu": 1}}, status=lambda *a, **k: statuses.append(a))
    extension.wait_for_gpu(campaign, {"pid": 123})
    assert statuses == [("waiting_for_gpu",)]


def test_runtime_schedule_only_reorders_authorized_models(tmp_path):
    cfg = {"models": [{"solver": "a"}, {"solver": "b"}]}
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps({"model_order": ["b", "a"]}))
    assert extension.scheduled_models(cfg, tmp_path) == list(reversed(cfg["models"]))
    for order in (["a"], ["a", "a"], ["a", "unauthorized"]):
        path.write_text(json.dumps({"model_order": order}))
        with pytest.raises(ValueError, match="permutation"):
            extension.scheduled_models(cfg, tmp_path)


def test_completed_models_are_skipped_only_with_all_receipts(tmp_path, monkeypatch):
    cfg = {"conditions": ["direct", "p2s"], "benchmarks": ["searchqa"], "repeats": 3}
    model = {"solver": "a"}
    monkeypatch.setattr(extension, "completed_score", lambda path: 0.0)
    assert extension.model_complete(cfg, model, tmp_path)
    monkeypatch.setattr(extension, "completed_score", lambda path: None if "p2s-r3" in path.name else 0.5)
    assert not extension.model_complete(cfg, model, tmp_path)


def test_user_stop_prevents_launching_even_unbilled_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(extension, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/EXPERIMENTS_STOPPED.json").write_text("{}")
    monkeypatch.setattr(extension.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not launch"))
    campaign = extension.Campaign({"serving": {"port": 8002}, "models": []}, tmp_path)
    with pytest.raises(SystemExit, match="stopped by the user"):
        campaign.run_command(["unused"], "unused", billed=False)
    with pytest.raises(SystemExit, match="stopped by the user"):
        campaign.start_server({})
