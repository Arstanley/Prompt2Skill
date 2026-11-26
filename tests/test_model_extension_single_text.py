import json

import pytest

from scripts import model_extension as extension
from scripts import model_extension_single_text as single


def test_plan_skips_any_completed_rep_and_never_schedules_spreadsheets(monkeypatch):
    cfg = json.loads(extension.CONFIG.read_text())
    monkeypatch.setattr(single, "completed_score", lambda p: 0.0 if "direct-r2" in p.name else None)
    plan = single.make_plan(cfg)
    single.validate_plan(plan, cfg)
    assert len(plan["cells"]) == 36
    assert {c["replicate"] for c in plan["cells"]} == {1}
    assert {c["benchmark"] for c in plan["cells"]} == set(single.TEXT)
    assert all(c["condition"] != "direct" for c in plan["cells"])


@pytest.mark.parametrize("change", [{"benchmark": "spreadsheet"}, {"replicate": 2}, {"gpu": 1}])
def test_plan_rejects_expanded_scope(monkeypatch, change):
    cfg = json.loads(extension.CONFIG.read_text())
    monkeypatch.setattr(single, "completed_score", lambda p: None)
    plan = single.make_plan(cfg)
    plan["cells"][0].update(change)
    with pytest.raises(ValueError, match="unauthorized"):
        single.validate_plan(plan, cfg)


def test_scoped_resume_keeps_old_queues_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(extension, "ROOT", tmp_path)
    path = tmp_path / "runs/EXPERIMENTS_STOPPED.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"allowed_campaigns": [single.SCOPE]}))
    extension.ensure_experiments_enabled(single.SCOPE)
    with pytest.raises(SystemExit):
        extension.ensure_experiments_enabled()
    with pytest.raises(SystemExit):
        extension.ensure_experiments_enabled("seed-ablation")
    path.write_text("{}")
    with pytest.raises(SystemExit):
        extension.ensure_experiments_enabled(single.SCOPE)


def test_worker_refuses_out_of_plan_calls_before_launch(tmp_path, monkeypatch):
    cfg = json.loads(extension.CONFIG.read_text())
    worker = single.SingleTextCampaign(cfg, tmp_path, [])
    monkeypatch.setattr(worker, "run_command", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="outside"):
        worker.evaluate(cfg["models"][0], "spreadsheet", "direct", 1)


def test_budget_outage_pauses_then_resumes_same_worker(tmp_path, monkeypatch):
    from types import SimpleNamespace
    cfg = json.loads(extension.CONFIG.read_text())
    worker = single.SingleTextCampaign(cfg, tmp_path, [])
    replies = iter([OSError("endpoint unavailable"), 1000.0])
    def read_spend():
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
    worker.read_spend = read_spend
    signals = []
    monkeypatch.setattr(single, "ensure_experiments_enabled", lambda scope: None)
    monkeypatch.setattr(single.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(single.time, "sleep", lambda seconds: None)
    worker.budget_ready(SimpleNamespace(pid=42, poll=lambda: None))
    assert signals == [(42, single.signal.SIGSTOP), (42, single.signal.SIGCONT)]
    assert not worker.paused
    assert json.loads((tmp_path / "proxy-budget.json").read_text())["spend_usd"] == 1000.0


def test_live_unrelated_child_cannot_be_adopted_or_replaced(tmp_path, monkeypatch):
    cfg = json.loads(extension.CONFIG.read_text())
    worker = single.SingleTextCampaign(cfg, tmp_path, [])
    (tmp_path / "current-child.json").write_text(json.dumps({"pid": 42, "command": ["other"], "billed": True}))
    monkeypatch.setattr(single, "ensure_experiments_enabled", lambda scope: None)
    monkeypatch.setattr(single, "active_process", lambda record: True)
    monkeypatch.setattr(single.subprocess, "Popen", lambda *a, **k: pytest.fail("must not duplicate"))
    with pytest.raises(RuntimeError, match="differs"):
        worker.run_command(["requested"], "requested", billed=True)
