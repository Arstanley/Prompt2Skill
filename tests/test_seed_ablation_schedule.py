import json
from types import SimpleNamespace

import pytest

from scripts import seed_initialization_ablation as ablation
from scripts import model_extension as extension


def test_schedule_cancels_repetitions_without_rebinding_campaign(tmp_path):
    cfg = {"repeats": 3}
    (tmp_path / "schedule.json").write_text(json.dumps({"max_replicate": 1}))
    assert ablation.repetitions(cfg, tmp_path) == 1
    assert cfg == {"repeats": 3}
    for limit in (4, 0, True):
        (tmp_path / "schedule.json").write_text(json.dumps({"max_replicate": limit}))
        with pytest.raises(ValueError, match="never increase"):
            ablation.repetitions(cfg, tmp_path)


def test_single_run_text_campaign_does_not_schedule_spreadsheet(tmp_path, monkeypatch):
    cfg = json.loads((ablation.ROOT / "configs/seed_initialization_qwen8b.json").read_text())
    seen = []
    monkeypatch.setattr(ablation, "completed_score", lambda path: seen.append(path) or None)
    rows, completed = ablation.table_rows(cfg, tmp_path)
    assert completed == 0 and len(seen) == 6
    assert all("spreadsheet" not in str(path) and "r1" in path.name for path in seen)
    assert all("Not scheduled" in row for row in rows)


def test_drain_waits_for_exact_unbilled_child_before_finalizing(tmp_path, monkeypatch):
    record = {"pid": 123, "command": ["evaluation"], "billed": False}
    arm = "off-the-shelf-seed"
    result = ablation.result_path("spreadsheet", "qwen32b", "p2s", 1, tmp_path / arm)
    result.parent.mkdir(parents=True)
    (tmp_path / "schedule.json").write_text(json.dumps({"drain": {
        "arm": arm, "record": record, "result": str(result)}}))
    events = []
    live = iter([True, False])
    monkeypatch.setattr(ablation, "active_process", lambda r: next(live))
    monkeypatch.setattr(ablation.time, "sleep", lambda n: events.append("wait"))
    monkeypatch.setattr(ablation, "finalize_spreadsheet_result", lambda p: events.append(p))
    coordinator = SimpleNamespace(status=lambda *args, **kwargs: None)
    assert not ablation.drain_evaluation(tmp_path, arm, {**record, "pid": 124}, coordinator)
    assert not ablation.drain_evaluation(tmp_path, arm, {**record, "billed": True}, coordinator)
    assert ablation.drain_evaluation(tmp_path, arm, record, coordinator)
    assert events == ["wait", result]


@pytest.mark.parametrize("remote", [True, False])
def test_remote_heldout_evaluation_uses_budget_guard(tmp_path, monkeypatch, remote):
    monkeypatch.setenv("TEST_PROXY_BASE", "https://example.invalid/v1")
    cfg = {"models": [{"solver": "test", "name": "Test", "model": "test"}],
           "serving": {"base_url_env": "TEST_PROXY_BASE"} if remote else {"port": 8123},
           "text_concurrency": 8}
    campaign = extension.Campaign(cfg, tmp_path)
    monkeypatch.setattr(extension, "completed_score", lambda p: None)
    monkeypatch.setattr(extension, "command_for", lambda *args: (["python", "--skill", "unused"], {}))
    def run(command, label, env, billed=False):
        assert billed is remote
        raise extension.BudgetPause("sentinel: intercepted before any model call")
    monkeypatch.setattr(campaign, "run_command", run)
    with pytest.raises(extension.BudgetPause, match="sentinel"):
        campaign.evaluate(cfg["models"][0], "searchqa", "direct", 1)
