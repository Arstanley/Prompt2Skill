from scripts.gpu_work_monitor import restart_decision


def test_dead_startup_supervisor_is_restarted():
    assert restart_decision({"status": "blocked"}, False, False, 0) == "restart"


def test_live_work_or_orphan_child_is_never_duplicated():
    assert restart_decision({"status": "running"}, True, True, 0) == "running"
    assert restart_decision({"status": "running"}, False, True, 0) == "needs_attention_live_child_without_supervisor"


def test_budget_stop_completion_and_repeated_failures_are_respected():
    for status in ["paused_for_budget", "complete", "incomplete", "stopped_by_user"]:
        assert restart_decision({"status": status}, False, False, 0) == status
    assert restart_decision({"status": "blocked"}, False, False, 3) == "needs_attention_repeated_failure"


def test_sampling_or_one_queue_failure_does_not_stop_other_recovery(tmp_path, monkeypatch):
    import json
    import sys
    from scripts import gpu_work_monitor as monitor
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    monkeypatch.setattr(monitor, "ROOT", tmp_path)
    monkeypatch.setattr(monitor, "QUEUES", [("broken", "a.py", 0), ("healthy", "b.py", 1)])
    monkeypatch.setattr(sys, "argv", ["gpu_work_monitor", "--once"])
    def sample():
        raise OSError("transient driver lookup failure")
    def check(directory, *args):
        if directory == "broken":
            raise ValueError("transient record error")
        return {"queue": directory, "action": "running"}
    monkeypatch.setattr(monitor, "sample_gpus", sample)
    monkeypatch.setattr(monitor, "check_queue", check)
    monitor.main()
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["gpu_sample_error"] == "OSError"
    assert state["queues"][0]["action"] == "needs_attention"
    assert state["queues"][1]["action"] == "running"
