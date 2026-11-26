import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scheduler():
    spec = importlib.util.spec_from_file_location("parallel_ablations", ROOT/"scripts/run_component_ablations_parallel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", ["searchqa", "squad"])
def test_parallel_proposals_preserve_exact_requests_and_order(scheduler, task):
    m = scheduler
    cfg = m.read_json(ROOT/"configs/paper_ablations.json")
    def setup(cls):
        exp = cls.__new__(cls)
        exp.cfg = cfg
        calls = {}
        lock = threading.Lock()
        def chat(key, messages, **kwargs):
            with lock:
                calls[key] = {"messages": messages, **kwargs}
            return "A sufficiently long generated skill or diagnosis: " + key
        exp.session = SimpleNamespace(chat=chat)
        return exp, calls
    original, expected_calls = setup(m.paper.Experiment)
    parallel, actual_calls = setup(m.Experiment)
    items = [{"input": f"input {i}", "answers": [str(i)]} for i in range(12)]
    predictions = [{"ok": i%2==0, "prediction": "wrong"} for i in range(12)]
    args = (task, 1, "full", 2, {"input_desc": "input"}, "seed", items, predictions)
    assert original.propose(*args) == parallel.propose(*args)
    assert expected_calls == actual_calls


def test_global_phase_waits_for_both_workers(scheduler):
    events = []
    barrier = threading.Barrier(2)
    def optimize(name):
        events.append((name, "started"))
        barrier.wait(timeout=5)
        events.append((name, "finished"))
    workers = [SimpleNamespace(optimize=lambda name=name: optimize(name)) for name in ("a", "b")]
    scheduler.run_phase(workers, "optimize")
    assert set(events[-2:]) == {("a", "finished"), ("b", "finished")}


def test_reduced_schedule_does_not_change_frozen_run_config(tmp_path, scheduler):
    m = scheduler
    cfg = m.read_json(ROOT/"configs/paper_ablations.json")
    m.write_json(tmp_path/"component-schedule.json", {
        "seeds": [0], "tasks": cfg["tasks"], "arms": m.continuation.ARMS, "expected": 12})
    assert len(m.plan(cfg, tmp_path)) == 12
    assert cfg["seeds"] == [0, 1, 2]
    exp = m.Experiment.__new__(m.Experiment)
    exp.cfg, exp.out, exp.task, exp.scheduled_seeds = cfg, tmp_path, "squad", [0]
    exp.progress = lambda **kw: None
    exp.prepare = lambda *a: (None, [], {}, {})
    exp.arm_data = lambda *a: ({}, {})
    called = []
    exp.optimize = lambda task, seed, arm, *a: called.append((task, seed, arm))
    exp.optimize_task()
    assert len(called) == 6
    assert {seed for _, seed, _ in called} == {0}
