import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from prompt2skill.ablation import canonical_item, gate, read_json, split_pool, write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def driver():
    spec = importlib.util.spec_from_file_location(
        "acceptance_thresholds", ROOT / "scripts/acceptance_thresholds.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_gate_boundaries_and_direction():
    assert gate([True]*5, [False]*5, test="exact")["p_value"] == 1/32
    assert gate([True]*5, [False]*5, test="exact")["qualifies"]
    assert not gate([True]*4, [False]*4, test="exact")["qualifies"]
    assert not gate([False]*5, [True]*5, test="exact")["qualifies"]
    assert gate([True]*9, [False]*9, test="exact", alpha=.002)["qualifies"]
    assert not gate([True]*8, [False]*8, test="exact", alpha=.002)["qualifies"]
    assert gate([True], [True], test="exact")["p_value"] == 1
    assert not gate([True], [True], test="exact")["qualifies"]
    assert gate([True]*5, [False]*5, test="exact", alpha=1/32)["qualifies"]


def test_exact_gate_ignores_ties_and_matches_binomial_tail():
    candidate = [True]*8 + [False]*2 + [True]*13 + [False]*7
    incumbent = [False]*8 + [True]*2 + [True]*13 + [False]*7
    result = gate(candidate, incumbent, test="exact")
    assert result["p_value"] == sum(math.comb(10, k) for k in (8, 9, 10))/1024
    assert (result["wins"], result["losses"]) == (8, 2)
    assert not result["qualifies"]  # p=0.0546875
    assert gate(candidate, incumbent)["qualifies"]


@pytest.mark.parametrize("alpha", [0, -1, 1.1, float("nan"), float("inf"), True, "0.05"])
def test_exact_gate_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        gate([True], [False], test="exact", alpha=alpha)


def test_unknown_test_and_gain_only_exact_are_rejected():
    with pytest.raises(ValueError):
        gate([True], [False], test="other")
    with pytest.raises(ValueError):
        gate([True], [False], test="exact", statistical=False)


def test_config_has_six_runs_and_correct_family(driver):
    cfg = read_json(driver.CONFIG)
    assert len(driver.plan(cfg)) == 6
    assert driver.arm_config(cfg, "heuristic")["acceptance_test"] == "z"
    assert driver.arm_config(cfg, "exact_005")["acceptance_alpha"] == .05
    assert driver.arm_config(cfg, "bonferroni")["acceptance_alpha"] == .002
    with pytest.raises(ValueError):
        driver.arm_config(cfg, "unknown")


def test_server_command_uses_all_eight_gpus_and_pinned_bf16(driver):
    cfg = read_json(driver.CONFIG)
    command = driver.serve_command(cfg)
    assert cfg["tensor_parallel_size"] * cfg["data_parallel_size"] == 8
    for flag, value in [("--tensor-parallel-size", "2"), ("--data-parallel-size", "4"),
                        ("--revision", cfg["solver_revision"]), ("--dtype", "bfloat16"),
                        ("--generation-config", "vllm")]:
        assert command[command.index(flag)+1] == value


@pytest.mark.parametrize("arm,accepted", [("heuristic", 1), ("exact_005", 0), ("bonferroni", 0)])
def test_optimizer_uses_configured_test_and_keeps_five_candidates(tmp_path, driver, arm, accepted):
    cfg = {**read_json(driver.CONFIG), "rounds": 1, "initial_train": 4,
           "grow_train": 0, "acceptance_size": 10, "validation_size": 3}
    cfg = driver.arm_config(cfg, arm)
    split = split_pool([canonical_item(f"input {i}", ["yes"]) for i in range(17)], cfg, 0)
    batch_ids = [row["id"] for row in split["acceptance"][0]]
    exp = driver.paper.Experiment.__new__(driver.paper.Experiment)
    exp.out, exp.cfg = tmp_path, cfg
    exp.progress = lambda **kwargs: None
    exp.propose = lambda *args: ["candidate"]*5
    evaluated = []

    def evaluate(skill, items, key, **kwargs):
        evaluated.append(key)
        return [{"id": row["id"], "ok": (row["id"] in batch_ids[:8] if skill == "candidate"
                                        else row["id"] in batch_ids[8:]),
                 "prediction": "yes", "response": "yes"} for row in items]

    exp.session = SimpleNamespace(evaluate=evaluate)
    exp.optimize("squad", 0, arm, {"seed_skill": "seed", "match_mode": "span_exact"}, split)
    record = read_json(tmp_path / "runs/squad/rep0" / arm / "rounds/0.json")
    assert len(record["stats"]) == 5
    assert int(record["chosen"] is not None) == accepted
    assert sum("/candidate" in key for key in evaluated) == 5


def test_evaluation_requires_all_frozen_selections(tmp_path, driver):
    cfg = read_json(driver.CONFIG)
    with pytest.raises(RuntimeError, match="barrier"):
        driver.verify_barrier(tmp_path, cfg)
    write_json(tmp_path / "optimization.complete.json", {"selections": {}})
    with pytest.raises(RuntimeError, match="all optimization"):
        driver.verify_barrier(tmp_path, cfg)


def test_barrier_rejects_modified_selection(tmp_path, driver):
    cfg = read_json(driver.CONFIG)
    manifest = {}
    paths = []
    for row in driver.plan(cfg):
        path = (tmp_path / "workers" / row["task"] / f"rep{row['seed']}" / row["arm"] /
                "runs" / row["task"] / f"rep{row['seed']}" / row["arm"] / "selection.json")
        selection = {"skill": "frozen", **row}
        write_json(path, selection)
        paths.append(path)
        manifest[f"{row['task']}/{row['seed']}/{row['arm']}"] = driver.digest(selection)
    write_json(tmp_path / "optimization.complete.json", {"selections": manifest})
    driver.verify_barrier(tmp_path, cfg)
    write_json(paths[0], {"skill": "changed"})
    with pytest.raises(RuntimeError, match="changed"):
        driver.verify_barrier(tmp_path, cfg)


def test_frozen_artifact_changes_are_rejected(tmp_path, driver):
    path = tmp_path / "frozen.json"
    assert driver.freeze(path, {"a": 1}) == {"a": 1}
    assert driver.freeze(path, {"a": 1}) == {"a": 1}
    with pytest.raises(RuntimeError, match="frozen"):
        driver.freeze(path, {"a": 2})


def test_identical_feedback_shares_proposals_but_divergence_does_not(tmp_path, driver, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "enabled", lambda out: None)

    def propose(*args):
        calls.append(args)
        return [f"new candidate set {len(calls)}"]

    monkeypatch.setattr(driver.ParallelExperiment, "propose", propose)
    exp = driver.Experiment.__new__(driver.Experiment)
    exp.campaign = tmp_path
    inputs = ("squad", 0, "heuristic", 0, {"input_desc": "question"},
              "incumbent", [{"id": "1"}], [{"ok": False, "prediction": "no"}])
    first = exp.propose(*inputs)
    other_arm = (*inputs[:2], "bonferroni", *inputs[3:])
    assert exp.propose(*other_arm) == first
    assert len(calls) == 1
    changed = (*other_arm[:5], "different incumbent", *other_arm[6:])
    assert exp.propose(*changed) != first
    assert len(calls) == 2


def test_paired_interval_checks_ids_and_zero_change(driver):
    rows = [{"id": str(i), "ok": i % 2 == 0} for i in range(10)]
    result = driver.paired_interval(rows, rows)
    assert result["gain"] == 0
    assert result["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        driver.paired_interval(rows, list(reversed(rows)))
