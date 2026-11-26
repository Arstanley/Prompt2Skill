"""Scientific controls for the fixed data-budget experiment."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/automl_budget_sweep.py"
SPEC = importlib.util.spec_from_file_location("automl_sweep", PATH)
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)


def test_nested_budgets_keep_roles_and_total_supervision():
    pool = [{"id": str(i), "input": str(i), "output": str(i)} for i in range(1100)]
    previous = {name: set() for name in ("reflection", "acceptance", "selection")}
    for budget in (100, 250, 500, 1000):
        parts = sweep.partitions(pool, budget, seed=0)
        all_ids = [r["id"] for rows in parts.values() for r in rows]
        assert len(all_ids) == len(set(all_ids)) == budget
        assert [len(parts[k]) for k in previous] == [budget // 2, budget * 3 // 10, budget // 5]
        for name, rows in parts.items():
            current = {r["id"] for r in rows}
            assert previous[name] <= current
            previous[name] = current
        gates = [parts["acceptance"][r::5] for r in range(5)]
        assert all(gates)
        assert len({r["id"] for gate in gates for r in gate}) == len(parts["acceptance"])


def test_unicode_duplicate_guard_and_code_preservation():
    assert sweep.canonical("日本語の配列") != ""
    assert sweep.overlaps("  日本語の配列!", [sweep.canonical("日本語の配列")])
    assert not sweep.overlaps("辞書を作成する", [sweep.canonical("日本語の配列")])
    assert sweep.extract_answer("<answer>df['A']</answer>", "mconala") == "df['A']"
    assert sweep.extract_answer("```python\nprint('Hello')\n```", "mconala") == "print('Hello')"


def test_freeze_rejects_changed_experiment(tmp_path):
    path = tmp_path / "frozen.json"
    sweep.freeze(path, {"seed": 0})
    sweep.freeze(path, {"seed": 0})
    with pytest.raises(ValueError):
        sweep.freeze(path, {"seed": 1})


def test_test_evaluation_requires_all_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    cfg = {"tasks": ["mconala"], "budgets": [100], "seeds": [0]}
    with pytest.raises(RuntimeError, match="Every method/budget artifact"):
        sweep.evaluate(cfg, "p2s")


def test_demonstrations_removed_from_target():
    rows = sweep.test_rows("mconala")
    assert len(rows) == 207
    inputs = {sweep.canonical(r["input"]) for r in rows}
    assert all(sweep.canonical(r["input"]) not in inputs for r in sweep.examples("mconala"))
    assert len(sweep.test_rows("temporal")) == 400
    assert len(sweep.examples("temporal")) == 3
