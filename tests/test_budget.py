from prompt2skill.budget import BudgetLedger


def test_record_and_exhaustion(tmp_path):
    led = BudgetLedger(tmp_path / "budget.jsonl", budget_usd=1.0, max_rollouts=10)
    led.record("rollout", "r1", 0.4)
    led.record("operator_llm", "op1", 0.3)
    v = led.view()
    assert abs(v.spent_usd - 0.7) < 1e-9 and v.n_rollouts == 1
    assert not v.exhausted
    led.record("rollout", "r2", 0.4)
    assert led.exhausted


def test_double_billing_guard_and_resume(tmp_path):
    path = tmp_path / "budget.jsonl"
    led = BudgetLedger(path, budget_usd=10.0)
    led.record("rollout", "r1", 0.5)
    led.record("rollout", "r1", 0.5)  # same ref: ignored
    assert abs(led.view().spent_usd - 0.5) < 1e-9

    led2 = BudgetLedger(path, budget_usd=10.0)  # resume from disk
    assert abs(led2.view().spent_usd - 0.5) < 1e-9
    led2.record("rollout", "r1", 0.5)  # still guarded after resume
    assert led2.view().n_rollouts == 1


def test_rollout_cap(tmp_path):
    led = BudgetLedger(tmp_path / "b.jsonl", budget_usd=None, max_rollouts=2)
    led.record("rollout", "a", 0.0)
    assert not led.exhausted
    led.record("rollout", "b", 0.0)
    assert led.exhausted
