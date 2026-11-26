import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def campaign():
    spec = importlib.util.spec_from_file_location("reviewer_components", ROOT / "scripts/reviewer_components.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_last_incumbent_uses_acceptance_not_selection(campaign):
    assert campaign.last_incumbent([{"incumbent": "old", "chosen": 0,
                                     "candidates": ["accepted"]}]) == "accepted"
    assert campaign.last_incumbent([{"incumbent": "accepted", "chosen": None,
                                     "candidates": ["rejected"]}]) == "accepted"


def test_only_complete_author_envelopes_are_removed(campaign):
    assert campaign.normalize_skill("<answer>Complete skill text</answer>") == "Complete skill text"
    text = "Return the result inside <answer></answer> tags."
    assert campaign.normalize_skill(text) == text
    assert campaign.normalize_skill("```markdown\nComplete skill text\n```") == "Complete skill text"


def test_author_prompt_has_examples_but_no_seed_or_feedback(campaign):
    examples = [{"input": f"question {index}", "answers": [f"answer {index}"]}
                for index in range(10)]
    prompt = campaign.author_prompt({"task_description": "QA", "seed_skill": "SECRET SEED"}, examples)
    assert "SECRET SEED" not in prompt
    assert all(f"question {index}" in prompt for index in range(10))
    assert "no solver rollouts" in prompt
    assert "do not wrap your own skill" in prompt


def test_selection_ties_use_standalone_order(campaign):
    summary = {"seed_skill": "seed", "checkpoints": [
        {"skill": "direct", "score": .4}, {"skill": "seed", "score": .5},
        {"skill": "earlier", "score": .8}, {"skill": "final", "score": .8}]}
    order = campaign.selection_order(summary, "final")
    assert order == ["direct", "seed", "final", "earlier"]
    values = {row["skill"]: row["score"] for row in summary["checkpoints"]}
    assert max(order, key=values.__getitem__) == "final"


def test_no_benchmark_training_demonstrations(campaign):
    experiment = campaign.Experiment.__new__(campaign.Experiment)
    assert experiment.demos("squad", 0) == []
    assert experiment.demos("searchqa", 0) == []


def test_source_extension_preserves_previous_candidates_and_exclusions(campaign):
    previous = [{"id": "original/source"}, {"id": "existing/source"}]
    found = ["original/source", "bench/SQuAD-copy", "new/english-qa", "new/other-qa", "extra/source"]
    assert campaign.extended_source_ids(previous, found, ["squad", "mrqa"], 4) == [
        "original/source", "existing/source", "new/english-qa", "new/other-qa"]
    assert campaign.extended_source_ids(previous, found, [], 2) == [
        "original/source", "existing/source"]
    with pytest.raises(ValueError):
        campaign.extended_source_ids(previous, found, [], 1)


def test_completed_task_reuses_frozen_skills_without_model_calls(tmp_path, campaign):
    experiment = campaign.Experiment.__new__(campaign.Experiment)
    experiment.out, experiment.task = tmp_path, "searchqa"
    skills = {"full_p2s": "previously frozen skill"}
    campaign.write_json(tmp_path / "frozen-skills.json", {
        "skills": skills, "hashes": {label: campaign.digest(text) for label, text in skills.items()}})
    experiment.prepare = lambda *args: pytest.fail("must not reacquire or optimize a completed task")
    experiment.progress = lambda **fields: None
    experiment.construct()


def test_extended_search_retries_invalid_json(tmp_path, campaign, monkeypatch):
    import huggingface_hub
    experiment = campaign.Experiment.__new__(campaign.Experiment)
    experiment.out = tmp_path / "squad"
    experiment.cfg = {"tasks_config": {"squad": {"exclude_datasets": ["squad"]}}}
    experiment.progress = lambda **fields: None
    campaign.write_json(tmp_path / "acquisition-extension.json", {
        "catalog_limit": 32, "source_limit": 48, "inspection_concurrency": 4})
    campaign.write_json(experiment.out / "artifacts/squad/rep0/k0/discovery.json", {
        "search_plan": {"queries": ["original"], "tags": []}, "sources": []})
    responses = iter(["", '{"queries":["reading"],"tags":[]}'])
    calls = []

    def chat(*args, **kwargs):
        calls.append(kwargs)
        return next(responses)

    experiment.session = SimpleNamespace(chat=chat)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(list_datasets=lambda **kwargs: []))
    result = experiment.candidates("squad", 0, 0, {"task_description": "passage QA"})
    assert result["additional_search_plan"]["queries"] == ["reading"]
    assert [call["max_tokens"] for call in calls] == [2000, 4000]


def test_spending_override_preserves_starting_balance_and_global_cap(campaign):
    contract = {"config": {"proxy_spend_ceiling_usd": 1450},
                "starting_spend_usd": 1098.5, "campaign_ceiling_usd": 1173.5}
    assert campaign.spending_ceiling(contract) == 1173.5
    assert campaign.spending_ceiling(contract, {"campaign_allowance_usd": 200}) == 1298.5
    assert campaign.spending_ceiling(contract, {"campaign_allowance_usd": 1000}) == 1450
    for allowance in (-1, 0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            campaign.spending_ceiling(contract, {"campaign_allowance_usd": allowance})


def test_task_workers_complete_before_returning(campaign):
    import threading
    barrier = threading.Barrier(2)
    finished = []

    def construct(task):
        barrier.wait(timeout=5)
        finished.append(task)

    workers = [SimpleNamespace(construct=lambda task=task: construct(task))
               for task in ("squad", "searchqa")]
    campaign.run_phase(workers, "construct")
    assert set(finished) == {"squad", "searchqa"}