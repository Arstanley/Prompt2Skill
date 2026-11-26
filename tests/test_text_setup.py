from types import SimpleNamespace

import pytest

from prompt2skill.agents.text_setup import (ANSWER_CONTRACT, SETUP_REVIEW,
    query_terms, reviewed_spec, search_dataset_candidates)


class Hub:
    def __init__(self, responses):
        self.responses, self.queries = responses, []

    def list_datasets(self, *, search, sort, limit):
        self.queries.append(search)
        return [SimpleNamespace(id=name, downloads=10) for name in self.responses.get(search, [])]


def test_empty_descriptive_query_finds_repository_by_keyword():
    hub = Hub({"astronomy": ["public/astronomy"], "catalog": ["public/astronomy", "public/catalog"]})
    records = []
    result = search_dataset_candidates(hub, "astronomy catalog dataset", records.append)
    assert [r.id for r in result] == ["public/astronomy", "public/catalog"]
    assert hub.queries == ["astronomy catalog dataset", "astronomy", "catalog"]
    assert records[0]["returned"] == 0
    assert records[1]["ids"] == ["public/astronomy"]


def test_successful_query_does_not_broaden_or_replace_results():
    hub = Hub({"natural language": ["org/natural-language"], "natural": ["wrong/task"]})
    result = search_dataset_candidates(hub, "natural language")
    assert [r.id for r in result] == ["org/natural-language"]
    assert hub.queries == ["natural language"]


def test_fallback_is_bounded_and_handles_punctuation_and_duplicates():
    assert query_terms("The Astronomy! astronomy catalog dataset for stars galaxies spectra") == [
        "astronomy", "catalog", "stars", "galaxies"]
    hub = Hub({})
    assert search_dataset_candidates(hub, "one two three four five six") == []
    assert len(hub.queries) <= 5


def review(**updates):
    spec = dict(task_description="Solve the requested problem.", input_desc="A problem.",
                match_mode="numeric", request_language="en", expected_answer_style="number",
                task_type="math-problem-solving", seed_skill="Return the numeric answer in tags.")
    spec.update(updates)
    return {"spec": spec, "checks": {name: True for name in (
        "matches_request", "input_components_supported", "type_and_answer_style_consistent", "obeys_answer_contract")}}


def test_spec_review_requires_consistent_fields_and_all_checks():
    assert reviewed_spec(review())["expected_answer_style"] == "number"
    with pytest.raises(ValueError, match="Numeric"):
        reviewed_spec(review(expected_answer_style="option-letter"))
    with pytest.raises(ValueError, match="Span"):
        reviewed_spec(review(match_mode="span_exact", expected_answer_style="long-text"))
    result = review()
    result["checks"]["input_components_supported"] = False
    with pytest.raises(ValueError, match="consistency"):
        reviewed_spec(result)


def test_shared_instructions_have_no_benchmark_names_or_fixed_sources():
    templates = (ANSWER_CONTRACT + SETUP_REVIEW).lower()
    for name in ("jeopardy", "searchqa", "squad", "aime", "spreadsheet", "openaccess-ai"):
        assert name not in templates
    assert "question frame" in ANSWER_CONTRACT
    assert SETUP_REVIEW.format(request="a task", contract=ANSWER_CONTRACT, candidate="{}")
