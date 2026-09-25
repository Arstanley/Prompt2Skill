"""Task-independent text setup validation and Hub query fallback.

No benchmark names, source IDs, or domain strategies belong in this module.
Task identity enters only through the user's request and observed source data.
"""
from __future__ import annotations

import re


ANSWER_CONTRACT = """Application answer contract:
The application consumes the answer content itself. For short-text answers,
return the minimal identifying name, entity, or phrase; for numeric answers,
return the number; for a choice or label, return its identifier. Preserve code
or longer text only when that is the requested output type. Do not add a
question frame, introductory phrase, or restatement of the input to the answer
content. Do not infer a different presentation format from the domain name.
The solver puts only that answer content inside <answer></answer> tags.
Practice-item reference answers contain the same answer content, without tags.
Reasoning or explanations, when needed, stay outside the answer tags."""

SETUP_REVIEW = """Validate a proposed task setup against the user's request.
USER REQUEST:
{request}

APPLICATION CONTRACT:
{contract}

PROPOSED SETUP:
{candidate}

Correct inconsistencies before returning the setup. Infer the information
required to solve the task, not its grammatical wording. A task requiring
existing factual knowledge is factual-recall; reading-comprehension requires
a supplied passage/document. option-letter requires an explicit set of choices
with identifiers in the input. Do not invent choices, input components, or
example questions. The expected answer style describes the semantic answer,
not an introductory or interrogative wrapper. The task description, input
description, matching mode, answer style, task type, and seed must agree.
numeric requires answer style number. span_exact requires short-text, number,
option-letter, or label. The seed must obey the application contract.
Do not choose a dataset or use any benchmark scores.

Return JSON only with this structure:
{{"spec": {{"task_description": "...", "input_desc": "...",
"match_mode": "span_exact|numeric|containment", "request_language": "xx",
"expected_answer_style": "short-text|number|option-letter|long-text|code|label",
"task_type": "factual-recall|reading-comprehension|math-problem-solving|coding|translation|classification|summarization|other",
"seed_skill": "..."}},
"checks": {{"matches_request": true, "input_components_supported": true,
"type_and_answer_style_consistent": true, "obeys_answer_contract": true}}}}
Each enum field must contain one value, not the list of alternatives.
Set a check to false if you cannot resolve the inconsistency."""


def reviewed_spec(result):
    """Fail closed on malformed or explicitly inconsistent setup reviews."""
    if not isinstance(result, dict):
        raise ValueError("Setup review is not an object")
    checks = result.get("checks", {})
    fields = ("matches_request", "input_components_supported",
              "type_and_answer_style_consistent", "obeys_answer_contract")
    if any(checks.get(k) is not True for k in fields):
        raise ValueError("Setup consistency check failed")
    spec = result.get("spec", {})
    if not isinstance(spec, dict):
        raise ValueError("Missing task specification")
    for name in ("task_description", "input_desc", "seed_skill", "request_language"):
        if not isinstance(spec.get(name), str) or not spec[name].strip():
            raise ValueError(f"Missing setup field: {name}")
    if len(spec["request_language"]) != 2:
        raise ValueError("Invalid request language")
    mode, style = spec.get("match_mode"), spec.get("expected_answer_style")
    if mode not in {"numeric", "span_exact", "containment"}:
        raise ValueError("Invalid matching mode")
    if style not in {"short-text", "number", "option-letter", "long-text", "code", "label"}:
        raise ValueError("Invalid answer style")
    if mode == "numeric" and style != "number":
        raise ValueError("Numeric matching requires a numeric answer")
    if mode == "span_exact" and style in {"long-text", "code"}:
        raise ValueError("Span matching requires a short answer")
    if spec.get("task_type") not in {"factual-recall", "reading-comprehension", "math-problem-solving",
                                    "coding", "translation", "classification", "summarization", "other"}:
        raise ValueError("Invalid task type")
    return spec


def query_terms(query):
    """Bounded lexical fallback for a repository-name search, in query order."""
    stop = {"a", "an", "the", "of", "for", "to", "with", "and", "or", "on", "in",
            "dataset", "datasets", "data", "training", "train"}
    seen, terms = set(), []
    for token in re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE):
        if len(token) < 3 or token in stop or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms[:4]


def search_dataset_candidates(api, query, record=None):
    """Use the proposed query first; broaden empty name searches to its terms."""
    def fetch(term):
        rows = list(api.list_datasets(search=term, sort="downloads", limit=25))
        if record:
            record({"query": term, "returned": len(rows), "ids": [r.id for r in rows]})
        return rows
    rows = fetch(query)
    if rows:
        return rows[:10]
    found, seen = [], set()
    for term in query_terms(query):
        if term == query.casefold().strip():
            continue
        for row in fetch(term):
            if row.id not in seen:
                seen.add(row.id)
                found.append(row)
        if len(found) >= 10:
            break
    return found[:10]
