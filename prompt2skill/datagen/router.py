"""Data-acquisition router: the system decides how to build its validation pool.

Full Prompt2Model analog (user decision): given only the task prompt (+optional
examples), choose RETRIEVE (real corpus passages), GENERATE (synthetic
passages), or MIX — one LLM call against the registry of corpora this
installation can actually reach. The plan is recorded in the run manifest; it
is a reported system decision, not a hidden config.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

# corpora this installation can reach; availability is checked at plan time
CORPUS_REGISTRY = {
    "wikipedia": {
        "description": "English Wikipedia articles (streaming HF snapshot, "
                       "wikimedia/wikipedia 20231101.en). Good for factual QA, "
                       "entities, general knowledge.",
    },
}

SYSTEM = (
    "You are the planning module of a system that builds a validation dataset "
    "for optimizing an agent skill, given only a user's task prompt. Decide:\n"
    "1. task_type — 'answer_qa' if each item is a question whose short answer "
    "is checked by matching; 'artifact_edit' if each item transforms a file/"
    "artifact (spreadsheet, document, code) checked by comparing the produced "
    "artifact to an expected result programmatically.\n"
    "2. strategy — RETRIEVE passages from an available corpus, GENERATE "
    "synthetic content with an LLM, or MIX. Retrieval is preferred when a "
    "listed corpus matches the task's content domain (real text, harder to "
    "game); generation when no corpus fits (e.g., procedural/file-manipulation "
    "tasks) or coverage would be poor. artifact_edit tasks are always "
    "generated. Reply with STRICT JSON only."
)

USER_TMPL = """Task prompt from the user:
{prompt}

Example items provided by the user (may be empty):
{examples}

Available corpora:
{corpora}

Reply as JSON:
{{"task_type": "answer_qa" | "artifact_edit",
  "strategy": "retrieve" | "generate" | "mix",
  "corpus": "<registry key or null>",
  "mix_ratio_retrieve": <0.0-1.0, only for mix>,
  "topic_keywords": ["...", "..."],
  "reasoning": "one short paragraph"}}"""


@dataclass
class AcquisitionPlan:
    strategy: str                  # retrieve | generate | mix
    corpus: str | None
    mix_ratio_retrieve: float
    topic_keywords: list[str]
    reasoning: str
    task_type: str = "answer_qa"   # answer_qa | artifact_edit

    def to_dict(self) -> dict:
        return asdict(self)


def plan_acquisition(bridge, task_prompt: str,
                     examples: list[dict] | None = None) -> AcquisitionPlan:
    corpora = "\n".join(f"- {k}: {v['description']}" for k, v in CORPUS_REGISTRY.items())
    ex_text = "\n".join(json.dumps(e, ensure_ascii=False) for e in (examples or [])[:5]) or "(none)"
    text = bridge.chat_text(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": USER_TMPL.format(
             prompt=task_prompt, examples=ex_text, corpora=corpora)}],
        kind="datagen_llm", temperature=0.2)
    obj = _parse_json(text)
    task_type = str(obj.get("task_type", "answer_qa")).lower()
    if task_type not in ("answer_qa", "artifact_edit"):
        task_type = "answer_qa"
    strategy = str(obj.get("strategy", "generate")).lower()
    if strategy not in ("retrieve", "generate", "mix"):
        strategy = "generate"
    if task_type == "artifact_edit":
        strategy = "generate"   # artifacts are always script-built
    corpus = obj.get("corpus")
    if corpus not in CORPUS_REGISTRY:
        corpus = "wikipedia" if strategy in ("retrieve", "mix") else None
    if strategy in ("retrieve", "mix") and corpus is None:
        strategy = "generate"
    return AcquisitionPlan(
        strategy=strategy, corpus=corpus,
        mix_ratio_retrieve=float(obj.get("mix_ratio_retrieve")
                                 or (1.0 if strategy == "retrieve" else 0.0)),
        topic_keywords=[str(k) for k in obj.get("topic_keywords", [])][:10],
        reasoning=str(obj.get("reasoning", ""))[:1000],
        task_type=task_type)


def _parse_json(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if 0 <= s < e:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                pass
    return {}
