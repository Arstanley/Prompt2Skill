"""Grounded Q/A generation over passages (retrieved or synthetic) + pool writer.

R2 defense: the question's answer must be a span/fact IN the given passage —
verification is grounded reading, so the optimized skill learns procedure
(extraction, format, brevity), not model-internal facts. Items are written in
the materialized-split format that _SkillOptEnvAdapter already reads, and score
via skillopt's real searchqa evaluator (EM/F1 on <answer> tags).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

GEN_PASSAGE_SYSTEM = (
    "You write encyclopedia-style passages for building a QA dataset. Write one "
    "dense, factual passage (150-250 words) on the requested topic. Vary "
    "subtopics across calls. Output only the passage text."
)

QA_SYSTEM = (
    "You create question-answer pairs grounded in a given passage. The answer "
    "MUST be a short span or fact stated verbatim (or near-verbatim) in the "
    "passage — never outside knowledge. Reply with STRICT JSON only: "
    '{"items": [{"question": "...", "answer": "...", "evidence": "exact quote '
    'from the passage containing the answer"}]}'
)

QA_TMPL = """Passage:
{passage}

Create {k} diverse question-answer pairs grounded in this passage.
Questions should be answerable ONLY from the passage; answers must be short
(1-6 words). Include the exact evidence quote for each."""


def synth_passages(bridge, topic_keywords: list[str], n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kws = ", ".join(rng.sample(topic_keywords, min(3, len(topic_keywords)))
                        if topic_keywords else ["general knowledge"])
        text = bridge.chat_text(
            [{"role": "system", "content": GEN_PASSAGE_SYSTEM},
             {"role": "user", "content": f"Topic area: {kws}. Passage #{i + 1} — "
                                         f"pick a specific subtopic."}],
            kind="datagen_llm", temperature=0.9)
        out.append(text.strip()[:2000])
    return out


def generate_items(bridge, passages: list[str], per_passage: int = 2,
                   n_distractors: int = 2, seed: int = 0) -> list[dict]:
    """Passage list -> searchqa-schema items: {id, question, context, answers}.

    Context mimics the real interface: the grounding passage plus distractor
    passages, [DOC]-joined in shuffled order — extraction among irrelevant
    snippets, not single-passage reading.
    """
    from .router import _parse_json
    rng = random.Random(seed)
    items: list[dict] = []
    for pi, p in enumerate(passages):
        text = bridge.chat_text(
            [{"role": "system", "content": QA_SYSTEM},
             {"role": "user", "content": QA_TMPL.format(passage=p, k=per_passage)}],
            kind="datagen_llm", temperature=0.7)
        for it in _parse_json(text).get("items", [])[:per_passage]:
            q = str(it.get("question", "")).strip()
            a = str(it.get("answer", "")).strip()
            ev = str(it.get("evidence", "")).strip()
            if not q or not a:
                continue
            iid = hashlib.sha1(f"{q}|{a}".encode()).hexdigest()[:16]
            others = [x for oi, x in enumerate(passages) if oi != pi]
            docs = [p] + (rng.sample(others, min(n_distractors, len(others)))
                          if others else [])
            rng.shuffle(docs)
            ctx = " ".join(f"[DOC] {d}" for d in docs)
            items.append({"id": iid, "question": q, "answers": [a],
                          "context": ctx, "evidence": ev})
    return items


def write_pool(items: list[dict], out_dir: Path, *, val_fraction: float = 0.6,
               seed: int = 0, meta: dict | None = None) -> dict:
    """Write {train,val,test}/items.json in the materialized-split format.

    train feeds vanilla GEPA's reflection minibatches; val is the scoring set;
    test is empty (the REAL benchmark test is the only test ever used).
    """
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    n_val = int(len(items) * val_fraction)
    splits = {"val": items[:n_val], "train": items[n_val:], "test": []}
    out_dir = Path(out_dir)
    for name, rows in splits.items():
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "items.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    manifest = {"counts": {k: len(v) for k, v in splits.items()},
                **(meta or {})}
    (out_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=1),
                                                encoding="utf-8")
    return manifest
