"""Corpus retrieval backend: topic-filtered passages from a streaming Wikipedia
snapshot (wikimedia/wikipedia — independent of SearchQA's search snippets).

Streaming keeps this free of a 20GB download: iterate the snapshot, keep
articles whose title/lead matches the topic keywords, chunk into passages,
stop when enough are collected. An optional LLM relevance pass prunes
false-positive keyword hits.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

WIKI_DATASET = ("wikimedia/wikipedia", "20231101.en")


def _passages_from_article(title: str, text: str, *, min_chars: int = 400,
                           max_chars: int = 1800) -> list[str]:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 80]
    out, buf = [], ""
    for p in paras:
        buf = f"{buf}\n{p}".strip() if buf else p
        if len(buf) >= min_chars:
            out.append(f"[{title}] {buf[:max_chars]}")
            buf = ""
    return out


def retrieve_passages(keywords: list[str], n_passages: int, *,
                      scan_limit: int = 60000, seed: int = 0,
                      bridge=None, llm_filter: bool = True) -> list[str]:
    """Stream the snapshot, keyword-filter articles, chunk to passages.

    Keyword match on title or first 500 chars; case-insensitive word match.
    With a bridge and llm_filter, an LLM prunes off-topic passages in batches.
    """
    from datasets import load_dataset

    pats = [re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE) for k in keywords if k]
    ds = load_dataset(*WIKI_DATASET, streaming=True, split="train")
    # deterministic-ish shuffle over a buffer so we don't always take the same head
    ds = ds.shuffle(seed=seed, buffer_size=10000)
    passages: list[str] = []
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > scan_limit or len(passages) >= n_passages * 2:
            break
        title, text = row.get("title", ""), row.get("text", "")
        head = f"{title} {text[:500]}"
        if pats and not any(p.search(head) for p in pats):
            continue
        passages.extend(_passages_from_article(title, text)[:3])
    if bridge is not None and llm_filter and passages:
        passages = _llm_relevance_filter(bridge, keywords, passages)
    return passages[:n_passages]


_FILTER_SYSTEM = ("You filter text passages for building a QA dataset. Reply with "
                  "STRICT JSON: {\"keep\": [indices of passages that are substantive, "
                  "factual, and relevant to the topic]}.")


def _llm_relevance_filter(bridge, keywords: list[str], passages: list[str],
                          batch: int = 20) -> list[str]:
    kept: list[str] = []
    for i in range(0, len(passages), batch):
        chunk = passages[i:i + batch]
        listing = "\n".join(f"[{j}] {p[:300]}" for j, p in enumerate(chunk))
        text = bridge.chat_text(
            [{"role": "system", "content": _FILTER_SYSTEM},
             {"role": "user", "content": f"Topic: {', '.join(keywords)}\n\n{listing}"}],
            kind="datagen_llm", temperature=0.0)
        from .router import _parse_json
        keep = _parse_json(text).get("keep", list(range(len(chunk))))
        kept.extend(chunk[j] for j in keep
                    if isinstance(j, int) and 0 <= j < len(chunk))
    return kept
