"""Tools handed to the data agent (smolagents CodeAgent).

Retrieval-first toolbox: real Wikipedia, real HF datasets, live web search.
The agent also has native Python execution for processing and file writing.
"""
from __future__ import annotations

from smolagents import tool


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for article titles matching a query.

    Args:
        query: search terms
    """
    import wikipedia
    try:
        return "\n".join(wikipedia.search(query, results=10))
    except Exception as e:
        return f"error: {e}"


@tool
def get_wikipedia_page(title: str) -> str:
    """Fetch the plain text of a Wikipedia article (truncated to ~8000 chars).

    Args:
        title: exact article title (use search_wikipedia first)
    """
    import wikipedia
    try:
        page = wikipedia.page(title, auto_suggest=False)
        return page.content[:8000]
    except Exception as e:
        return f"error: {e}"


@tool
def search_hf_datasets(query: str) -> str:
    """Search HuggingFace Hub for datasets.

    Args:
        query: search terms describing the dataset you want
    """
    from huggingface_hub import HfApi
    try:
        rows = HfApi().list_datasets(search=query, limit=10)
        return "\n".join(f"{d.id} (downloads={d.downloads})" for d in rows)
    except Exception as e:
        return f"error: {e}"


@tool
def peek_hf_dataset(dataset_id: str, config: str = "", split: str = "train") -> str:
    """Stream the first 3 rows of a HuggingFace dataset to inspect its schema.

    Args:
        dataset_id: hub id like 'mandarjoshi/trivia_qa'
        config: dataset config name if required (empty for default)
        split: which split to peek
    """
    import json
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset_id, config or None, streaming=True, split=split)
        rows = []
        for i, r in enumerate(ds):
            rows.append(json.dumps(r, default=str)[:800])
            if i >= 2:
                break
        return "\n---\n".join(rows) or "empty"
    except Exception as e:
        return f"error: {e}"


@tool
def web_search(query: str) -> str:
    """Web search returning titles and snippets.

    Args:
        query: search terms
    """
    try:
        from duckduckgo_search import DDGS
        with DDGS() as d:
            rows = list(d.text(query, max_results=8))
        return "\n".join(f"{r['title']}: {r['body'][:200]}" for r in rows)
    except Exception as e:
        return f"error: {e}"


ALL_TOOLS = [search_wikipedia, get_wikipedia_page, search_hf_datasets,
             peek_hf_dataset, web_search]
