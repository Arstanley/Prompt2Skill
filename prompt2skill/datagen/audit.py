"""Pool audit: grounding, dedupe, and benchmark-leakage checks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..leakage import _ngrams  # same n-gram machinery


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


_STOP = {"what", "which", "who", "whom", "whose", "where", "when", "why", "how",
         "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "to",
         "for", "and", "or", "did", "does", "do", "name"}


def _content_words(q: str) -> frozenset:
    return frozenset(w for w in _norm(q).split() if w not in _STOP)


@dataclass
class AuditReport:
    n_in: int = 0
    n_kept: int = 0
    dropped_ungrounded: int = 0
    dropped_duplicate: int = 0
    dropped_benchmark_overlap: int = 0
    notes: list[str] = field(default_factory=list)


def audit_pool(items: list[dict], *, benchmark_texts: list[str] | None = None,
               ngram: int = 8, overlap_threshold: int = 1) -> tuple[list[dict], AuditReport]:
    """Filter items: answer must appear in context (grounding), near-duplicate
    questions dropped, and any item sharing long n-grams with benchmark
    val/test instructions dropped (pool must not reproduce benchmark items)."""
    rep = AuditReport(n_in=len(items))
    bench_grams = set()
    for t in benchmark_texts or []:
        bench_grams |= _ngrams(t, ngram)

    kept: list[dict] = []
    seen_q: set[frozenset] = set()
    for it in items:
        ans = _norm(str(it.get("answers", [""])[0]))
        ctx = _norm(str(it.get("context", "")))
        if not ans or ans not in ctx:
            rep.dropped_ungrounded += 1
            continue
        qwords = _content_words(it.get("question", ""))
        if not qwords or any(len(qwords & s) / max(1, len(qwords | s)) > 0.6
                             for s in seen_q):
            rep.dropped_duplicate += 1
            continue
        if bench_grams and len(_ngrams(it.get("question", ""), ngram) & bench_grams) >= overlap_threshold:
            rep.dropped_benchmark_overlap += 1
            continue
        seen_q.add(qwords)
        kept.append(it)
    rep.n_kept = len(kept)
    return kept, rep
