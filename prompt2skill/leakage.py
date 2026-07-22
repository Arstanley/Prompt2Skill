"""Leakage linter: flag skill text that memorizes validation-task specifics.

Operators only ever see task instructions and rollout traces (never golden
workbooks), so the failure mode is a skill quoting long task-specific spans —
the textual analog of data leakage. We flag suspicious n-gram overlap between
the skill and any val task instruction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[A-Za-z0-9_]+")

# words common to all spreadsheet instructions; never evidence of leakage
_GENERIC = {"the", "a", "in", "of", "to", "and", "file", "xlsx", "sheet", "cell",
            "column", "row", "table", "output", "input", "create", "new", "data",
            "value", "values", "excel", "save", "with", "for", "should", "contains"}


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = [w.lower() for w in _WORD.findall(text)]
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


@dataclass
class LeakageReport:
    flagged: bool
    per_task: dict[str, int]      # task_id -> count of matched long n-grams

    def worst(self) -> tuple[str, int]:
        if not self.per_task:
            return ("", 0)
        tid = max(self.per_task, key=self.per_task.get)  # type: ignore[arg-type]
        return tid, self.per_task[tid]


def check_leakage(skill_text: str, task_instructions: dict[str, str], *,
                  ngram: int = 8, threshold: int = 2) -> LeakageReport:
    """Flag if the skill shares >= threshold distinct {ngram}-grams with one task."""
    skill_grams = _ngrams(skill_text, ngram)
    per_task: dict[str, int] = {}
    for tid, instr in task_instructions.items():
        hits = 0
        for g in _ngrams(instr, ngram) & skill_grams:
            if sum(1 for w in g if w not in _GENERIC) >= ngram // 2:
                hits += 1
        if hits:
            per_task[tid] = hits
    return LeakageReport(flagged=any(v >= threshold for v in per_task.values()),
                         per_task=per_task)
