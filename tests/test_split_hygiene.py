from pathlib import Path

import pytest

from prompt2skill.graph.model import EvalRecord, summarize
from prompt2skill.bench.splits import load_skillopt_split
from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter

REPO = Path(__file__).resolve().parents[1] / "third_party" / "Trace2Skill"


def test_train_records_never_score():
    recs = [
        EvalRecord("r1", "n", "v1", 0, True, split="val"),
        EvalRecord("r2", "n", "v2", 0, False, split="val"),
        EvalRecord("r3", "n", "t1", 0, True, split="train"),
        EvalRecord("r4", "n", "t2", 0, True, split="train"),
    ]
    s, cells = summarize("n", recs)
    assert s.n == 2 and s.passes == 1          # only val counted
    assert cells == {("v1", 0), ("v2", 0)}     # train cells invisible to allocator
