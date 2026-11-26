import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def report():
    spec = importlib.util.spec_from_file_location("component_report", ROOT/"scripts/report_component_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_differences_use_only_matched_replicates(report):
    rows = [dict(task="squad", seed=s, arm=a, score=v) for s, a, v in
            [(0, "full", .5), (1, "full", .6), (0, "data_synthetic", .6), (2, "data_synthetic", .9)]]
    result = next(x for x in report.paired(rows) if x["task"] == "squad" and x["arm"] == "data_synthetic")
    assert result["n_pairs"] == 1
    assert result["mean_difference"] == pytest.approx(.1)
    assert result["sd_difference"] is None
    assert report.cell([]) == "—"


def test_quality_duplicate_judgments_are_not_counted_as_evidence(tmp_path, report):
    row = {"task": "squad", "seed": 0, "arm": "full"}
    batch = {"items": [{"id": "a"}, {"id": "b"}], "response": json.dumps([
        {"id": "a", "input_fits": True, "reference": "supported"},
        {"id": "b", "input_fits": True, "reference": "supported"},
        {"id": "b", "input_fits": False, "reference": "incorrect"}])}
    report.write_json(tmp_path/"runs/squad/rep0/full/quality-audit.json", {"batches": [batch]})
    result = report.quality([row], tmp_path)[0]
    assert result["sampled"] == 2
    assert result["supported"] == result["unparsed"] == 1
    assert result["input_judged"] == 1
