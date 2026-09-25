from pathlib import Path

import pytest

from prompt2skill.bench.skillsbench import SkillsBenchAdapter
from prompt2skill.bench.splits import freeze_split, make_split

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "skillsbench"

pytestmark = pytest.mark.skipif(not (ROOT / "tasks").is_dir(),
                                reason="skillsbench submodule not checked out")


def test_discover_all_real_tasks():
    tasks = SkillsBenchAdapter(ROOT).discover()
    assert len(tasks) == 87
    domains = {t.domain for t in tasks}
    assert "office-white-collar" in domains and "software-engineering" in domains
    assert len(domains) == 8
    t = next(t for t in tasks if t.task_id == "sales-pivot-analysis")
    assert "pivot" in t.instructions.lower()
    assert t.domain == "office-white-collar"
    assert t.meta["agent_timeout_sec"] == 900.0


def test_domain_filter_and_capability_description():
    ad = SkillsBenchAdapter(ROOT)
    fin = ad.discover(["finance-economics"])
    assert 0 < len(fin) < 20 and all(t.domain == "finance-economics" for t in fin)
    desc = ad.capability_description("finance-economics")
    assert "finance-economics" in desc and str(len(fin)) in desc


def test_split_deterministic_and_frozen(tmp_path):
    tasks = SkillsBenchAdapter(ROOT).discover(["office-white-collar"])
    s1 = make_split(tasks, seed=7, val_tasks=8, test_tasks=4)
    s2 = make_split(tasks, seed=7, val_tasks=8, test_tasks=4)
    assert s1 == s2
    assert len(s1["val"]) == 8 and len(s1["test"]) == 4
    assert not set(s1["val"]) & set(s1["test"])

    frozen = freeze_split(tmp_path, tasks, seed=7, val_tasks=8, test_tasks=4)
    # a different seed on resume must NOT change the frozen split
    again = freeze_split(tmp_path, tasks, seed=99, val_tasks=8, test_tasks=4)
    assert again == frozen
