from pathlib import Path

import pytest

from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter
from prompt2skill.rollout.t2s_local import bootstrap_t2s, stage_skills_root

REPO = Path(__file__).resolve().parents[1] / "third_party" / "Trace2Skill"

pytestmark = pytest.mark.skipif(not REPO.is_dir(), reason="Trace2Skill submodule missing")


@pytest.fixture(scope="module")
def adapter():
    return SpreadsheetBenchAdapter(REPO)


def test_discover_400_tasks(adapter):
    tasks = adapter.discover()
    assert len(tasks) == 400
    types = {t.meta["instruction_type"] for t in tasks}
    assert types == {"Cell-Level Manipulation", "Sheet-Level Manipulation"}
    t = tasks[0]
    assert adapter.init_file(t).exists(), "init workbook missing on disk"
    assert adapter.golden_file(t).exists(), "golden workbook missing on disk"
    assert t.meta["answer_position"]


def test_real_scorer_discriminates(adapter):
    """Their deterministic comparator: golden==golden passes, init!=golden fails."""
    bootstrap_t2s(REPO)
    import spreadsheetbench_support

    task = adapter.discover()[0]
    golden = str(adapter.golden_file(task))
    ok, msg = spreadsheetbench_support.compare_workbooks(
        golden, golden, task.meta["answer_position"])
    assert ok, f"golden vs golden should pass: {msg}"

    # find a task where init differs from golden at the answer range (most do)
    for t in adapter.discover()[:10]:
        ok, _ = spreadsheetbench_support.compare_workbooks(
            str(adapter.golden_file(t)), str(adapter.init_file(t)),
            t.meta["answer_position"])
        if not ok:
            return
    pytest.fail("no discriminating task found among first 10")


def test_their_loader_covers_all_tasks(adapter):
    bootstrap_t2s(REPO)
    from spreadsheet_agent.runner import SpreadsheetBenchRunner

    runner = SpreadsheetBenchRunner(agent=None, data_path=str(adapter.data_dir))
    ids = {str(i.id) for i in runner.load_data()}
    ours = {t.task_id for t in adapter.discover()}
    assert ids == ours


def test_stage_skills_root(tmp_path):
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: test skill\n---\n# my skill")
    (cand / "references").mkdir()
    (cand / "references" / "a.md").write_text("ref")
    root = stage_skills_root(cand, tmp_path / "root")
    assert "# my skill" in (root / "xlsx" / "SKILL.md").read_text()
    assert (root / "xlsx" / "references" / "a.md").exists()

    bootstrap_t2s(REPO)
    from spreadsheet_agent.agents.cli_skill_preloaded_agent import discover_skills

    metas = discover_skills(str(root))
    assert len(metas) == 1
