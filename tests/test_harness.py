"""Markdown-agent harness: loader, registry coverage, calibrate tool."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.harness.loader import list_skills, load_agent, load_skill_doc  # noqa: E402
from prompt2skill.harness.tools import OPTIMIZERS, TOOL_REGISTRY, calibrate_package  # noqa: E402


def test_agents_parse_and_request_known_tools():
    for name in ("data-agent", "modeling-agent"):
        a = load_agent(name)
        assert a.name == name and a.body and a.max_steps > 0
        missing = [t for t in a.tools if t not in TOOL_REGISTRY]
        assert not missing, f"{name} requests unknown tools: {missing}"


def test_every_optimizer_has_a_skill_doc():
    skills = set(list_skills())
    for opt in OPTIMIZERS:
        assert opt in skills
        assert "run_optimizer" in load_skill_doc(opt)
    assert "taskpackage" in skills


def test_unknown_skill_doc_lists_available():
    msg = load_skill_doc("nope")
    assert msg.startswith("error:") and "gepa" in msg


def test_calibrate_package_ok_and_failure(tmp_path):
    items = [{"id": f"i{k}", "input": f"question {k}",
              "reference_output": f"answer{k}"} for k in range(3)]
    (tmp_path / "items.json").write_text(json.dumps(items))
    (tmp_path / "verify.py").write_text(
        "def verify(item, response, workdir):\n"
        "    ok = item['reference_output'] in str(response)\n"
        "    return ok, '' if ok else 'mismatch'\n")
    rep = json.loads(calibrate_package(str(tmp_path)))
    assert rep["ok"] and rep["calibration"]["ref_accepted"] == 3

    (tmp_path / "verify.py").write_text(
        "def verify(item, response, workdir):\n    return True, ''\n")
    rep2 = json.loads(calibrate_package(str(tmp_path)))
    assert not rep2["ok"]  # accepts corrupted outputs -> must fail
