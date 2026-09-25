from pathlib import Path
import sys

import pytest

from prompt2skill.agents.tools import _safe, _worker_python
from prompt2skill.llm_bridge import solver_config


def test_worker_defaults_to_current_interpreter(monkeypatch):
    monkeypatch.delenv("P2S_WORKER_PYTHON", raising=False)
    assert _worker_python() == sys.executable
    monkeypatch.setenv("P2S_WORKER_PYTHON", "/custom/python")
    assert _worker_python() == "/custom/python"


def test_workspace_sibling_with_same_prefix_is_rejected(tmp_path, monkeypatch):
    ws = tmp_path / "work"
    ws.mkdir()
    monkeypatch.setenv("P2S_WORKSPACE", str(ws))
    assert _safe("inside.txt") == ws / "inside.txt"
    with pytest.raises(ValueError, match="escapes"):
        _safe("../work-other/secret.txt")


def test_solver_and_author_credentials_are_separate(monkeypatch):
    monkeypatch.setenv("P2S_SOLVER_API_KEY", "solver-test-key")
    monkeypatch.setenv("P2S_AGENT_API_KEY", "author-test-key")
    assert solver_config("https://solver.example/v1", "solver").api_key == "solver-test-key"
    assert solver_config("https://author.example/v1", "author", api_key_env="P2S_AGENT_API_KEY").api_key == "author-test-key"
    assert solver_config("http://127.0.0.1:8000/v1", "local").vllm_extras
    assert not solver_config("https://localhost.example/v1", "remote").vllm_extras


def test_markdown_resources_are_available():
    from prompt2skill.harness.loader import load_agent, load_skill_doc
    assert load_agent("data-agent").body
    assert load_skill_doc("gepa")
    from importlib.resources import files
    root = files("prompt2skill") / "resources/skillopt"
    assert (root / "LICENSE.md").is_file()
    assert (root / "prompts/analyst_error.md").is_file()
