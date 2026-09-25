"""Frontier seam + generic files-mode contract (materialize, add_items)."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.agents.frontier import agent_model, data_bridge, frontier_config  # noqa: E402
from prompt2skill.bench.taskpkg_files import materialize_items  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("P2S_DATA_AGENT_MODEL", "P2S_DATA_AGENT_BASE_URL",
              "P2S_DATA_AGENT_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


class TestFrontierSeam:
    def test_unset_falls_back_to_none(self):
        assert frontier_config() is None

    def test_data_bridge_passthrough_when_unset(self):
        sentinel = object()
        assert data_bridge(sentinel) is sentinel

    def test_claude_infers_anthropic_endpoint(self, monkeypatch):
        monkeypatch.setenv("P2S_DATA_AGENT_MODEL", "claude-sonnet-4-5")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        cfg = frontier_config()
        assert "anthropic.com" in cfg.base_url
        assert cfg.vllm_extras is False

    def test_gpt_infers_openai_endpoint(self, monkeypatch):
        monkeypatch.setenv("P2S_DATA_AGENT_MODEL", "gpt-4.1")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        assert "openai.com" in frontier_config().base_url

    def test_missing_key_is_loud(self, monkeypatch):
        monkeypatch.setenv("P2S_DATA_AGENT_MODEL", "claude-sonnet-4-5")
        with pytest.raises(RuntimeError, match="API key"):
            frontier_config()

    def test_unknown_model_needs_base_url(self, monkeypatch):
        monkeypatch.setenv("P2S_DATA_AGENT_MODEL", "mystery-lm")
        with pytest.raises(ValueError, match="P2S_DATA_AGENT_BASE_URL"):
            frontier_config()

    def test_agent_model_local_fallback(self):
        m = agent_model("http://127.0.0.1:8000/v1", "Qwen/Qwen3-32B")
        assert m.model_id == "Qwen/Qwen3-32B"


class TestMaterializeItems:
    def _stage(self, tmp_path, iid, script):
        d = tmp_path / "files" / iid
        d.mkdir(parents=True)
        (d / "build.py").write_text(script)

    def test_text_items_pass_through(self, tmp_path):
        kept, dropped = materialize_items(tmp_path, [{"id": "t1", "input": "x"}])
        assert [i["id"] for i in kept] == ["t1"] and not dropped

    def test_build_script_materializes_declared_files(self, tmp_path):
        self._stage(tmp_path, "a", "open('data.txt','w').write('1')\n"
                                   "open('expected_data.txt','w').write('2')\n")
        item = {"id": "a", "input": "edit it", "files": ["data.txt"],
                "reference_files": ["expected_data.txt"]}
        kept, dropped = materialize_items(tmp_path, [item])
        assert kept and not dropped
        assert (tmp_path / "files/a/expected_data.txt").read_text() == "2"

    def test_missing_declared_file_drops_item(self, tmp_path):
        self._stage(tmp_path, "b", "open('data.txt','w').write('1')\n")
        item = {"id": "b", "input": "x", "files": ["data.txt"],
                "reference_files": ["expected_data.txt"]}
        kept, dropped = materialize_items(tmp_path, [item])
        assert not kept and "did not create" in dropped["b"]

    def test_no_build_script_drops_item(self, tmp_path):
        kept, dropped = materialize_items(
            tmp_path, [{"id": "c", "input": "x", "files": ["f.txt"]}])
        assert not kept and "build.py" in dropped["c"]

    def test_failing_script_drops_item(self, tmp_path):
        self._stage(tmp_path, "d", "raise SystemExit('boom')")
        kept, dropped = materialize_items(
            tmp_path, [{"id": "d", "input": "x", "files": ["f.txt"]}])
        assert not kept and "script failed" in dropped["d"]


class TestAddItemsGrounding:
    def test_ungrounded_ref_rejected_with_contract_flag(self, tmp_path):
        (tmp_path / "item_contract.json").write_text(
            json.dumps({"min_input_chars": 10, "require_grounded": True}))
        os.environ["P2S_WORKSPACE"] = str(tmp_path)
        from prompt2skill.agents.tools import add_items
        msg = add_items(json.dumps([
            {"id": "g1", "input": "The Ming dynasty built the wall. CLUE: ...",
             "reference_output": "What is the Ming dynasty?"},
            {"id": "g2", "input": "The Ming dynasty built the wall. CLUE: ...",
             "reference_output": "the Ming Dynasty"}]))
        assert "accepted 1" in msg and "g1" in msg and "verbatim" in msg


class TestAddItemsFilesMode:
    def _call(self, tmp_path, items):
        os.environ["P2S_WORKSPACE"] = str(tmp_path)
        from prompt2skill.agents.tools import add_items
        return add_items(json.dumps(items))

    def test_files_item_requires_staged_build_py(self, tmp_path):
        msg = self._call(tmp_path, [{"id": "x1", "input": "short",
                                     "reference_output": "done",
                                     "files": ["a.xlsx"]}])
        assert "build*.py" in msg and "accepted 0" in msg

    def test_files_item_accepted_with_build_py_and_keys_kept(self, tmp_path):
        d = tmp_path / "files" / "x2"
        d.mkdir(parents=True)
        (d / "build.py").write_text("pass")
        msg = self._call(tmp_path, [{"id": "x2", "input": "short instruction",
                                     "reference_output": "done",
                                     "files": ["a.xlsx"],
                                     "reference_files": ["expected_a.xlsx"]}])
        assert "accepted 1" in msg
        row = json.loads((tmp_path / "items.jsonl").read_text().splitlines()[0])
        assert row["files"] == ["a.xlsx"]
        assert row["reference_files"] == ["expected_a.xlsx"]
