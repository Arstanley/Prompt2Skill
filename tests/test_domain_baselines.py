import json
import gzip
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from prompt2skill.baselines.domain_skills import (
    author_request, bind_config, completed_score, digest, json_digest,
    normalize_author_output, prepare_skill, verify_source, write_json,
)
from scripts.make_main_table import format_cell
from scripts import domain_skill_baselines as runner


def test_concurrent_shared_split_writes_remain_complete(tmp_path):
    path = tmp_path / "split.json"
    split = {"test": [str(i) for i in range(279)]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: write_json(path, split), range(32)))
    assert json.loads(path.read_text()) == split
    assert list(tmp_path.glob("*.tmp")) == []


def test_partial_or_unbound_summary_cannot_enter_table(tmp_path):
    result = tmp_path / "result.json"
    write_json(result, {"em": 0.5, "n": 10})
    assert completed_score(result) is None
    cfg = {"expected_n": 20}
    write_json(result.with_suffix(".config.json"), cfg)
    write_json(result.with_suffix(".complete.json"), {
        "summary_sha256": digest(result.read_bytes()), "config_sha256": json_digest(cfg),
    })
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        completed_score(result)


def test_completed_result_is_bound_to_its_configuration_and_content(tmp_path):
    result = tmp_path / "result.json"
    cfg = {"expected_n": 20, "skill_sha256": "original"}
    write_json(result, {"test_pass_rate": 0.5, "n": 20, "errors": 0})
    write_json(result.with_suffix(".config.json"), cfg)
    write_json(result.with_suffix(".complete.json"), {
        "summary_sha256": digest(result.read_bytes()), "config_sha256": json_digest(cfg),
    })
    assert completed_score(result) == 0.5
    with pytest.raises(ValueError, match="Configuration changed"):
        bind_config(result.with_suffix(".config.json"), {**cfg, "skill_sha256": "replacement"})
    write_json(result, {"test_pass_rate": 0.9, "n": 20})
    with pytest.raises(ValueError, match="Result changed"):
        completed_score(result)


def test_off_the_shelf_body_and_all_references_survive_packaging(tmp_path):
    cfg = tmp_path / "config"
    source_dir = tmp_path / "runs/sources/qa"
    (source_dir / "references").mkdir(parents=True)
    cfg.mkdir()
    raw = "---\nname: original\ndescription: Original skill\n---\nPreserve this instruction.\n"
    ref = "Preserve the reference, including its original mistakes.\n"
    (source_dir / "SKILL.md").write_text(raw)
    (source_dir / "references/guide.md").write_text(ref)
    source = {"files": [
        {"path": "SKILL.md", "sha256": digest(raw.encode())},
        {"path": "references/guide.md", "sha256": digest(ref.encode())},
    ]}
    write_json(cfg / "manifest.json", {"protocol": "test", "sources": {"qa": source}})
    (cfg / "text_adapter.txt").write_text("Shared application format.")
    skill = prepare_skill("off-the-shelf", "qa", tmp_path / "runs", cfg)
    text = (skill / "SKILL.md").read_text()
    assert "Preserve this instruction.\n" in text
    assert ref in text
    assert prepare_skill("off-the-shelf", "qa", tmp_path / "runs", cfg) == skill
    (source_dir / "references/guide.md").write_text("Edited after seeing results")
    with pytest.raises(ValueError, match="changed pinned source"):
        verify_source(source, source_dir)


def test_author_request_is_domain_only_and_does_not_depend_on_result_files():
    for domain in ("qa", "math", "spreadsheet"):
        request = author_request(domain, "author-model")
        assert [m["role"] for m in request["messages"]] == ["system", "user"]
        text = json.dumps(request).lower()
        for benchmark in ("searchqa", "squad", "aime", "spreadsheetbench"):
            assert benchmark not in text


def test_missing_and_single_evaluation_do_not_claim_three_run_std():
    assert format_cell([]) == "--"
    assert "pmv" not in format_cell([0.5])
    assert "tnote{1}" in format_cell([0.5])
    assert format_cell([0.4, 0.5, 0.6]) == r"\pmv{0.500}{0.100}"


def test_spreadsheet_no_response_is_not_counted_as_model_accuracy(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "spreadsheet_split", lambda: {"test": ["one"]})
    path = tmp_path / "records.jsonl"
    row = {"task_id": "one", "passed": False, "error": None,
           "input_tokens": 0, "output_tokens": 0}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="no-response"):
        runner.validate_spreadsheet_records(path)
    row.update(input_tokens=100, output_tokens=20)
    path.write_text(json.dumps(row) + "\n")
    runner.validate_spreadsheet_records(path)
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="frozen split"):
        runner.validate_spreadsheet_records(path)


@pytest.mark.parametrize("variant,accepted", [
    ("capacity", True), ("unauthorized", False), ("timeout", False),
    ("capacity_but_passed", False), ("different_rollout", False),
])
def test_only_verified_context_rejections_count_as_fixed_budget_failures(tmp_path, monkeypatch, variant, accepted):
    monkeypatch.setattr(runner, "spreadsheet_split", lambda: {"test": ["one"]})
    records = tmp_path / "example-records.jsonl"
    trace = tmp_path / "traces/example/ro-one.jsonl.gz"
    trace.parent.mkdir(parents=True)
    detail = {"error": {"type": "BadRequestError", "code": 400, "param": "input_tokens",
              "message": "This model's maximum context length is 32768 tokens. However, you requested 8192 output tokens and your prompt contains at least 24577 input tokens."}}
    error = "Exception during execution: Error code: 400 - " + repr(detail)
    if variant == "unauthorized":
        error = "Exception during execution: Error code: 401 - unauthorized"
    if variant == "timeout":
        error = "request timed out"
    with gzip.open(trace, "wt") as f:
        f.write(json.dumps({"type": "result", "success": False, "total_turns": 0, "error": error}) + "\n")
    row = {"task_id": "one", "rollout_id": "wrong" if variant == "different_rollout" else "ro-one",
           "passed": variant == "capacity_but_passed", "error": None,
           "input_tokens": 0, "output_tokens": 0, "trace_path": str(trace)}
    records.write_text(json.dumps(row) + "\n")
    if accepted:
        evidence = runner.validate_spreadsheet_records(records)
        assert evidence[0]["reason"] == "context_limit_exceeded"
        assert evidence[0]["trace_sha256"] == digest(trace.read_bytes())
    else:
        with pytest.raises(ValueError, match="no-response"):
            runner.validate_spreadsheet_records(records)


def test_spreadsheet_finalization_preserves_denominator_and_rejects_wrong_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "spreadsheet_split", lambda: {"test": ["one", "two"]})
    result = tmp_path / "example.json"
    native = tmp_path / "agentic/test_eval/example.json"
    write_json(result.with_suffix(".config.json"), {"expected_n": 2})
    write_json(native, {"n": 2, "test_pass_rate": 1.0, "errors": 0})
    rows = [{"task_id": tid, "passed": tid == "one", "input_tokens": 10, "output_tokens": 5}
            for tid in ["one", "two"]]
    native.with_name("example-records.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match="differs from raw records"):
        runner.finalize_spreadsheet_result(result)
    assert not result.with_suffix(".complete.json").exists()
    write_json(native, {"n": 2, "test_pass_rate": 0.5, "errors": 0})
    assert runner.finalize_spreadsheet_result(result) == 0.5
    assert json.loads(result.read_text())["n"] == 2
    assert completed_score(result) == 0.5


def test_author_fenced_metadata_is_normalized_without_regenerating_or_rewriting():
    body = "\n# Instructions\nPreserve all wording.\n"
    content, change = normalize_author_output("```yaml\nname: test\ndescription: test\n```\n" + body)
    assert content == "---\nname: test\ndescription: test\n---\n" + body.rstrip("\n")
    assert change == "yaml-fence-to-frontmatter"


def test_different_author_cannot_overwrite_original_campaign():
    args = SimpleNamespace(author_model="gpt-5.5", author_base_url="https://example.com/v1",
                           runs=runner.RUNS, domains=["qa"])
    with pytest.raises(ValueError, match="isolated --runs"):
        runner.generate(args)


def test_frontier_author_uses_fresh_response_not_qwen_archive(tmp_path, monkeypatch):
    from prompt2skill import llm_bridge

    calls = []
    content = ("---\nname: test\ndescription: General domain instructions\n---\n"
               + "Check the reasoning and provide a clear final answer.\n" * 8)

    class FakeBridge:
        def __init__(self, cfg, ledger):
            assert cfg.model == "gpt-5.5"
            assert not cfg.vllm_extras

        def chat(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return content, {"prompt_tokens": 50, "completion_tokens": 100}

    monkeypatch.setattr(llm_bridge, "LLMBridge", FakeBridge)
    monkeypatch.setattr(runner, "preflight", lambda *args: None)
    args = SimpleNamespace(author_model="gpt-5.5", author_base_url="https://example.com/v1",
                           runs=tmp_path, domains=["qa"])
    runner.generate(args)
    assert len(calls) == 1
    assert calls[0][0] == author_request("qa", "gpt-5.5")["messages"]
    assert calls[0][1] == {"kind": "domain_skill_author", "max_tokens": 6000,
                         "temperature": 0, "seed": 0}
    generation = json.loads((tmp_path / "author/qa/generation.json").read_text())
    assert generation["model"] == "gpt-5.5"
    assert generation["skill_sha256"] == digest((content.strip() + "\n").encode())
    provenance = json.loads((tmp_path / "skills/llm-generated/qa/provenance.json").read_text())
    assert provenance["generation"] == generation
    runner.generate(args)
    assert len(calls) == 1
    args.author_model = None
    with pytest.raises(ValueError, match="Configuration changed"):
        runner.generate(args)


def test_sampling_overrides_are_explicit_and_validated():
    from prompt2skill.llm_bridge import SAMPLING_ENV, sampling_overrides

    assert sampling_overrides({}) == {}
    assert sampling_overrides({SAMPLING_ENV: '{"top_k": 20, "top_p": 0.95}'}) == {"top_k": 20, "top_p": 0.95}
    for bad in ('{"temperature": 0}', '{"top_k": 0}', '{"top_p": 1.5}', '{"top_k": true}', '{}'):
        with pytest.raises(ValueError):
            sampling_overrides({SAMPLING_ENV: bad})
    _, env = runner.command_for("spreadsheet", "qwen32b", runner.ROOT, runner.ROOT / "x.json",
                                "http://127.0.0.1:8000/v1", 3, {"top_p": 0.95, "top_k": 20})
    assert json.loads(env[SAMPLING_ENV]) == {"top_k": 20, "top_p": 0.95}
    _, env = runner.command_for("spreadsheet", "qwen32b", runner.ROOT, runner.ROOT / "x.json",
                                "http://127.0.0.1:8000/v1", 3)
    assert SAMPLING_ENV not in env


def test_campaign_stop_control_is_required_and_terminates_running_child(tmp_path, monkeypatch):
    import sys
    import time

    stop = tmp_path / "EXPERIMENTS_STOPPED.json"
    monkeypatch.setattr(runner, "STOP_FILE", stop)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    assert not runner.campaign_allowed("scope")
    write_json(stop, {"allowed_campaigns": ["scope"]})
    assert runner.campaign_allowed("scope")
    with (tmp_path / "ok.log").open("w") as log:
        runner.run_child([sys.executable, "-c", "pass"], {}, log, "scope", poll_s=0.05)
    write_json(stop, {"allowed_campaigns": []})
    started = time.monotonic()
    with (tmp_path / "stop.log").open("w") as log, pytest.raises(RuntimeError, match="stopped"):
        runner.run_child([sys.executable, "-c", "import time; time.sleep(60)"], {}, log, "scope", poll_s=0.05)
    assert time.monotonic() - started < 30
