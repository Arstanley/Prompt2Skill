import gzip
import json
from pathlib import Path

from prompt2skill.rollout.benchflow import build_command, harvest_trial, persist_traces


def make_trial(jobs_dir: Path, reward, cost=0.12, error=None) -> Path:
    trial = jobs_dir / "trial-001"
    trial.mkdir(parents=True)
    result = {
        "rewards": {"reward": reward},
        "model_info": {"cost_usd": cost, "n_input_tokens": 1000,
                       "n_output_tokens": 200, "n_cache_tokens": 800},
        "agent": "claude-code",
    }
    if error:
        result["error"] = error
    (trial / "result.json").write_text(json.dumps(result))
    with open(trial / "trajectory.jsonl", "w") as f:
        f.write(json.dumps({"steps": [{"tool_calls": [{"name": "Skill"}]}]}) + "\n")
    (trial / "verifier").mkdir()
    (trial / "verifier" / "test-stdout.txt").write_text("2 passed")
    return trial


def test_build_command_with_and_without_skill(tmp_path):
    cmd = build_command("bench", tmp_path / "task", "claude-code", "m", "docker",
                        tmp_path / "jobs", tmp_path / "skill")
    s = " ".join(cmd)
    assert "--skill-mode with-skill" in s and f"--skills-dir {tmp_path / 'skill'}" in s
    cmd = build_command("bench", tmp_path / "task", "claude-code", "m", "docker",
                        tmp_path / "jobs", None)
    s = " ".join(cmd)
    assert "--skill-mode no-skill" in s and "--skills-dir" not in s


def test_harvest_pass_fail_and_missing(tmp_path):
    make_trial(tmp_path / "a", reward=1)
    got = harvest_trial(tmp_path / "a")
    assert got["reward"] == 1 and abs(got["cost_usd"] - 0.12) < 1e-9
    assert got["cache_read_tokens"] == 800

    make_trial(tmp_path / "b", reward=0, error="AgentTimeoutError")
    got = harvest_trial(tmp_path / "b")
    assert got["reward"] == 0 and got["error"] == "AgentTimeoutError"

    (tmp_path / "c").mkdir()
    assert harvest_trial(tmp_path / "c")["reward"] is None


def test_persist_traces_gzips_trajectory(tmp_path):
    trial = make_trial(tmp_path / "jobs", reward=1)
    traces = tmp_path / "traces"
    out = persist_traces(trial, traces, "ro-x")
    assert out and Path(out).name == "ro-x.jsonl.gz"
    with gzip.open(out, "rt") as f:
        assert "Skill" in f.read()
    assert (traces / "ro-x.verifier.txt").read_text() == "2 passed"
