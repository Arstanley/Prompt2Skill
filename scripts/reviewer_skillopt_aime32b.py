"""One official SkillOpt AIME run paired with the archived Qwen3-32B P2S run."""
import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/reviewer-skillopt-aime32b"
RUN = "aime-r1"
SOURCE = "work/loop-math-rgpt"
P2S_EVAL = "runs/math-evals/math-autoloop-rgpt.json"
MODEL = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
DRIVER_SHA256 = "82e0be5a02e09efa46444cbae14747696a42bec94f5018195017d0fd712d7c42"


def configure():
    driver_path = ROOT / "scripts/reviewer_skillopt_extend.py"
    specification = importlib.util.spec_from_file_location("reviewer_skillopt_shared", driver_path)
    driver = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(driver)
    assert driver.file_sha256(driver_path) == DRIVER_SHA256, "Shared driver changed"
    original_enabled = driver.enabled

    def enabled():
        if (ROOT / "runs/reviewer-skillopt-extend/STOP").exists():
            raise RuntimeError("Parent campaign STOP file present")
        original_enabled()

    driver.OUT = OUT
    driver.RUNS = {RUN: {"task": "aime", "source": SOURCE, "seed": 0, "p2s_eval": P2S_EVAL}}
    driver.SOLVER = {**driver.SOLVER, "aime": MODEL}
    driver.enabled = enabled
    driver.test_label = lambda run, rep: "math-skillopt-32b-aime-r1" + ("" if rep == 1 else f"-r{rep}")
    return driver


def check(driver):
    driver.enabled()
    upstream = driver.read(ROOT / "runs/reviewer-skillopt/upstream-manifest.json")
    for path, expected in upstream["files"].items():
        assert driver.file_sha256(driver.UPSTREAM / path) == expected, path
    state = driver.read(ROOT / SOURCE / "state.json")
    assert state["spec"]["match_mode"] == "numeric"
    assert state["spec"]["seed_skill"].strip() == driver.skill_body(ROOT / SOURCE / "seed_skill/SKILL.md").strip()
    train_inputs = {item["input"] for item in state["train"]}
    validation_inputs = {item["input"] for item in state["frozen_val"]}
    assert not train_inputs & validation_inputs, "Archived train and validation pools overlap"
    cap = driver.p2s_solver_rollouts(SOURCE)
    assert cap == 4368
    baseline = driver.read(ROOT / P2S_EVAL)
    assert baseline["n"] == 120
    print(json.dumps({"solver": MODEL, "editor": driver.EDITOR_MODEL, "source": SOURCE,
                      "train_n": len(state["train"]), "validation_n": len(state["frozen_val"]),
                      "solver_cap": cap, "paired_p2s_test_pass_rate": baseline["test_pass_rate"],
                      "model_revision": REVISION}), flush=True)


def prepare(driver):
    check(driver)
    driver.prepare_run(RUN)
    run_directory = OUT / "runs" / RUN
    inputs = [run_directory / name for name in ("seed.md", "native-config.json", "manifest.json")]
    inputs.extend(sorted((run_directory / "data").rglob("items.json")))
    driver.freeze(OUT / "protocol.json", {
        "scope": driver.SCOPE, "run": RUN, "solver": MODEL, "editor": driver.EDITOR_MODEL,
        "model_revision": REVISION, "shared_driver_sha256": DRIVER_SHA256,
        "wrapper_sha256": driver.file_sha256(Path(__file__)),
        "upstream_commit": driver.UPSTREAM_COMMIT, "upstream_version": driver.SKILLOPT_VERSION,
        "paired_source": SOURCE, "paired_evaluation": P2S_EVAL,
        "input_sha256": {str(path.relative_to(OUT)): driver.file_sha256(path) for path in inputs},
        "authorization": "User requested one SkillOpt AIME run with Qwen3-32B; preserve completed 8B and SpreadsheetBench artifacts.",
        "selection": "Official trainer best_skill.md; no external selector or test-time skill selection",
        "solver_settings": {"temperature": 0, "seed": 0, "max_tokens": 7000, "thinking": False},
        "report": "Single optimization run; no sample standard deviation"})


def verify_prepared(driver):
    driver.enabled()
    protocol = driver.read(OUT / "protocol.json")
    assert protocol["wrapper_sha256"] == driver.file_sha256(Path(__file__)), "Wrapper changed after preparation"
    for path, expected in protocol["input_sha256"].items():
        assert driver.file_sha256(OUT / path) == expected, "Prepared input changed: " + path
    manifest = driver.read(OUT / "runs" / RUN / "manifest.json")
    assert driver.file_sha256(ROOT / SOURCE / "state.json") == manifest["p2s_state_sha256"]
    assert driver.file_sha256(ROOT / SOURCE / "budget.jsonl") == manifest["p2s_budget_sha256"]
    assert manifest["solver_model"] == MODEL and manifest["solver_cap"] == 4368


def report(driver):
    verify_prepared(driver)
    record = driver.read(OUT / "runs" / RUN / "skillopt.json")
    evaluation = driver.read(OUT / "test-evals/math/math-skillopt-32b-aime-r1.json")
    baseline = driver.read(ROOT / P2S_EVAL)
    assert not evaluation.get("errors")
    calls = [driver.read(path) for path in (OUT / "runs" / RUN / "editor-calls").glob("*.json")]
    costs = [call.get("reported_cost_usd") for call in calls]
    summary = {"run": RUN, "solver": MODEL, "editor": driver.EDITOR_MODEL,
               "test_pass_rate": evaluation["test_pass_rate"], "test_n": evaluation["n"],
               "paired_p2s_test_pass_rate": baseline["test_pass_rate"],
               "solver_evaluations": record["solver_evaluations"], "solver_cap": record["solver_cap"],
               "stop_reason": record["stop_reason"], "unchanged_from_initial": record["unchanged_from_initial"],
               "editor_input_tokens": sum(call["usage"].get("prompt_tokens", 0) for call in calls),
               "editor_output_tokens": sum(call["usage"].get("completion_tokens", 0) for call in calls),
               "reported_editor_cost_usd": sum(costs) if all(cost is not None for cost in costs) else None,
               "optimization_runs": 1, "sample_std": None}
    driver.write(OUT / "results.json", summary)
    cost = summary["reported_editor_cost_usd"]
    lines = ["# SkillOpt AIME: Qwen3-32B", "",
             "One official SkillOpt v0.2.0 optimization run, GPT-5.5 editor, paired with the archived Qwen3-32B P2S run. "
             "The reflection/validation pools, initial skill, and solver-call cap come from that paired run. "
             "Completed Qwen3-8B and SpreadsheetBench artifacts were not modified.", "",
             "| Method | AIME test pass rate | Optimization runs |", "|---|---:|---:|",
             f"| P2S (paired archived run) | {100 * baseline['test_pass_rate']:.2f}% | 1 |",
             f"| SkillOpt | {100 * evaluation['test_pass_rate']:.2f}% | 1 |", "",
             f"- Solver evaluations: {record['solver_evaluations']}/{record['solver_cap']}; stop reason: `{record['stop_reason']}`.",
             f"- `unchanged_from_initial`: `{str(record['unchanged_from_initial']).lower()}`.",
             f"- Editor tokens: {summary['editor_input_tokens']:,} input; {summary['editor_output_tokens']:,} output.",
             f"- Reported editor cost: {'unavailable' if cost is None else '$' + format(cost, '.6f')}.",
             f"- Test items: {evaluation['n']}. No optimization-run sample standard deviation is available.",
             f"- Model revision: `{REVISION}`; BF16, temperature 0, solver seed 0, 7,000-token cap, thinking off.",
             "- Serving: tensor parallelism over idle local GPUs; solver concurrency 144, test concurrency 128; native editor workers unchanged.", ""]
    (ROOT / "paper/reviewer_skillopt_aime32b.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "prepare", "optimize", "test", "report"))
    args = parser.parse_args()
    driver = configure()
    if args.command == "check":
        check(driver)
    elif args.command == "prepare":
        prepare(driver)
    elif args.command == "optimize":
        verify_prepared(driver)
        driver.optimize(RUN)
    elif args.command == "test":
        verify_prepared(driver)
        driver.test(RUN, 1)
    else:
        report(driver)


if __name__ == "__main__":
    main()