"""Fetch, freeze, generate, and evaluate domain skill baselines.

Examples:
  .venv/bin/python scripts/domain_skill_baselines.py fetch
  .venv/bin/python scripts/domain_skill_baselines.py generate
  .venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen8b --dry-run
  .venv/bin/python scripts/domain_skill_baselines.py run --solvers qwen8b
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import gzip
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt2skill.baselines.domain_skills import (  # noqa: E402
    BENCHMARKS, CONDITIONS, CONFIG, DOMAINS, RUNS, SOLVERS,
    author_request, bind_config, completed_score, digest, json_digest,
    manifest, normalize_author_output, prepare_skill, result_path, validated_score, verify_source, write_json,
)
from prompt2skill.llm_bridge import SAMPLING_ENV, sampling_overrides  # noqa: E402

STOP_FILE = ROOT / "runs/EXPERIMENTS_STOPPED.json"


def campaign_allowed(scope: str, path: Path | None = None) -> bool:
    """Retry transient replacement/read errors, but never bypass a stop."""
    path = STOP_FILE if path is None else path
    for attempt in range(6):
        try:
            return scope in json.loads(path.read_text()).get("allowed_campaigns", [])
        except (OSError, json.JSONDecodeError):
            if attempt < 5:
                time.sleep(0.25 * 2 ** attempt)
    return False


def run_child(cmd: list[str], env: dict, log, campaign: str | None, poll_s: float = 30) -> None:
    if not campaign:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return
    child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    try:
        while True:
            try:
                code = child.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                if not campaign_allowed(campaign):
                    raise RuntimeError(f"Campaign {campaign} stopped by experiment control")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def api_key() -> str:
    return os.environ.get("P2S_AGENT_API_KEY") or os.environ.get("P2S_DATA_AGENT_API_KEY") or "EMPTY"


def local_endpoint(base: str) -> bool:
    return urlsplit(base).hostname in {"127.0.0.1", "localhost", "::1"}


def public_endpoint(base: str) -> str:
    parsed = urlsplit(base)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Endpoint must not contain credentials, query parameters, or fragments")
    return base


def preflight(base: str, model: str) -> None:
    key = "EMPTY" if local_endpoint(base) else api_key()
    request = urllib.request.Request(base.rstrip("/") + "/models",
                                     headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            models = json.load(response).get("data", [])
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{urlsplit(base).hostname}: HTTP {exc.code}") from None
    except OSError:
        raise RuntimeError(f"{urlsplit(base).hostname}: model endpoint unavailable") from None
    ids = {entry.get("id") for entry in models}
    if local_endpoint(base) and model not in ids:
        raise RuntimeError(f"Model {model} is not served by {base}")


def fetch(args) -> None:
    for domain in args.domains:
        source = manifest()["sources"][domain]
        for entry in source["files"]:
            target = args.runs / "sources" / domain / entry["path"]
            if target.exists():
                if digest(target.read_bytes()) != entry["sha256"]:
                    raise ValueError(f"Existing source has changed: {target}")
                continue
            url = (f"https://raw.githubusercontent.com/{source['repository']}/"
                   f"{source['commit']}/{entry['upstream_path']}")
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            if digest(data) != entry["sha256"]:
                raise ValueError(f"Upstream checksum mismatch: {url}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        verify_source(source, args.runs / "sources" / domain)
        print(prepare_skill("off-the-shelf", domain, args.runs), flush=True)


def generate(args) -> None:
    from prompt2skill.budget import BudgetLedger
    from prompt2skill.llm_bridge import LLMBridge, LLMConfig
    import yaml

    model = args.author_model or manifest()["author_model"]
    base = public_endpoint(args.author_base_url)
    if model != manifest()["author_model"] and args.runs.resolve() == RUNS.resolve():
        raise ValueError("A different author requires an isolated --runs directory")
    bridge = None
    for domain in args.domains:
        out = args.runs / "author" / domain
        request = author_request(domain, model)
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bind_config(out / "request.json", request)
            if (out / "generation.json").exists():
                print(prepare_skill("llm-generated", domain, args.runs), flush=True)
                continue
            response_path = out / "response.json"
            if response_path.exists():
                saved = json.loads(response_path.read_text())
            elif (CONFIG / "generated" / domain / "response.json").exists() and model == manifest()["author_model"]:
                # Reuse the paper's exact one-shot output when reproducing the
                # frozen baseline in a clean checkout, without another API call.
                archive = CONFIG / "generated" / domain
                if json.loads((archive / "request.json").read_text()) != request:
                    raise ValueError(f"Archived author request differs: {domain}")
                generation = json.loads((archive / "generation.json").read_text())
                saved = json.loads((archive / "response.json").read_text())
                archived_text, _ = normalize_author_output(saved["content"])
                if digest((archived_text + "\n").encode()) != generation["skill_sha256"]:
                    raise ValueError(f"Archived author response differs: {domain}")
                write_json(response_path, saved)
            else:
                if bridge is None:
                    preflight(base, model)
                    cfg = LLMConfig(base_url=base, model=model,
                                    api_key="EMPTY" if local_endpoint(base) else api_key(),
                                    vllm_extras=local_endpoint(base), timeout_s=300)
                    bridge = LLMBridge(cfg, BudgetLedger(args.runs / "author/budget.jsonl"))
                content, usage = bridge.chat(
                    request["messages"], kind="domain_skill_author",
                    max_tokens=request["max_tokens"], temperature=0, seed=0)
                saved = {"content": content, "usage": usage, "endpoint": base,
                         "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                write_json(response_path, saved)
            content, normalization = normalize_author_output(saved["content"])
            if not content.startswith("---\n") or "\n---" not in content[4:]:
                raise ValueError(f"Author returned invalid frontmatter: {response_path}")
            metadata = yaml.safe_load(content.split("---", 2)[1])
            if not isinstance(metadata, dict) or not all(metadata.get(k) for k in ("name", "description")):
                raise ValueError(f"Author omitted skill metadata: {response_path}")
            if re.search(r"\b(SearchQA|SQuAD|AIME|SpreadsheetBench)\b", content, re.I):
                raise ValueError(f"Author mentioned an evaluation benchmark: {response_path}")
            if len(content) < 200:
                raise ValueError(f"Author output is incomplete: {response_path}")
            raw = (content + "\n").encode()
            (out / "SKILL.md").write_bytes(raw)
            write_json(out / "generation.json", {
                "model": model, "request_sha256": json_digest(request),
                "skill_sha256": digest(raw), "created_at": saved["created_at"],
                "authorship": "LLM-generated in a fresh request containing only the frozen domain brief",
                "endpoint": saved["endpoint"], "usage": saved["usage"],
                "format_normalization": normalization,
            })
            print(prepare_skill("llm-generated", domain, args.runs), flush=True)


def endpoint(solver: str) -> str:
    _, _, default = SOLVERS[solver]
    return public_endpoint(os.environ.get(f"P2S_{solver.upper()}_BASE_URL") or default or
                           os.environ.get("P2S_AGENT_BASE_URL") or
                           os.environ.get("P2S_DATA_AGENT_BASE_URL") or "")


def expected_n(benchmark: str) -> int:
    if benchmark != "spreadsheet":
        return BENCHMARKS[benchmark]["n"]
    return len(spreadsheet_split()["test"])


def spreadsheet_split() -> dict:
    split = json.loads((ROOT / "runs/sb-test-evals/split.json").read_text())
    # An unsupported comparator range is not a model failure. The common subset
    # is fixed before either new spreadsheet baseline is run.
    excluded = set(BENCHMARKS["spreadsheet"]["excluded_task_ids"])
    split["test"] = [tid for tid in split["test"] if str(tid) not in excluded]
    return split


def context_limit_evidence(row: dict, records: Path) -> dict | None:
    """Recognize a proved capacity rejection, never an arbitrary empty response.

    The fixed-budget harness counts this as incorrect, including for the legacy
    Direct/P2S rows. Preserve that score and denominator and bind the evidence.
    """
    if row.get("passed") is not False or row.get("error") or not row.get("trace_path"):
        return None
    trace = Path(row["trace_path"])
    label = records.name.removesuffix("-records.jsonl")
    if not trace.resolve().is_relative_to((records.parent / "traces" / label).resolve()):
        return None
    if str(row.get("rollout_id", "")) != trace.name.removesuffix(".jsonl.gz"):
        return None
    try:
        with gzip.open(trace, "rt") as handle:
            results = [r for line in handle if (r := json.loads(line)).get("type") == "result"]
        if len(results) != 1 or results[0].get("success") is not False or results[0].get("total_turns") != 0:
            return None
        error = results[0].get("error", "")
        prefix = "Exception during execution: Error code: 400 - "
        if not error.startswith(prefix):
            return None
        detail = ast.literal_eval(error[len(prefix):])["error"]
        if detail.get("type") != "BadRequestError" or detail.get("code") != 400 or detail.get("param") != "input_tokens":
            return None
        match = re.search(r"maximum context length is (\d+) tokens.*requested (\d+) output tokens.*prompt contains at least (\d+) input tokens", detail["message"])
        if not match:
            return None
        limit, output, prompt = map(int, match.groups())
        if prompt + output <= limit:
            return None
        return {"task_id": str(row["task_id"]), "reason": "context_limit_exceeded",
                "context_limit": limit, "requested_output_tokens": output,
                "minimum_input_tokens": prompt, "trace_sha256": digest(trace.read_bytes())}
    except (OSError, ValueError, SyntaxError, KeyError, TypeError, EOFError):
        return None


def validate_spreadsheet_records(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = set(map(str, spreadsheet_split()["test"]))
    if len(rows) != len(expected) or {str(r["task_id"]) for r in rows} != expected:
        raise ValueError(f"Spreadsheet records do not match the frozen split: {path}")
    capacity_failures = []
    for row in rows:
        if row.get("error") or row.get("passed") is None:
            raise ValueError(f"Spreadsheet records contain infrastructure/no-response failures: {path}")
        if row.get("input_tokens", 0) + row.get("output_tokens", 0) == 0:
            evidence = context_limit_evidence(row, path)
            if evidence is None:
                raise ValueError(f"Spreadsheet records contain infrastructure/no-response failures: {path}")
            capacity_failures.append(evidence)
    return capacity_failures


def finalize_spreadsheet_result(result: Path) -> float:
    """Validate saved native output without issuing any model requests.

    Caller holds the result's runner lock. Existing configs and raw records are
    retained; a receipt records both the validation policy and capacity failures.
    """
    config = json.loads(result.with_suffix(".config.json").read_text())
    native = result.parent / "agentic/test_eval" / result.name
    records = native.with_name(native.stem + "-records.jsonl")
    evidence = validate_spreadsheet_records(records)
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    score = validated_score(native, config["expected_n"])
    if abs(score - sum(r["passed"] is True for r in rows) / len(rows)) > 1e-12:
        raise ValueError(f"Spreadsheet summary differs from raw records: {native}")
    result.write_bytes(native.read_bytes())
    write_json(result.with_suffix(".complete.json"), {
        "summary_sha256": digest(result.read_bytes()), "config_sha256": json_digest(config),
        "records_sha256": digest(records.read_bytes()),
        "validation_policy": "fixed-budget-capacity-failures-count-as-incorrect-v1",
        "capacity_failures": evidence,
    })
    return score


def command_for(benchmark: str, solver: str, skill: Path, result: Path,
                base: str, concurrency: int, sampling: dict | None = None) -> tuple[list[str], dict]:
    spec = BENCHMARKS[benchmark]
    model = SOLVERS[solver][1]
    env = os.environ.copy()
    env.pop(SAMPLING_ENV, None)
    if sampling:
        env[SAMPLING_ENV] = json.dumps(sampling, sort_keys=True)
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / spec["script"])]
    if benchmark == "spreadsheet":
        # This adapter places summaries under <run>/test_eval. Relocate only
        # after completion; preserve its native resume layout for interrupted runs.
        work = result.parent / "agentic"
        cmd += [str(work), str(skill), result.stem, "1"]
        env.update(P2S_LLM_BASE_URL=base, P2S_LLM_MODEL=model,
                   P2S_EVAL_CONCURRENCY=str(concurrency), PYTHONHASHSEED="0")
    else:
        cmd += [str(result.parent), result.stem, "--skill", str(skill),
                "--llm-base-url", base, "--llm-model", model,
                "--concurrency", str(concurrency)]
        if benchmark in {"searchqa", "squad"}:
            cmd += ["--n", str(spec["n"])]
        else:
            cmd += ["--max-tokens", str(spec["tokens"])]
    return cmd, env


def run(args) -> None:
    if args.after_process:
        print("Waiting for recorded prerequisite processes before evaluation", flush=True)
        while True:
            active = False
            for path in args.after_process:
                record = json.loads(path.read_text())
                cmdline = Path("/proc") / str(record["pid"]) / "cmdline"
                try:
                    command = cmdline.read_bytes().rstrip(b"\0").decode().split("\0")
                except FileNotFoundError:
                    continue
                active |= command == record["command"]
            if not active:
                break
            time.sleep(30)
    state = []
    failures = False
    ready = {}
    # Round-major: obtain coverage before spending time on repeat evaluations.
    for rep in args.replicates or range(1, args.repeats + 1):
        for benchmark in args.benchmarks:
            for solver in args.solvers:
                for condition in args.conditions:
                    result = result_path(benchmark, solver, condition, rep, args.runs)
                    item = {"benchmark": benchmark, "solver": solver, "condition": condition,
                            "replicate": rep, "result": str(result)}
                    domain = BENCHMARKS[benchmark]["domain"]
                    skill = args.runs / "skills" / condition / domain
                    base = endpoint(solver)
                    if args.dry_run:
                        cmd, _ = command_for(benchmark, solver, skill, result, base, args.concurrency)
                        print(json.dumps({**item, "command": cmd, "skill_available": (skill / "SKILL.md").exists()}))
                        continue
                    try:
                        if args.campaign and not campaign_allowed(args.campaign):
                            raise RuntimeError(f"Campaign {args.campaign} is not allowed by experiment control")
                        skill = prepare_skill(condition, domain, args.runs)
                        if not base:
                            raise RuntimeError("No model endpoint configured")
                        cmd, env = command_for(benchmark, solver, skill, result, base,
                                               args.concurrency, args.vllm_sampling)
                        result.parent.mkdir(parents=True, exist_ok=True)
                        with result.with_suffix(".runner.lock").open("w") as lock:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            run_config = {
                                **{k: v for k, v in item.items() if k != "result"},
                                "model": SOLVERS[solver][1], "endpoint": base,
                                "expected_n": expected_n(benchmark), "concurrency": args.concurrency,
                                "protocol_sha256": json_digest(manifest()),
                                "skill_sha256": digest((skill / "SKILL.md").read_bytes()),
                                "skill_provenance": json.loads((skill / "provenance.json").read_text()),
                                "evaluator_sha256": digest((ROOT / "scripts" / BENCHMARKS[benchmark]["script"]).read_bytes()),
                                "harness": BENCHMARKS[benchmark],
                                "pythonhashseed": "0" if benchmark == "spreadsheet" else None,
                            }
                            if args.vllm_sampling:
                                run_config["vllm_sampling_overrides"] = args.vllm_sampling
                            config_path = result.with_suffix(".config.json")
                            if not config_path.exists() and (result.exists() or result.with_name(result.stem + "-records.jsonl").exists()):
                                raise ValueError(f"Unbound pre-existing results: {result}")
                            bind_config(config_path, run_config)
                            if completed_score(result) is not None:
                                item["status"] = "complete"
                            else:
                                if solver not in ready:
                                    try:
                                        preflight(base, SOLVERS[solver][1])
                                        ready[solver] = None
                                    except RuntimeError as exc:
                                        ready[solver] = str(exc)
                                if ready[solver]:
                                    raise RuntimeError(ready[solver])
                                if benchmark == "spreadsheet":
                                    bind_config(result.parent / "agentic/split.json", spreadsheet_split())
                                print(json.dumps({**item, "status": "running"}), flush=True)
                                with result.with_suffix(".log").open("a") as log:
                                    run_child(cmd, env, log, args.campaign)
                                if benchmark == "spreadsheet":
                                    finalize_spreadsheet_result(result)
                                else:
                                    validated_score(result, run_config["expected_n"])
                                    write_json(result.with_suffix(".complete.json"), {
                                        "summary_sha256": digest(result.read_bytes()),
                                        "config_sha256": json_digest(run_config),
                                    })
                                item["status"] = "complete"
                            item["score"] = completed_score(result)
                    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                        # No exception body from HTTP clients: it may include request headers.
                        item.update(status="blocked", reason=str(exc))
                        failures = True
                    print(json.dumps(item), flush=True)
                    state.append(item)
                    status_name = "status-" + "_".join(
                        "-".join(group) for group in (args.solvers, args.conditions, args.benchmarks))
                    if args.replicates:
                        status_name += "_r" + "-".join(map(str, args.replicates))
                    write_json(args.runs / (status_name + ".json"), state)
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "prepare", "generate"):
        sub = commands.add_parser(action)
        sub.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
        if action == "generate":
            sub.add_argument("--author-base-url", default="http://127.0.0.1:8000/v1")
            sub.add_argument("--author-model", help="Override the frozen author in an isolated --runs directory")
    sub = commands.add_parser("run")
    sub.add_argument("--solvers", nargs="+", choices=SOLVERS, default=list(SOLVERS))
    sub.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    sub.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    sub.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    sub.add_argument("--replicates", type=int, nargs="+", choices=(1, 2, 3),
                     help="Run only these replicate indices; overrides --repeats")
    sub.add_argument("--campaign", help="Experiment-control scope that must remain in allowed_campaigns")
    sub.add_argument("--vllm-sampling-json",
                     help="Explicit vLLM top_k/top_p, recorded in each result configuration")
    sub.add_argument("--concurrency", type=int, default=4)
    sub.add_argument("--dry-run", action="store_true")
    sub.add_argument("--after-process", type=Path, nargs="+", default=[],
                     help="Wait for jobs identified by PID/command JSON records before starting")
    args = parser.parse_args()
    args.runs = args.runs.resolve()
    if args.action == "fetch":
        fetch(args)
    elif args.action == "generate":
        generate(args)
    elif args.action == "prepare":
        for domain in args.domains:
            for condition in CONDITIONS:
                if condition == "llm-generated" and not (args.runs / "author" / domain / "generation.json").exists():
                    print(f"Pending generation: {domain}")
                    continue
                print(prepare_skill(condition, domain, args.runs))
    else:
        if args.concurrency < 1:
            parser.error("--concurrency must be positive")
        try:
            args.vllm_sampling = (sampling_overrides({SAMPLING_ENV: args.vllm_sampling_json})
                                  if args.vllm_sampling_json else None)
        except ValueError as exc:
            parser.error(str(exc))
        run(args)


if __name__ == "__main__":
    main()
