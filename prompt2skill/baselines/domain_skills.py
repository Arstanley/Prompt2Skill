"""Frozen domain baselines, shared by the experiment runner and main table."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/domain_baselines"
RUNS = ROOT / "runs/domain-baselines"
CONDITIONS = ("off-the-shelf", "llm-generated")
DOMAINS = ("qa", "math", "spreadsheet")
BENCHMARKS = {
    "searchqa": {"domain": "qa", "script": "test_eval_qa_qonly.py", "n": 1400, "tokens": 300},
    "squad": {"domain": "qa", "script": "test_eval_squad.py", "n": 1000, "tokens": 600},
    "aime": {"domain": "math", "script": "test_eval_math.py", "n": 120, "tokens": 7000},
    "spreadsheet": {"domain": "spreadsheet", "script": "test_eval_skill.py", "turns": 40,
                    "excluded_task_ids": {"130-9": "Existing comparator splits commas inside the quoted worksheet name 'b2b, sez, de' and raises ValueError"}},
}
SOLVERS = {
    "qwen8b": ("Qwen3-8B", "Qwen/Qwen3-8B", "http://127.0.0.1:8001/v1"),
    "qwen32b": ("Qwen3-32B", "Qwen/Qwen3-32B", "http://127.0.0.1:8000/v1"),
    "haiku": ("Claude Haiku 4.5", "claude-haiku-4.5", None),
    "gpt55": ("GPT-5.5", "gpt-5.5", None),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_digest(value: object) -> str:
    return digest(json.dumps(value, sort_keys=True).encode())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def bind_config(path: Path, value: dict) -> None:
    """Never resume records under a different skill, author, model, or harness."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Configuration changed for {path}; use a new run directory")
    else:
        write_json(path, value)


def manifest(config: Path = CONFIG) -> dict:
    return json.loads((config / "manifest.json").read_text())


def skill_body(text: str) -> str:
    """Remove only entrypoint metadata, preserving the instruction body verbatim."""
    lines = text.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        for i, line in enumerate(lines[1:], 1):
            if line.strip() == "---":
                return "".join(lines[i + 1:])
        raise ValueError("Unclosed skill frontmatter")
    return text


def verify_source(source: dict, source_dir: Path) -> None:
    for entry in source["files"]:
        path = source_dir / entry["path"]
        if not path.is_file() or digest(path.read_bytes()) != entry["sha256"]:
            raise ValueError(f"Missing or changed pinned source: {path}")


def author_request(domain: str, model: str, config: Path = CONFIG) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": (config / "author_system.txt").read_text()},
            {"role": "user", "content": (config / f"{domain}.txt").read_text()},
        ],
        "temperature": 0.0,
        "max_tokens": 6000,
        "seed": 0,
    }


def normalize_author_output(content: str) -> tuple[str, str]:
    """Normalize packaging only; never revise an author's instruction body."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines(keepends=True)
        closing = next((i for i, line in enumerate(lines[1:], 1) if line.strip() == "```"), None)
        if closing == len(lines) - 1:
            return "".join(lines[1:closing]).strip(), "removed-outer-code-fence"
        if closing is not None and lines[0].strip() in {"```yaml", "```yml"}:
            return ("---\n" + "".join(lines[1:closing]) + "---\n" +
                    "".join(lines[closing + 1:])), "yaml-fence-to-frontmatter"
    return text, "none"


def prepare_skill(condition: str, domain: str, runs: Path = RUNS,
                  config: Path = CONFIG) -> Path:
    """Inline all pinned text references; the text harness has no file-reading tool."""
    if condition not in CONDITIONS or domain not in DOMAINS:
        raise ValueError((condition, domain))
    spec = manifest(config)
    if condition == "off-the-shelf":
        source = spec["sources"][domain]
        source_dir = runs / "sources" / domain
        verify_source(source, source_dir)
        parts = [skill_body((source_dir / "SKILL.md").read_text())]
        for entry in source["files"]:
            if entry["path"].startswith("references/"):
                parts.append(f"\n\n# Bundled reference: {entry['path']}\n\n" +
                             (source_dir / entry["path"]).read_text())
        provenance = {"source": source}
    else:
        author_dir = runs / "author" / domain
        generation = json.loads((author_dir / "generation.json").read_text())
        request = author_request(domain, generation["model"], config)
        if generation["request_sha256"] != json_digest(request):
            raise ValueError(f"Author brief changed: {domain}")
        raw = (author_dir / "SKILL.md").read_bytes()
        if digest(raw) != generation["skill_sha256"]:
            raise ValueError(f"Generated skill changed: {domain}")
        parts = [skill_body(raw.decode())]
        provenance = {"generation": generation}
    adapter = (config / "text_adapter.txt").read_text() if domain != "spreadsheet" else ""
    # Prepend and repeat the identical application-level format instruction for
    # both text baselines. No benchmark-specific guidance is added to any skill.
    body = "\n\n".join(([adapter] if adapter else []) + parts + ([adapter] if adapter else []))
    text = (f"---\nname: {condition}-{domain}\n"
            f"description: Frozen {domain} domain baseline for evaluation.\n---\n" + body)
    out = runs / "skills" / condition / domain
    frozen = {"condition": condition, "domain": domain, "protocol": spec["protocol"],
              "skill_sha256": digest(text.encode()), **provenance}
    bind_config(out / "provenance.json", frozen)
    path = out / "SKILL.md"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Prepared skill changed: {path}")
    else:
        path.write_text(text)
    return out


def result_path(benchmark: str, solver: str, condition: str, rep: int,
                runs: Path = RUNS) -> Path:
    return runs / "evals" / benchmark / f"{solver}-{condition}-r{rep}.json"


def validated_score(path: Path, expected_n: int | None = None) -> float:
    data = json.loads(path.read_text())
    value = data.get("em", data.get("test_pass_rate"))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid score: {path}")
    if not 0 <= value <= 1 or data.get("n", 0) <= 0:
        raise ValueError(f"Invalid score or sample count: {path}")
    if expected_n is not None and data["n"] != expected_n:
        raise ValueError(f"Incomplete evaluation: {path}: {data['n']}/{expected_n}")
    if data.get("errors", 0):
        raise ValueError(f"Infrastructure errors in evaluation: {path}")
    return float(value)


def completed_score(path: Path) -> float | None:
    """A summary alone is insufficient: require the runner's completion receipt."""
    receipt_path = path.with_suffix(".complete.json")
    if not path.exists() or not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    config_path = path.with_suffix(".config.json")
    run_config = json.loads(config_path.read_text())
    if receipt["summary_sha256"] != digest(path.read_bytes()):
        raise ValueError(f"Result changed after completion: {path}")
    if receipt["config_sha256"] != json_digest(run_config):
        raise ValueError(f"Result configuration changed: {path}")
    return validated_score(path, run_config["expected_n"])
