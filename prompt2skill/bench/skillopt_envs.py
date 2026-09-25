"""SkillOpt bundled-env adapters (searchqa first; docvqa/officeqa follow the
same shape once their data is materialized).

Items come from materialized split dirs (third_party/skillopt_data/<env>_split/
{train,val,test}/items.json) produced by SkillOpt's own materialize scripts;
splits are therefore exactly their published ones.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .adapter import Task

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parents[1] / "resources" / "skillopt" / "envs"


def ensure_env_assets_installed(env: str) -> None:
    """The skillopt wheel omits envs/<env>/{prompts,skills}; install our vendored
    copies (same-version MIT GitHub tree) into the package dir."""
    import skillopt.envs as se
    pkg_env = Path(se.__file__).parent / env
    for sub in ("prompts", "skills"):
        src = ASSETS / env / sub
        dst = pkg_env / sub
        if src.is_dir() and not dst.is_dir():
            shutil.copytree(src, dst)


class _SkillOptEnvAdapter:
    """Shared shape: materialized {train,val,test}/items.json, their published split."""

    env_name = ""
    default_data_dir = ""

    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir or ROOT / "third_party" / "skillopt_data" / self.default_data_dir)
        if not (self.data_dir / "val" / "items.json").exists():
            raise FileNotFoundError(
                f"materialized {self.env_name} split not found under {self.data_dir}")
        self._items: dict[str, dict] = {}
        self._splits: dict[str, list[str]] = {}
        for split in ("train", "val", "test"):
            items = json.loads((self.data_dir / split / "items.json").read_text(encoding="utf-8"))
            self._splits[split] = [str(i["id"]) for i in items]
            for i in items:
                self._items[str(i["id"])] = i

    def split_ids(self) -> dict:
        return {"train": sorted(self._splits["train"]),
                "val": sorted(self._splits["val"]),
                "test": sorted(self._splits["test"]),
                "source": f"skillopt_{self.env_name}_split"}

    def item(self, task_id: str) -> dict:
        return self._items[task_id]

    def discover(self, domains: list[str] | None = None) -> list[Task]:
        if domains and self.env_name not in domains:
            return []
        return [Task(task_id=tid, domain=self.env_name, task_dir=self.data_dir,
                     instructions=str(it.get("question", "")),
                     meta={"split_hint": next((s for s, ids in self._splits.items()
                                               if tid in ids), "")})
                for tid, it in sorted(self._items.items())]

    def initial_skill_text(self) -> str:
        p = ASSETS / self.env_name / "skills" / "initial.md"
        return p.read_text(encoding="utf-8") if p.exists() else ""


class SearchQAAdapter(_SkillOptEnvAdapter):
    """Their published 400/200/1400 split; task instructions = the question."""

    env_name = "searchqa"
    default_data_dir = "searchqa_split"

    def capability_description(self, domain: str = "searchqa") -> str:
        return (
            "Domain: open-domain question answering over provided web snippets "
            "(SearchQA). The agent receives a context of search-result documents "
            "and a trivia-style question, and must output the exact short answer "
            "inside <answer></answer> tags. Scoring is exact-match after "
            "normalization, so answer format, brevity, and copying the precise "
            "span from context matter."
        )


class SyntheticQAAdapter(_SkillOptEnvAdapter):
    """A datagen-produced pool in the materialized-split format.

    env_name stays 'searchqa' so SkillOptEnvExecutor runs skillopt's real
    searchqa rollout + EM/F1 evaluator over the synthetic items unchanged.
    """

    env_name = "searchqa"

    def __init__(self, pool_dir):
        super().__init__(data_dir=pool_dir)

    def capability_description(self, domain: str = "searchqa") -> str:
        return SearchQAAdapter.capability_description(self)  # same task shape


class LiveMathAdapter(_SkillOptEnvAdapter):
    """LiveMathematicianBench: their 35/18/124 split, MCQ over research theorems."""

    env_name = "livemathematicianbench"
    default_data_dir = "livemath_split"

    def capability_description(self, domain: str = "livemathematicianbench") -> str:
        return (
            "Domain: multiple-choice questions about recent research-level "
            "mathematics (LiveMathematicianBench). The agent reads a question "
            "about a theorem with lettered answer choices and must reason "
            "carefully, then output ONLY the letter of the chosen answer inside "
            "<answer></answer> tags. Scoring is exact match on the choice label, "
            "so decisive final answers in the required format matter."
        )
