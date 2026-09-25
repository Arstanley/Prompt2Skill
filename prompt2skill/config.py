"""Experiment configuration: plain dataclasses loaded from YAML."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class RunConfig:
    name: str = "dev"
    seed: int = 0
    budget_usd: float | None = 25.0
    max_rollouts: int | None = 500


@dataclass
class SplitConfig:
    val_tasks: int = 15
    test_tasks: int = 5
    seed: int = 0
    source: str = "random"       # random | skillopt (their 80/40/280 manifests)


@dataclass
class BenchmarkConfig:
    adapter: str = "skillsbench"
    root: str = ""
    domains: list[str] = field(default_factory=list)
    split: SplitConfig = field(default_factory=SplitConfig)


@dataclass
class RolloutConfig:
    model: str = "claude-sonnet-4-5"
    max_concurrent: int = 4
    timeout_s: int = 900
    per_rollout_cap_usd: float = 0.75
    max_turns: int = 50
    max_retries: int = 2
    train_batch: int = 24        # evidence rollouts on train split per expansion


@dataclass
class OperatorLLMConfig:
    model: str = "claude-sonnet-4-5"
    max_tokens: int = 16384


@dataclass
class OperatorsConfig:
    enabled: list[str] = field(default_factory=lambda: ["draft", "skillopt", "trace2skill", "gepa", "aggregate"])
    seed_source: str = "draft"           # draft (cold start) | human (SkillOpt's initial.md)
    seed_path: str = "prompt2skill/resources/skillopt/envs/spreadsheetbench/skills/initial.md"
    skillopt_max_edits: int = 4          # textual learning rate
    trace2skill_min_traces: int = 6      # precondition for consolidation
    gepa_components: str = "skill_md"    # skill_md | all
    aggregate_top_k: int = 3


@dataclass
class PolicyConfig:
    name: str = "graph_search"
    params: dict = field(default_factory=dict)


@dataclass
class AllocatorConfig:
    name: str = "halving"                # halving | fixed
    rung0_tasks: int = 8
    rungs: list[dict] = field(default_factory=lambda: [
        {"tasks": "subset", "reps": 1},
        {"tasks": "full", "reps": 2},
        {"tasks": "full", "reps": 4},
    ])
    fixed_reps: int = 3


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    operator_llm: OperatorLLMConfig = field(default_factory=OperatorLLMConfig)
    operators: OperatorsConfig = field(default_factory=OperatorsConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    allocator: AllocatorConfig = field(default_factory=AllocatorConfig)

    def to_dict(self) -> dict:
        return asdict(self)


_NESTED = {"run": RunConfig, "benchmark": BenchmarkConfig, "rollout": RolloutConfig,
           "operator_llm": OperatorLLMConfig, "operators": OperatorsConfig,
           "policy": PolicyConfig, "allocator": AllocatorConfig}


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    kwargs = {}
    for key, cls in _NESTED.items():
        if key in raw:
            sub = dict(raw[key])
            if key == "benchmark" and "split" in sub:
                sub["split"] = SplitConfig(**sub["split"])
            kwargs[key] = cls(**sub)
    return Config(**kwargs)
