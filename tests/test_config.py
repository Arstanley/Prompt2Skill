from prompt2skill.config import Config, load_config


def test_defaults_roundtrip():
    cfg = Config()
    d = cfg.to_dict()
    assert d["policy"]["name"] == "graph_search"
    assert d["benchmark"]["split"]["val_tasks"] == 15


def test_load_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "run: {name: smoke, budget_usd: 10}\n"
        "benchmark:\n  adapter: skillsbench\n  domains: [finance]\n"
        "  split: {val_tasks: 8, test_tasks: 4, seed: 1}\n"
        "policy: {name: graph_search, params: {stagnation_k: 3}}\n"
    )
    cfg = load_config(p)
    assert cfg.run.name == "smoke" and cfg.run.budget_usd == 10
    assert cfg.benchmark.domains == ["finance"]
    assert cfg.benchmark.split.val_tasks == 8
    assert cfg.policy.params["stagnation_k"] == 3
    # untouched sections keep defaults
    assert cfg.rollout.max_concurrent == 4
