from pathlib import Path

import pytest

from prompt2skill.bench.skillopt_envs import SearchQAAdapter, ensure_env_assets_installed

DATA = Path(__file__).resolve().parents[1] / "third_party" / "skillopt_data" / "searchqa_split"

pytestmark = pytest.mark.skipif(not DATA.is_dir(), reason="searchqa not materialized")


def test_published_split_sizes():
    ad = SearchQAAdapter()
    s = ad.split_ids()
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (400, 200, 1400)
    assert not set(s["val"]) & set(s["test"])


def test_items_have_payload():
    ad = SearchQAAdapter()
    item = ad.item(ad.split_ids()["val"][0])
    assert item["question"] and item["context"] and item["answers"]


def test_env_assets_install():
    ensure_env_assets_installed("searchqa")
    from skillopt.prompts import load_prompt
    text = load_prompt("rollout_system", env="searchqa")
    assert "{skill_section}" in text or "skill" in text.lower()
