from pathlib import Path

from prompt2skill.config import load_config
from prompt2skill.operators.base import OperatorContext
from prompt2skill.operators.draft import SeedImportOperator

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "third_party" / "skillopt_seeds" / "spreadsheetbench_initial.md"


def test_seed_import_adds_frontmatter(tmp_path):
    op = SeedImportOperator(SEED)
    ctx = OperatorContext(parents=[], staging_skill_dir=tmp_path, bridge=None)
    child = op.propose(ctx)
    text = (tmp_path / "SKILL.md").read_text(encoding="utf-8")
    assert text.lstrip().startswith("---") and "name:" in text.split("---")[1]
    assert "openpyxl" in text                       # human body preserved
    assert "human-seed" in op.impl_version
    assert "initial.md" in child.op_inputs["seed_path"]


def test_warm_configs_parse():
    for arm in ("graph", "skillopt", "t2s", "gepa"):
        cfg = load_config(ROOT / "configs" / f"dev3w_{arm}.yaml")
        assert cfg.operators.seed_source == "human"
        assert cfg.run.name == f"dev3w-{arm}"
        assert (ROOT / cfg.operators.seed_path).exists()
