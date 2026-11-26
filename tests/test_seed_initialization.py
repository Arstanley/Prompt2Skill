import copy

import pytest

from prompt2skill.seed_initialization import initialize_external_seed, initial_skill


def fresh_state():
    return {"round": 0, "skill": "usual seed", "spec": {"seed_skill": "usual seed"},
            "banks": ["frozen bank"], "train": [], "frozen_val": [], "accepted": [], "history": []}


def seed_file(tmp_path):
    path = tmp_path / "source.md"
    path.write_text("---\nname: seed\ndescription: External seed\n---\nExact upstream instructions.\n")
    return path


def test_external_seed_preserves_body_spec_banks_and_learned_resume(tmp_path):
    state = fresh_state()
    source = seed_file(tmp_path)
    assert initialize_external_seed(state, tmp_path / "work", source)
    assert state["skill"] == "Exact upstream instructions.\n"
    assert initial_skill(state, "default") == state["skill"]
    assert state["spec"]["seed_skill"] == "usual seed"
    assert state["banks"] == ["frozen bank"]
    assert (tmp_path / "work/initial_seed/SKILL.md").read_bytes() == source.read_bytes()
    state.update(round=1, skill="an accepted improvement")
    assert not initialize_external_seed(state, tmp_path / "work", source)
    assert state["skill"] == "an accepted improvement"
    assert initial_skill(state, "default") == "Exact upstream instructions.\n"


def test_resuming_with_changed_or_omitted_seed_is_rejected(tmp_path):
    state, source = fresh_state(), seed_file(tmp_path)
    initialize_external_seed(state, tmp_path / "work", source)
    with pytest.raises(ValueError, match="original --seed-skill"):
        initialize_external_seed(state, tmp_path / "work", None)
    source.write_text("edited seed")
    with pytest.raises(ValueError, match="External seed changed"):
        initialize_external_seed(state, tmp_path / "work", source)


@pytest.mark.parametrize("field,value", [("round", 1), ("history", ["outcome"]),
                                        ("train", ["example"]), ("frozen_val", ["held-out item"])])
def test_cannot_relabel_a_started_run_with_a_different_initialization(tmp_path, field, value):
    state = fresh_state()
    state[field] = value
    original = copy.deepcopy(state)
    with pytest.raises(ValueError, match="fresh optimization"):
        initialize_external_seed(state, tmp_path / "work", seed_file(tmp_path))
    assert state == original


def test_legacy_run_without_external_seed_is_unchanged(tmp_path):
    state = fresh_state()
    state.update(round=3, skill="optimized legacy skill")
    original = copy.deepcopy(state)
    assert not initialize_external_seed(state, tmp_path, None)
    assert state == original
    assert initial_skill(state, "legacy initial") == "legacy initial"


@pytest.mark.parametrize("kind", ["searchqa", "auto", "spreadsheet"])
def test_real_final_selection_can_keep_external_seed_when_edits_are_worse(tmp_path, kind):
    from scripts.closedloop_qa_v2 import Loop
    from scripts.closedloop_auto import AutoLoop
    from scripts.closedloop_sb import SBLoop

    cls = {"searchqa": Loop, "auto": AutoLoop, "spreadsheet": SBLoop}[kind]
    loop = cls.__new__(cls)
    loop.wd, loop.prompt = tmp_path, "Usual prompt"
    loop.state = {"skill": "worse edit", "initial_skill": "strong external seed",
                  "external_seed": {"sha256": "bound"}, "spec": {"seed_skill": "usual seed"},
                  "frozen_val": ["validation task"], "accepted": []}
    loop.eval_on = lambda body, items: [(body == "strong external seed", "prediction")]
    loop.eval_sb = lambda body, items, label: {"task": body == "strong external seed"}
    loop.finalize()
    assert "strong external seed" in (tmp_path / "final_skill/SKILL.md").read_text()
