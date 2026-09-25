from prompt2skill.policy.base import ExpandAction, PolicyObservation
from prompt2skill.policy.xgepa import (ExperiencePool, XGepaPolicy,
                                       item_discrimination, reliability_weights)
from prompt2skill.graph.model import EvalSummary


def _obs(nid, by_task, parent=None, op="gepa"):
    s = EvalSummary(node_id=nid)
    for t, (p, n) in by_task.items():
        s.by_task[t] = (p, n)
        s.n += n
        s.passes += p
    return PolicyObservation(node_id=nid, parent_ids=(parent,) if parent else (),
                            op=op, summary=s, branch_id="b0")


def test_discrimination_flags_noise_items():
    # two good items track candidate quality; 'anti' anti-correlates
    # (mislabeled), 'flat' never discriminates; overall mean rises with k
    rows = {f"c{k}": {"g1": 0.25 * k, "g2": 0.25 * k,
                      "anti": 1.0 - 0.25 * k, "flat": 1.0}
            for k in range(5)}
    disc = item_discrimination(rows)
    assert disc["g1"] > 0.8 and disc["g2"] > 0.8
    assert disc["anti"] < -0.8
    assert abs(disc["flat"]) < 1e-6
    w = reliability_weights(disc)
    assert w["anti"] == 0.05 and w["flat"] == 0.05 and w["g1"] > 0.8


def test_merge_triggers_on_complementary_frontier():
    p = XGepaPolicy(merge_coverage_gain=2)
    p.drafted = True
    p.observe(_obs("a", {"t1": (1, 1), "t2": (1, 1), "t3": (0, 1), "t4": (0, 1)}))
    p.observe(_obs("b", {"t1": (0, 1), "t2": (0, 1), "t3": (1, 1), "t4": (1, 1)}))
    act = p.decide(1)
    assert isinstance(act, ExpandAction) and act.op == "aggregate"
    assert set(act.parent_ids) == {"a", "b"}
    # same pair never merged twice
    act2 = p.decide(2)
    assert not (isinstance(act2, ExpandAction) and act2.op == "aggregate")


def test_paired_delta_on_shared_items():
    p = XGepaPolicy()
    p.observe(_obs("parent", {"t1": (0, 1), "t2": (1, 1), "t3": (0, 1)}))
    p.observe(_obs("child", {"t1": (1, 1), "t2": (1, 1), "t3": (0, 1)}, parent="parent"))
    d, n = p.paired_delta("child", "parent")
    assert n == 3 and abs(d - 1 / 3) < 1e-9


def test_experience_pool_roundtrip(tmp_path):
    pool = ExperiencePool(tmp_path / "pool.jsonl")
    for i in range(8):
        pool.add({"edit_summary": f"edit {i}", "delta": 0.01 * i, "n_shared": 10})
    pool2 = ExperiencePool(tmp_path / "pool.jsonl")   # resume
    assert len(pool2.lessons) == 8
    recs = pool2.as_reflective_records(k=4)
    assert len(recs) == 4 and all("Feedback" in r for r in recs)


def test_state_roundtrip():
    p = XGepaPolicy()
    p.drafted = True
    p.observe(_obs("a", {"t1": (1, 1)}))
    d = p.state_dict()
    q = XGepaPolicy()
    q.load_state_dict(d)
    assert q.drafted and "a" in q.cands and q.cands["a"].by_task == {"t1": 1.0}
