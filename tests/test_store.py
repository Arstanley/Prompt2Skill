from pathlib import Path

from prompt2skill.graph.model import EvalRecord, NodeStatus
from prompt2skill.graph.store import GraphStore, append_jsonl, read_jsonl


def make_store(tmp_path: Path) -> GraphStore:
    return GraphStore(tmp_path / "run")


def write_skill(staging, text: str):
    (staging.skill_dir / "SKILL.md").write_text(text, encoding="utf-8")


def test_commit_and_reload(tmp_path):
    store = make_store(tmp_path)
    st = store.begin_node((), "draft", "b0")
    write_skill(st, "# skill v0")
    meta = store.commit_node(st, op_impl_version="draft-1")
    assert meta.status == NodeStatus.ARTIFACT_READY.value
    assert (store.skill_dir(meta.node_id) / "SKILL.md").read_text() == "# skill v0"

    # reload from disk sees the same node and continues the sequence
    store2 = make_store(tmp_path)
    assert store2.node(meta.node_id).content_hash == meta.content_hash
    st2 = store2.begin_node((meta.node_id,), "skillopt", "b0")
    assert st2.seq > int(meta.node_id[1:5])


def test_dedup_identical_child(tmp_path):
    store = make_store(tmp_path)
    st = store.begin_node((), "draft", "b0")
    write_skill(st, "same content")
    a = store.commit_node(st)

    st2 = store.begin_node((a.node_id,), "skillopt", "b0")
    write_skill(st2, "same content")
    b = store.commit_node(st2)
    assert b.node_id == a.node_id  # aliased, no duplicate node
    aliases = [e for e in store.edges() if e.get("alias")]
    assert len(aliases) == 1


def test_fail_node_records_edge(tmp_path):
    store = make_store(tmp_path)
    st = store.begin_node((), "draft", "b0")
    store.fail_node(st, "operator exploded")
    fails = [e for e in read_jsonl(store.edges_path) if e.get("failed")]
    assert len(fails) == 1 and "exploded" in fails[0]["error"]
    assert store.nodes() == []


def test_eval_summary_and_cells(tmp_path):
    store = make_store(tmp_path)
    st = store.begin_node((), "draft", "b0")
    write_skill(st, "s")
    meta = store.commit_node(st)
    nid = meta.node_id

    store.append_eval(EvalRecord("r1", nid, "t1", 0, True, cost_usd=0.1))
    store.append_eval(EvalRecord("r2", nid, "t1", 1, False, cost_usd=0.1))
    store.append_eval(EvalRecord("r3", nid, "t2", 0, None, error="timeout", cost_usd=0.05))
    # retry of the errored cell succeeds
    store.append_eval(EvalRecord("r3a", nid, "t2", 0, True, cost_usd=0.1))
    # duplicate attempt for an already-valid cell must not change the rate
    store.append_eval(EvalRecord("r1-dup", nid, "t1", 0, False, cost_usd=0.1))

    s = store.summary(nid)
    assert s.n == 3 and s.passes == 2 and s.errors == 1
    assert s.by_task == {"t1": (1, 2), "t2": (1, 1)}
    assert store.completed_cells(nid) == {("t1", 0), ("t1", 1), ("t2", 0)}
    assert abs(s.cost_usd - 0.45) < 1e-9


def test_torn_last_line_tolerated(tmp_path):
    p = tmp_path / "x.jsonl"
    append_jsonl(p, {"a": 1})
    append_jsonl(p, {"a": 2})
    with open(p, "a") as f:
        f.write('{"a": 3, "b"')  # torn write
    assert [d["a"] for d in read_jsonl(p)] == [1, 2]


def test_crash_garbage_node_dir_cleaned(tmp_path):
    store = make_store(tmp_path)
    garbage = store.nodes_dir / "n9999-abcdef"
    (garbage / "skill").mkdir(parents=True)
    store2 = make_store(tmp_path)
    assert not garbage.exists()
    assert store2.nodes() == []


def test_lineage_dag_safe(tmp_path):
    store = make_store(tmp_path)
    ids = []
    for i in range(3):
        st = store.begin_node((ids[-1],) if ids else (), "draft" if not ids else "skillopt", "b0")
        write_skill(st, f"v{i}")
        ids.append(store.commit_node(st).node_id)
    # aggregate with two parents including an ancestor
    st = store.begin_node((ids[2], ids[0]), "aggregate", "b1")
    write_skill(st, "fused")
    agg = store.commit_node(st)
    lin = store.lineage(agg.node_id)
    assert set(lin) == set(ids)  # each ancestor once, no infinite loop
