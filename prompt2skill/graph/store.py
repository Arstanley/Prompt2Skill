"""Durable, resumable graph store.

Layout under a run directory:
    graph/edges.jsonl                     append-only topology ground truth
    graph/nodes/<node_id>/node.json       atomic NodeMeta
    graph/nodes/<node_id>/skill/          the artifact
    graph/nodes/<node_id>/evals.jsonl     append-only EvalRecords
    graph/nodes/<node_id>/traces/         rollout traces (written by executor)

Durability rules:
- JSONL files are append-only; readers tolerate a torn final line.
- node.json is written atomically (tmp + os.replace).
- Commit ordering: skill/ dir -> node.json -> edges.jsonl append. A node dir
  without node.json is garbage from a crash and is ignored/cleaned on load.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..ids import content_hash_dir, node_id as make_node_id
from .model import EvalRecord, NodeMeta, NodeStatus, summarize


def append_jsonl(path: Path, obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, tolerating a torn (crash-truncated) final line."""
    if not path.exists():
        return []
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # Only acceptable on the final line (torn write); re-raise otherwise.
                rest = f.read().strip()
                if rest:
                    raise
                break
    return out


def write_json_atomic(path: Path, obj: dict) -> None:
    # unique tmp per writer: a fixed name lets concurrent writers steal each
    # other's tmp file (os.replace then FileNotFoundError for the loser)
    tmp = path.with_suffix(f"{path.suffix}.tmp{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StagingNode:
    seq: int
    parents: tuple[str, ...]
    op: str
    branch_id: str
    skill_dir: Path   # operator writes the child artifact here


class GraphStore:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.graph_dir = self.run_dir / "graph"
        self.nodes_dir = self.graph_dir / "nodes"
        self.staging_dir = self.graph_dir / "staging"
        self.edges_path = self.graph_dir / "edges.jsonl"
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._nodes: dict[str, NodeMeta] = {}
        self._edges: list[dict] = []
        self._by_hash: dict[str, str] = {}
        self._seq = 0
        self._load()

    # ---------- loading / resume ----------

    def _load(self) -> None:
        self._edges = read_jsonl(self.edges_path)
        for d in sorted(self.nodes_dir.iterdir()) if self.nodes_dir.exists() else []:
            meta_path = d / "node.json"
            if not meta_path.exists():
                shutil.rmtree(d, ignore_errors=True)  # crash garbage: dir without committed meta
                continue
            meta = NodeMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
            self._nodes[meta.node_id] = meta
            if meta.status != NodeStatus.FAILED.value:
                self._by_hash.setdefault(meta.content_hash, meta.node_id)
            seq = int(meta.node_id[1:5])
            self._seq = max(self._seq, seq + 1)
        # stale staging dirs from a crash
        for d in self.staging_dir.iterdir():
            shutil.rmtree(d, ignore_errors=True)

    # ---------- node lifecycle ----------

    def begin_node(self, parents: tuple[str, ...], op: str, branch_id: str) -> StagingNode:
        with self._lock:
            seq = self._seq
            self._seq += 1
        skill_dir = self.staging_dir / f"stage-{seq:04d}" / "skill"
        skill_dir.mkdir(parents=True)
        return StagingNode(seq=seq, parents=parents, op=op, branch_id=branch_id, skill_dir=skill_dir)

    def commit_node(self, staging: StagingNode, op_impl_version: str = "",
                    op_inputs: dict | None = None) -> NodeMeta:
        chash = content_hash_dir(staging.skill_dir)
        with self._lock:
            existing = self._by_hash.get(chash)
        if existing is not None:
            # Identical artifact already in the graph: alias, record the edge, no new node.
            append_jsonl(self.edges_path, {
                "child": existing, "parents": list(staging.parents), "op": staging.op,
                "alias": True, "ts": now_iso(),
            })
            shutil.rmtree(staging.skill_dir.parent, ignore_errors=True)
            with self._lock:
                self._edges.append({"child": existing, "parents": list(staging.parents),
                                    "op": staging.op, "alias": True})
            return self._nodes[existing]

    # ordering: skill dir -> node.json -> edge append
        nid = make_node_id(staging.seq, chash)
        node_dir = self.nodes_dir / nid
        node_dir.mkdir(parents=True)
        shutil.move(str(staging.skill_dir), str(node_dir / "skill"))
        shutil.rmtree(staging.skill_dir.parent, ignore_errors=True)
        (node_dir / "traces").mkdir()
        meta = NodeMeta(
            node_id=nid, parents=staging.parents, op=staging.op,
            op_impl_version=op_impl_version, branch_id=staging.branch_id,
            content_hash=chash, status=NodeStatus.ARTIFACT_READY.value,
            created_at=now_iso(), op_inputs=op_inputs or {},
        )
        write_json_atomic(node_dir / "node.json", meta.to_dict())
        edge = {"child": nid, "parents": list(staging.parents), "op": staging.op, "ts": now_iso()}
        append_jsonl(self.edges_path, edge)
        with self._lock:
            self._nodes[nid] = meta
            self._edges.append(edge)
            self._by_hash[chash] = nid
        return meta

    def fail_node(self, staging: StagingNode, error: str) -> None:
        shutil.rmtree(staging.skill_dir.parent, ignore_errors=True)
        append_jsonl(self.edges_path, {
            "child": None, "parents": list(staging.parents), "op": staging.op,
            "failed": True, "error": error[:2000], "ts": now_iso(),
        })

    def set_status(self, node_id: str, status: NodeStatus) -> None:
        with self._lock:
            meta = self._nodes[node_id]
            new = NodeMeta.from_dict({**meta.to_dict(), "status": status.value})
            self._nodes[node_id] = new
        write_json_atomic(self.nodes_dir / node_id / "node.json", new.to_dict())

    # ---------- evals ----------

    def append_eval(self, rec: EvalRecord) -> None:
        append_jsonl(self.nodes_dir / rec.node_id / "evals.jsonl", rec.to_dict())

    def eval_records(self, node_id: str) -> list[EvalRecord]:
        return [EvalRecord.from_dict(d)
                for d in read_jsonl(self.nodes_dir / node_id / "evals.jsonl")]

    def summary(self, node_id: str):
        s, _cells = summarize(node_id, self.eval_records(node_id))
        return s

    def completed_cells(self, node_id: str) -> set[tuple[str, int]]:
        _s, cells = summarize(node_id, self.eval_records(node_id))
        return cells

    def train_cells(self, node_id: str) -> set[tuple[str, int]]:
        """Completed (task, replicate) evidence rollouts (split=='train')."""
        return {(r.task_id, r.replicate) for r in self.eval_records(node_id)
                if r.split == "train" and r.passed is not None}

    # ---------- views ----------

    def node(self, node_id: str) -> NodeMeta:
        return self._nodes[node_id]

    def nodes(self) -> list[NodeMeta]:
        return list(self._nodes.values())

    def edges(self) -> list[dict]:
        return list(self._edges)

    def skill_dir(self, node_id: str) -> Path:
        return self.nodes_dir / node_id / "skill"

    def traces_dir(self, node_id: str) -> Path:
        return self.nodes_dir / node_id / "traces"

    def find_by_content_hash(self, chash: str) -> NodeMeta | None:
        nid = self._by_hash.get(chash)
        return self._nodes[nid] if nid else None

    def parents_of(self, node_id: str) -> tuple[str, ...]:
        return self._nodes[node_id].parents

    def lineage(self, node_id: str) -> list[str]:
        """Ancestors (DAG-safe), nearest first."""
        out: list[str] = []
        seen: set[str] = set()
        frontier = list(self._nodes[node_id].parents)
        while frontier:
            nid = frontier.pop(0)
            if nid in seen or nid not in self._nodes:
                continue
            seen.add(nid)
            out.append(nid)
            frontier.extend(self._nodes[nid].parents)
        return out

    def branch_nodes(self, branch_id: str) -> list[NodeMeta]:
        return [m for m in self._nodes.values() if m.branch_id == branch_id]
