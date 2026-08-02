#!/bin/bash
cd /sensei-fs-3/users/bni/autoskill
.venv/bin/python -m prompt2skill.cli run -c runs/qa-agentic2-s0-xgepa.yaml --run-dir runs/qa-agentic2-s0-xgepa --max-steps 40 > runs/qa-agentic2-s0-xgepa.log 2>&1
.venv/bin/python -m prompt2skill.cli run -c runs/qa-agentic2-s0-gepa_loop.yaml --run-dir runs/qa-agentic2-s0-gepa_loop --max-steps 40 > runs/qa-agentic2-s0-gepa_loop.log 2>&1
.venv/bin/python - <<'PYEOF'
import sys, subprocess
from pathlib import Path
sys.path[:0]=[".", "third_party/Trace2Skill", "third_party/Trace2Skill/src"]
from prompt2skill.graph.store import GraphStore
store = GraphStore(Path("runs/qa-agentic2-s0-xgepa"))
best, bm, draft = None, -1.0, None
for m in store.nodes():
    s = store.summary(m.node_id)
    if m.op == "draft" and s.n > 0: draft = store.skill_dir(m.node_id)
    if s.n >= 24 and s.mean > bm: best, bm = store.skill_dir(m.node_id), s.mean
PY = ".venv/bin/python"
for label, skill in [("agentic2-xgepa", best), ("agentic2-draft", draft),
                     ("agentic2-vanilla", Path("runs/qa-agentic2-s0-gepa_loop/best_skill"))]:
    if skill and Path(skill).exists():
        subprocess.run([PY, "scripts/test_eval_qa.py", "runs/qa-test-evals", label,
                        "--skill", str(skill), "--concurrency", "10"])
PYEOF
