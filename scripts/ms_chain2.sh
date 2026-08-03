#!/bin/bash
cd /sensei-fs-3/users/bni/autoskill
for name in ms-qa-agentic2-s0-xgepa ms-qad-P-s0-xgepa; do
  .venv/bin/python -m prompt2skill.cli run -c runs/$name.yaml --run-dir runs/$name --max-steps 40 > runs/$name.log 2>&1
  echo "=== done $name"
done
.venv/bin/python - <<'PYEOF'
import sys, subprocess
from pathlib import Path
sys.path[:0]=[".", "third_party/Trace2Skill", "third_party/Trace2Skill/src"]
from prompt2skill.graph.store import GraphStore
PY = ".venv/bin/python"
for name, label in (("ms-qa-agentic2-s0-xgepa", "ms-agentic2-xgepa"),
                    ("ms-qad-P-s0-xgepa", "msd-P-xgepa")):
    store = GraphStore(Path(f"runs/{name}"))
    best, bm = None, -1.0
    for m in store.nodes():
        s = store.summary(m.node_id)
        if s.n >= 24 and s.mean > bm: best, bm = store.skill_dir(m.node_id), s.mean
    if best:
        subprocess.run([PY, "scripts/test_eval_qa.py", "runs/qa-test-evals", label,
                        "--skill", str(best), "--concurrency", "10"])
PYEOF
echo "ALL DONE"
