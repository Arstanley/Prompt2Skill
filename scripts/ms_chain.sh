#!/bin/bash
cd /sensei-fs-3/users/bni/autoskill
for name in ms-qa-agentic2-s0-xgepa ms-qa-agentic2-s0-gepa_loop ms-qad-P-s0-xgepa ms-qad-P-s0-gepa_loop; do
  .venv/bin/python -m prompt2skill.cli run -c runs/$name.yaml --run-dir runs/$name --max-steps 40 > runs/$name.log 2>&1
  echo "=== done $name"
done
.venv/bin/python - <<'PYEOF'
import sys, subprocess
from pathlib import Path
sys.path[:0]=[".", "third_party/Trace2Skill", "third_party/Trace2Skill/src"]
from prompt2skill.graph.store import GraphStore
PY = ".venv/bin/python"
evals = [("minimal-seed", Path("configs/minimal_seed"))]
for name in ("ms-qa-agentic2-s0-xgepa", "ms-qad-P-s0-xgepa"):
    store = GraphStore(Path(f"runs/{name}"))
    best, bm = None, -1.0
    for m in store.nodes():
        s = store.summary(m.node_id)
        if s.n >= 24 and s.mean > bm: best, bm = store.skill_dir(m.node_id), s.mean
    if best: evals.append((name.replace("ms-qa-", "ms-").replace("ms-qad-", "msd-"), Path(best)))
for name in ("ms-qa-agentic2-s0-gepa_loop", "ms-qad-P-s0-gepa_loop"):
    p = Path(f"runs/{name}/best_skill")
    if p.exists(): evals.append((name.replace("ms-qa-", "msv-").replace("ms-qad-", "msvd-"), p))
for label, skill in evals:
    subprocess.run([PY, "scripts/test_eval_qa.py", "runs/qa-test-evals", label,
                    "--skill", str(skill), "--concurrency", "10"])
PYEOF
echo "ALL DONE"
