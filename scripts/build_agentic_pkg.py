"""Build an agentic task package at scale: N agent sessions merged, then finalized."""
import sys, json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"third_party/Trace2Skill"), str(ROOT/"third_party/Trace2Skill/src")]
from prompt2skill.budget import BudgetLedger
from prompt2skill.llm_bridge import LLMBridge, LLMConfig
from prompt2skill.agents.data_agent1 import build_package_agentic, finalize_package

prompt = ("Create a model that answers quiz-show-style trivia clues from provided "
          "search results. Each input has a context of about 10 short web-search "
          "snippets (most irrelevant to the clue) and a declarative trivia clue "
          "(a statement describing the answer, not a plain question); the answer "
          "is a short phrase (1-3 words) appearing in the snippets; the model "
          "outputs only that short answer phrase. Cover obscure facts, not just "
          "famous ones — items an average person would need the snippets to answer.")
dest = ROOT / "pools" / "qa-agentic-s0"
sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 6
DIVERSITY = ["world history and geography",
             "natural sciences, medicine, and technology",
             "sports, games, and competitions",
             "film, television, and music",
             "literature, visual arts, and mythology",
             "politics, economics, and organizations"]
from prompt2skill.agents.data_agent1 import _load_items
all_items, seen = [], set()
for s in range(sessions):
    sess_dir = dest / f"session-{s}"
    if not ((sess_dir / "items.jsonl").exists() or (sess_dir / "items.json").exists()):
        bridge = LLMBridge(LLMConfig(), BudgetLedger(dest / "datagen-budget.jsonl"))
        try:
            build_package_agentic(bridge, prompt, sess_dir, n_items=15, seed=s,
                                  diversity_hint=DIVERSITY[s % len(DIVERSITY)])
        except Exception as e:
            print(f"session {s} failed: {e}", flush=True)
    try:
        items = _load_items(sess_dir)
    except Exception:
        continue
    for it in items:
        if not isinstance(it, dict):
            continue
        key = str(it.get("input", ""))[:80]
        if key not in seen and isinstance(it.get("input"), str):
            seen.add(key)
            it["id"] = f"s{s}-{it['id']}"
            all_items.append(it)
    if not (dest / "verify.py").exists() and (sess_dir / "verify.py").exists():
        shutil.copy(sess_dir / "verify.py", dest / "verify.py")
    if not (dest / "task_spec.json").exists() and (sess_dir / "task_spec.json").exists():
        shutil.copy(sess_dir / "task_spec.json", dest / "task_spec.json")
print(f"merged {len(all_items)} unique items from {sessions} sessions", flush=True)
(dest / "items.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=1))
bridge = LLMBridge(LLMConfig(), BudgetLedger(dest / "datagen-budget.jsonl"))
m = finalize_package(dest, mode="text", analysis="agentic multi-session", seed=0, bridge=bridge)
print("FINAL:", json.dumps(m))
