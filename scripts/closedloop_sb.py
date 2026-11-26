"""Closed-loop v2 recipe applied to SpreadsheetBench (overnight run).

Same statistical skeleton as closedloop_qa_v2.py, with SB specifics:
  DATA SUPPLY   the general data agent GENERATES synthetic xlsx tasks
                (frontier model; materialize -> SB-convert -> real-comparator
                calibration). Generation mints fresh val like retrieval did.
  INCUMBENT     starts from the DRAFT skill (real-test 0.255, the champion to
                beat); the minimal seed and draft both sit in final selection.
  FROZEN VAL    ~24 generated tasks from round 0, used once at the end.
  ACCEPTANCE    per round: candidates vs incumbent, paired, on a FRESH batch
                of newly generated tasks (never seen by anything).
  REFLECTION    process-only (workbook inspection, planning, verification,
                robustness) from failed instructions; no task-specific rules.
  ROLLOUTS      real T2S harness on local Qwen3-32B (:8000), 40 turns.
Final: test-once on the real 280-task test via test_eval_skill.py comparison
is run separately (same protocol as all other SB rows).

Usage: closedloop_sb.py <workdir> [--rounds 3] [--cands 3]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/Trace2Skill"),
                str(ROOT / "third_party/Trace2Skill/src")]

from prompt2skill.budget import BudgetLedger  # noqa: E402
from prompt2skill.llm_bridge import LLMBridge, LLMConfig  # noqa: E402
from prompt2skill.seed_initialization import initialize_external_seed, initial_skill  # noqa: E402

PROMPT = ("Develop a model that performs edits on Excel spreadsheets according "
          "to natural-language instructions. The input is an Excel file plus a "
          "user request (like a forum post) describing the desired change — "
          "filtering rows, matching data across sheets, computing aggregates, "
          "sorting, conditional edits, reformatting; the model edits the "
          "workbook and saves the result, which is checked against the "
          "correctly edited file.")

SEED_SKILL = ("You edit Excel workbooks with python/openpyxl via shell "
              "commands. Read the instruction, inspect the workbook, apply "
              "the requested change in place, and save the file.")

DRAFT_SKILL_DIR = ROOT / "runs/xlsx-f0-xgepa/graph/nodes/n0000-02a198/skill"

REFLECT = """You are refining the SKILL DOCUMENT of a spreadsheet-editing
agent. Task: {task}

The agent works in a shell (python/openpyxl available), 40 turns max; its
output workbook is compared cell-by-cell against a hidden reference.

CURRENT SKILL:
---
{skill}
---
Pass rate on held-out generated tasks: {score:.0%}.

Instructions the CURRENT skill recently FAILED:
{failures}

Write an IMPROVED complete skill document. STRICT RULES:
- Allowed: PROCESS improvements — how to inspect the workbook before editing
  (sheets, headers, dtypes, ranges), how to parse ambiguous instructions into
  concrete cell operations, how to verify the edit before finishing (re-open
  and check), robustness (formats, merged cells, formulas vs values, exact
  output locations), efficiency within the turn budget.
- FORBIDDEN: rules about specific spreadsheet topics/domains from the failed
  examples; unverifiable superstition. Rules must help THOUSANDS of unseen
  editing tasks.
Keep it under 130 lines. Output ONLY the new skill text."""


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())



def _normalize_sb_item(d: Path, it: dict, nid: str) -> dict | None:
    """Canonicalize an item from its ARTIFACTS: run build.py if needed, map
    whatever xlsx pair exists onto the X/expected_X convention, prefer the
    staged instruction file as the input text."""
    import subprocess
    import shutil as _sh
    builders = sorted(b.name for b in d.glob("build*.py"))
    if not builders:
        return None
    if not list(d.glob("*.xlsx")):
        for b in builders:
            try:
                r = subprocess.run([sys.executable, b], cwd=d,
                                   capture_output=True, text=True, timeout=60)
                if r.returncode != 0:
                    return None
            except subprocess.TimeoutExpired:
                return None
    xl = sorted(p.name for p in d.glob("*.xlsx"))
    # inputs are reliably named; whatever remains is the expected output
    ins = [x for x in xl if any(k in x.lower() for k in
                                ("input", "init", "start", "before",
                                 "original"))]
    outs = [x for x in xl if x not in ins]
    if not ins or not outs:
        return None
    src_in, src_out = ins[0], outs[0]
    exp = f"expected_{src_in}"
    if not (d / exp).exists():
        _sh.copy(d / src_out, d / exp)
    instr = it["input"]
    if (d / "instruction.txt").exists():
        txt = (d / "instruction.txt").read_text(encoding="utf-8").strip()
        if len(txt) > 20:
            instr = txt
    return {"id": nid, "input": instr,
            "reference_output": str(it.get("reference_output",
                                           "edited workbook"))[:300],
            "files": [src_in], "reference_files": [exp]}


class SBLoop:
    def __init__(self, wd: Path, reflector_base_url: str = "",
                 reflector_model: str = "",
                 solver_base_url: str = "http://127.0.0.1:8000/v1",
                 solver_model: str = "Qwen/Qwen3-32B",
                 seed_skill: Path | None = None):
        sys.path[:0] = [str(ROOT / "scripts")]
        from closedloop_qa_v2 import solver_config
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.pool = wd / "pool"
        (self.pool / "files").mkdir(parents=True, exist_ok=True)
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        cfg = solver_config(solver_base_url, solver_model)
        self.local_solver = cfg.vllm_extras
        self.bridge = LLMBridge(cfg, self.ledger)
        # candidate authoring on the (stronger) reflector; rollouts and
        # acceptance stay on the solver
        self.reflect_bridge = self.bridge
        if reflector_base_url or reflector_model:
            rcfg = solver_config(reflector_base_url or solver_base_url,
                                 reflector_model or solver_model)
            self.reflect_bridge = LLMBridge(rcfg, self.ledger)
            print(f"[sb] reflector = {rcfg.model}", flush=True)
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "skill": None, "frozen_val": [],
                       "train": [], "accepted": [], "session": 0,
                       "failures": [], "history": []})
        initialized = initialize_external_seed(self.state, wd, seed_skill)
        if self.state["skill"] is None:
            from prompt2skill.operators.gepa_op import _split_frontmatter
            _, body = _split_frontmatter(
                (DRAFT_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))
            self.state["skill"] = body
            self.save()
        elif initialized:
            self.save()

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    # ---------- generation ----------

    def gen_items(self, n_target: int, feedback: str) -> list[str]:
        """Run data-agent sessions until n_target new calibrated SB tasks
        exist in the pool; returns the new task ids."""
        import os
        import shutil

        from smolagents import CodeAgent

        from prompt2skill.agents.data_agent1 import derive_task_spec
        from prompt2skill.agents.frontier import agent_model, data_bridge
        from prompt2skill.agents.tools import ALL_TOOLS
        from prompt2skill.bench.taskpkg_files import to_spreadsheetbench_pool
        from prompt2skill.harness.loader import load_agent
        from prompt2skill.taskpkg import materialize_items

        spec_p = self.wd / "task_spec.json"
        if not spec_p.exists():
            spec = derive_task_spec(data_bridge(self.bridge), PROMPT)
            spec_p.write_text(json.dumps(spec, indent=1))
        spec_json = spec_p.read_text()

        existing = set()
        if (self.pool / "dataset.json").exists():
            existing = {d["id"] for d in
                        json.loads((self.pool / "dataset.json").read_text())}
        new_ids: list[str] = []
        agent_def = load_agent("data-agent")
        while len(new_ids) < n_target and self.state["session"] < 80:
            s = self.state["session"]
            ws = self.wd / f"gen-{s}"
            if not (ws / "items.jsonl").exists():
                ws.mkdir(parents=True, exist_ok=True)
                os.environ["P2S_WORKSPACE"] = str(ws)
                (ws / "item_contract.json").write_text(
                    json.dumps({"min_input_chars": 60, "require_files": True}))
                task = (f"TASK SPEC:\n{spec_json}\n\nCreate 8 items.\n"
                        "DELIVERY REQUIREMENT (this harness reads ONLY "
                        "items.jsonl): deliver EVERY item through the "
                        "add_items tool — for each item FIRST stage its "
                        "files/<id>/build.py via write_file, THEN call "
                        "add_items with the item including its \"files\" and "
                        "\"reference_files\" lists. Items not delivered via "
                        "add_items are LOST."
                        + (f"\n{feedback}" if feedback else ""))
                agent = CodeAgent(
                    tools=ALL_TOOLS,
                    model=agent_model("http://127.0.0.1:8000/v1",
                                      "Qwen/Qwen3-32B"),
                    max_steps=30, verbosity_level=1,
                    additional_authorized_imports=[
                        "json", "os", "re", "random", "pathlib", "hashlib",
                        "math", "string", "collections", "itertools",
                        "textwrap", "csv", "uuid", "time", "openpyxl"])
                try:
                    agent.run(agent_def.body + "\n\nWorkspace: " + str(ws)
                              + "\n\n" + task)
                except Exception as e:
                    print(f"[gen s{s}] session error: {e}", flush=True)
                try:
                    self.ledger.record(
                        "datagen_llm", f"sbgen-{s}", 0.0,
                        input_tokens=int(agent.monitor.total_input_token_count),
                        output_tokens=int(agent.monitor.total_output_token_count))
                except Exception:
                    pass
            self.state["session"] = s + 1
            self.save()
            # merge ALL sessions (idempotent): declarations are DERIVED
            # FROM DISK, never trusted — agents invent declaration variants,
            # but the artifacts (build.py -> input/output xlsx + instruction)
            # are consistently right. Normalize to the X/expected_X convention.
            pool_items = (json.loads((self.pool / "items.json").read_text())
                          if (self.pool / "items.json").exists() else [])
            seen = {i["id"] for i in pool_items}
            for sess_ws in sorted(self.wd.glob("gen-*")):
                sn = sess_ws.name.split("-")[1]
                jl2 = sess_ws / "items.jsonl"
                if not jl2.exists():
                    continue
                for line in jl2.read_text(encoding="utf-8").splitlines():
                    try:
                        it = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    nid = f"s{sn}-{it['id']}"
                    if nid in seen or not isinstance(it.get("input"), str):
                        continue
                    src = sess_ws / "files" / str(it["id"])
                    dst = self.pool / "files" / nid
                    if not src.is_dir():
                        continue
                    if not dst.is_dir():
                        shutil.copytree(src, dst)
                    norm = _normalize_sb_item(dst, it, nid)
                    if norm is not None:
                        pool_items.append(norm)
                        seen.add(nid)
            kept, dropped = materialize_items(self.pool, pool_items)
            (self.pool / "items.json").write_text(
                json.dumps(kept, ensure_ascii=False, indent=1))
            conv = to_spreadsheetbench_pool(self.pool, self.pool)
            now = {d["id"] for d in
                   json.loads((self.pool / "dataset.json").read_text())}
            new_ids = sorted(now - existing)
            print(f"[gen s{s}] pool={len(now)} new={len(new_ids)} "
                  f"(conv dropped {len(conv['dropped'])})", flush=True)
        return new_ids[:max(n_target, len(new_ids))]

    # ---------- rollouts ----------

    def eval_sb(self, skill_body: str, ids: list[str], tag: str) -> dict:
        from prompt2skill.bench.spreadsheetbench import SpreadsheetBenchAdapter
        from prompt2skill.ids import rollout_id as make_rollout_id
        from prompt2skill.rollout.base import RolloutRequest
        from prompt2skill.rollout.t2s_local import T2SLocalExecutor

        skill_dir = self.wd / "skills" / tag
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: skill\ndescription: loop candidate\n---\n"
            + skill_body, encoding="utf-8")
        adapter = SpreadsheetBenchAdapter(self.pool)
        tasks = {t.task_id: t for t in adapter.discover()}
        ex = T2SLocalExecutor(self.ledger, self.bridge,
                              t2s_repo=ROOT / "third_party/Trace2Skill",
                              adapter=adapter,
                              max_concurrent=6,
                              max_turns=40,
                              work_root=self.wd / "scratch" / tag)

        async def go():
            reqs = [RolloutRequest(
                rollout_id=make_rollout_id(tag, tid, 0), node_id=tag,
                skill_dir=skill_dir, task=tasks[tid], replicate=0,
                traces_dir=self.wd / "traces" / tag, split="train")
                for tid in ids if tid in tasks]
            return await asyncio.gather(*(ex.run(r) for r in reqs))
        recs = asyncio.run(go())
        return {r.task_id: bool(r.passed) for r in recs if r.passed is not None}

    # ---------- loop ----------

    def instruction_of(self, tid: str) -> str:
        ds = {d["id"]: d for d in
              json.loads((self.pool / "dataset.json").read_text())}
        return ds.get(tid, {}).get("instruction", "")[:260]

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        if not st["frozen_val"]:
            ids = self.gen_items(22, "")
            random.Random(0).shuffle(ids)
            st["frozen_val"] = ids[:12]
            st["train"] = ids[12:]
            self.save()
        # failure-steered train growth
        fb = ""
        if st["failures"]:
            shown = "\n".join(f"- {f}" for f in st["failures"][:8])
            fb = ("FAILURE FEEDBACK: the current skill fails tasks like:\n"
                  + shown + "\nGenerate MORE tasks with similar operations "
                  "and difficulty.")
        new_train = [i for i in self.gen_items(8, fb)
                     if i not in set(st["frozen_val"])]
        st["train"].extend([i for i in new_train if i not in st["train"]])
        self.save()
        # incumbent on the new train items -> failures
        res = self.eval_sb(st["skill"], new_train, f"r{rnd}-inc-train")
        fails = [self.instruction_of(t) for t, ok in res.items() if not ok]
        st["failures"] = (fails + st["failures"])[:24]
        score = (sum(res.values()) / len(res)) if res else 0.0
        # reflect candidates
        cands = []
        for j in range(n_cands):
            shown = "\n".join(f"- {f}" for f in
                              random.Random(rnd * 10 + j).sample(
                                  st["failures"],
                                  min(6, len(st["failures"]))) ) or "(none)"
            text = self.reflect_bridge.chat_text(
                [{"role": "user", "content": REFLECT.format(
                    task=PROMPT, skill=st["skill"], score=score,
                    failures=shown)}],
                kind="operator_llm", temperature=0.9, seed=rnd * 10 + j,
                max_tokens=6000).strip()
            if len(text) > 100:
                cands.append(text)
        # acceptance on a FRESH generated batch
        fresh = [i for i in self.gen_items(10, fb)
                 if i not in set(st["frozen_val"]) and i not in set(st["train"])]
        inc = self.eval_sb(st["skill"], fresh, f"r{rnd}-inc-fresh")
        best, best_stat = None, (0, 0.0)
        for k, c in enumerate(cands):
            cr = self.eval_sb(c, fresh, f"r{rnd}-c{k}")
            w = sum(1 for t in fresh if cr.get(t) and not inc.get(t))
            l = sum(1 for t in fresh if inc.get(t) and not cr.get(t))
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            print(f"[r{rnd} cand{k}] +{w}/-{l} z={z:.2f}", flush=True)
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0]})
            st["skill"] = best
        st["train"].extend(fresh)
        rec = {"round": rnd, "pool_train": len(st["train"]),
               "new_train_score": round(score, 3), "cands": len(cands),
               "accepted": accepted, "margin": best_stat[0]}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[sb r{rnd}] train={len(st['train'])} inc_score={score:.2f} "
              f"accepted={accepted} margin=+{best_stat[0]}", flush=True)
        return rec

    def finalize(self) -> None:
        st = self.state
        from prompt2skill.operators.gepa_op import _split_frontmatter
        if st.get("external_seed"):
            draft_body = initial_skill(st, "")
        else:
            _, draft_body = _split_frontmatter(
                (DRAFT_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"))
        cands = {"seed": SEED_SKILL, "draft": draft_body,
                 "final": st["skill"]}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        scores = {}
        for name, body in cands.items():
            res = self.eval_sb(body, st["frozen_val"], f"fsel-{name}")
            scores[name] = (sum(res.values()) / len(res)) if res else 0.0
            print(f"[final-select] {name}: {scores[name]:.3f} on "
                  f"{len(st['frozen_val'])} frozen", flush=True)
        winner = max(scores, key=lambda k: (scores[k], k in ("draft", "seed")))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: sb closed-loop skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--solver-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--solver-model", default="Qwen/Qwen3-32B")
    ap.add_argument("--reflector-base-url", default="")
    ap.add_argument("--reflector-model", default="")
    ap.add_argument("--seed-skill", type=Path, help="Frozen skill file/directory used to initialize a fresh run")
    args = ap.parse_args()
    loop = SBLoop(Path(args.workdir),
                  reflector_base_url=args.reflector_base_url,
                  reflector_model=args.reflector_model,
                  solver_base_url=args.solver_base_url,
                  solver_model=args.solver_model, seed_skill=args.seed_skill)
    while loop.state["round"] < args.rounds:
        loop.round(loop.state["round"], args.cands)
    loop.finalize()


if __name__ == "__main__":
    main()
