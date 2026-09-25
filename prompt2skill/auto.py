"""Closed-loop v2, fully self-building: user prompt in, skill out.

Nothing task-specific is written by the framework author. From the single
NL prompt the system derives (stage 0) a task spec — input description,
answer-match mode, seed skill; discovers (stage 1) real HF datasets fitting
the task (HyDE search + schema-validated column selection + sample
validation); then runs (stage 2) the validated v2 refinement recipe: frozen
val used once at the end, fresh-batch paired acceptance (w>l, z>=1.0),
process-only reflection with a task-agnostic guard.

Benchmark-specific code lives ONLY in evaluation adapters; the two
--exclude-* flags are eval-harness leakage protection (a real deployment
has no test set to protect), not task knowledge.

Usage:
  closedloop_auto.py <workdir> --prompt "I want a model that ..."
      [--exclude-datasets id1,id2] [--exclude-questions test.json]
      [--rounds 5] [--cands 5]
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .budget import BudgetLedger
from .llm_bridge import LLMBridge, solver_config
from .seed_initialization import initial_skill
from .agents.text_setup import ANSWER_CONTRACT, SETUP_REVIEW, reviewed_spec

SPEC_PROMPT = """A user wants a model built. Their request:
"{prompt}"

Derive the task setup. Reply with JSON only:
{{"task_description": "<one paragraph: what the model receives as input and
must produce as output>",
 "input_desc": "<one sentence: what one input item looks like>",
 "match_mode": "span_exact" | "numeric" | "containment",
 "request_language": "<ISO 639-1 code of the language the request implies
for the data — the language the request is written in unless it names
another>",
 "expected_answer_style": "short-text" | "number" | "option-letter" |
"long-text" | "code" | "label",
 "task_type": "factual-recall" | "reading-comprehension" |
"math-problem-solving" | "coding" | "translation" | "classification" |
"summarization" | "other",
 "seed_skill": "<a minimal 1-2 sentence system prompt for the task, ending
by instructing: put the final answer inside <answer></answer> tags>"}}

match_mode guide: numeric = answers are ONLY ever numbers — pure math
problem-solving tasks (numeric mode also grants the long reasoning budget
such tasks need). If answers MIX numbers with words or text spans (e.g.
passage QA where some questions need counting or dates), use span_exact —
its normalization matches numbers too, and the task_type is then
reading-comprehension, not math-problem-solving. span_exact = short text
spans matched exactly (after case/article/punctuation normalization);
containment = free-form short answers judged by whether the reference
appears in the reply."""

DIAGNOSE = """You are the ANALYST for a model's skill refinement.
Task: {prompt}
{input_desc}

CURRENT SKILL:
---
{skill}
---
Score on held-out real examples: {score:.0%}.

Failures of the CURRENT skill (input excerpt, correct answer, model's wrong
answer):
{failures}

Write a DIAGNOSIS only — do NOT write a skill. In at most 5 short bullets:
what recurring failure pattern do you see, and what PROCESS-level strategy
change would fix it (how to read the input, derive/verify candidates,
choose answer granularity and format)? No topic/entity-specific rules.
Output only the bullets."""

REPHRASE = """Your current system prompt (skill) for this task:
---
{skill}
---
An analyst reviewed your mistakes and advises:
{diagnosis}

Rewrite your skill to incorporate this advice, in your own words and your
own style. Keep it compact. Strategies only — no topic or entity-specific
rules. The final answer must go inside <answer></answer> tags. Output ONLY
the new skill text."""

REFLECT = """You are refining the SYSTEM PROMPT (skill) of a model.
Task: {prompt}
{input_desc}

CURRENT SKILL:
---
{skill}
---
Score of the current skill on held-out real examples: {score:.0%}.

Failures of the CURRENT skill (input excerpt, correct answer, model's wrong
answer):
{failures}

Write an IMPROVED complete skill. STRICT RULES for what a skill may contain:
- Allowed: PROCESS instructions — how to read and decompose the input, how
  to derive candidate answers, how to verify them against every constraint
  in the input, how to choose the expected answer GRANULARITY and exact
  wording/format, when to re-check or restart, how to format output.
  Reasoning before answering is allowed if the final answer is inside
  <answer></answer> tags.
- FORBIDDEN: any rule naming specific topics, entities, domains, or
  categories; any rule of the form "when the input is about X, do Y"; rules
  must plausibly help THOUSANDS of unseen inputs, not fix the examples
  above.
Keep it under 40 lines. Output ONLY the new skill text."""

SYNTH = """You create NEW practice items for training a model on this task.
Task: {prompt}
{task}

Real examples of this task's items (format reference):
{examples}

The model in training shows these weaknesses (analyst diagnosis):
{diagnosis}

Write {n} NEW items of the same kind and format that specifically exercise
these weaknesses and are moderately harder than the examples. Rules:
- Each item must be fully self-contained and objectively answerable from
  its own content. Verify each answer yourself before emitting it; only
  emit items whose answer you are certain of.
- Do not copy the examples; vary topics and structure.
- Keep the input format identical to the examples.
Reply with JSON only:
[{{"input": "<item text>", "answers": ["<answer>"]}}, ...]"""


def _norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def _answers(val: str) -> list[str]:
    """Recover gold answers from a (possibly stringified) output cell."""
    v = val
    if isinstance(v, str) and v[:1] in "{[":
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            pass
    if isinstance(v, dict):
        v = v.get("text", v.get("answer", list(v.values())[:1]))
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if str(x).strip()][:6]
    s = str(v).strip()
    m = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if m:
        return [m[-1].strip()]
    return [s] if s else []


def matches(mode: str, golds: list[str], got: str) -> bool:
    if not golds:
        return False
    if mode == "numeric":
        def num(x):
            m = re.findall(r"-?\d[\d,]*\.?\d*", str(x).replace(" ", ""))
            return m[-1].replace(",", "").lstrip("0") or "0" if m else None
        g, p = num(golds[0]), num(got)
        if g is None or p is None:
            return False
        try:
            return abs(float(g) - float(p)) < 1e-6
        except ValueError:
            return g == p
    if mode == "span_exact":
        return any(_norm(g) == _norm(got) for g in golds)
    return any(_norm(g) and _norm(g) in _norm(got) for g in golds)


class _AutoLoop:
    def __init__(self, wd: Path, prompt: str, base_url: str, model: str,
                 exclude_datasets: list[str], exclude_questions: set[str],
                 reflector_base_url: str = "", reflector_model: str = ""):
        self.wd = wd
        wd.mkdir(parents=True, exist_ok=True)
        self.prompt = prompt
        self.exclude_datasets = [e.lower() for e in exclude_datasets if e]
        self.exclude_questions = exclude_questions
        self.ledger = BudgetLedger(wd / "budget.jsonl")
        cfg = solver_config(base_url, model)
        self.bridge = LLMBridge(cfg, self.ledger)
        # Optional stronger reflector: candidate AUTHORING only. Rollouts,
        # acceptance, spec, and gates stay on the solver bridge — the skill
        # must fit the target's error distribution and be gated on target
        # behavior (measured: 8B follows 32B-written rules it cannot write).
        import os
        self.diagnose_mode = False
        self.difficulty_filter = False
        self.curriculum = False
        self.reflect_bridge = self.bridge
        if not (reflector_base_url or reflector_model):
            # default = STRONGEST available reflector (user decision
            # 2026-08-08, mirrors SkillOpt's teacher/student split): frontier
            # agent creds when configured, else the solver itself
            if os.environ.get("P2S_AGENT_MODEL"):
                reflector_base_url = os.environ.get("P2S_AGENT_BASE_URL", "")
                reflector_model = os.environ["P2S_AGENT_MODEL"]
        if reflector_base_url or reflector_model:
            rcfg = solver_config(reflector_base_url or base_url,
                                 reflector_model or model,
                                 api_key_env="P2S_AGENT_API_KEY")
            self.reflect_bridge = LLMBridge(rcfg, self.ledger)
            print(f"[auto] reflector = {rcfg.model} @ {rcfg.base_url}",
                  flush=True)
        self.conc = (int(os.environ["P2S_LOCAL_CONC"])
                     if os.environ.get("P2S_LOCAL_CONC") and cfg.vllm_extras
                     else 32 if cfg.vllm_extras else 4)
        sp = wd / "state.json"
        self.state = (json.loads(sp.read_text()) if sp.exists() else
                      {"round": 0, "spec": None, "banks": [], "skill": None,
                       "train": [], "frozen_val": [], "accepted": [],
                       "cursors": {}, "history": []})

    def save(self) -> None:
        (self.wd / "state.json").write_text(
            json.dumps(self.state, ensure_ascii=False, indent=1))

    # ---------- stage 0: task spec from the user prompt alone ----------
    def derive_spec(self) -> None:
        if self.state["spec"]:
            return
        from prompt2skill.agents.tools import _rightmost_json
        for attempt in range(4):
            out = self.bridge.chat_text(
                [{"role": "user",
                  "content": SPEC_PROMPT.format(prompt=self.prompt)}],
                kind="operator_llm", temperature=0.3, seed=attempt,
                max_tokens=900)
            spec = _rightmost_json(out)
            if (spec and spec.get("match_mode") in
                    ("span_exact", "numeric", "containment")
                    and spec.get("expected_answer_style") in
                    ("short-text", "number", "option-letter", "long-text",
                     "code", "label")
                    and spec.get("task_type") in
                    ("factual-recall", "reading-comprehension",
                     "math-problem-solving", "coding", "translation",
                     "classification", "summarization", "other")
                    and len(str(spec.get("request_language", ""))) == 2
                    and spec.get("seed_skill") and spec.get("task_description")):
                self.state["spec"] = spec
                self.state["skill"] = spec["seed_skill"]
                sd = self.wd / "seed_skill"
                sd.mkdir(exist_ok=True)
                (sd / "SKILL.md").write_text(
                    "---\nname: skill\ndescription: system-derived seed\n---\n"
                    + spec["seed_skill"], encoding="utf-8")
                self.save()
                print(f"[auto spec] mode={spec['match_mode']} "
                      f"seed={spec['seed_skill'][:80]!r}", flush=True)
                return
        raise RuntimeError("spec derivation failed after 4 attempts")

    # ---------- stage 1: dataset discovery ----------
    def discover_banks(self) -> None:
        if self.state["banks"]:
            return
        from prompt2skill.agents.tools import (_rightmost_json,
                                               fetch_hf_rows,
                                               list_hf_datasets_by_task,
                                               search_hf_datasets,
                                               search_hf_datasets_hyde,
                                               select_dataset_columns)
        task = self.state["spec"]["task_description"]
        cands: list[str] = []
        # primary source: HF task-category tags (canonical datasets rarely
        # carry task words in their names, so text search misses them)
        tags_out = self.bridge.chat_text(
            [{"role": "user", "content":
              f"Task: {task}\n\nWhich HuggingFace dataset task-category tags "
              "fit this task? Choose 1-2 from exactly this list: "
              "question-answering, text-classification, summarization, "
              "translation, text-generation, table-question-answering, "
              "visual-question-answering, document-question-answering, "
              "token-classification, sentence-similarity, multiple-choice, "
              'text2text-generation. Reply JSON only: {"tags": ["..."]}'}],
            kind="operator_llm", temperature=0.0, seed=0, max_tokens=200)
        for tag in ((_rightmost_json(tags_out) or {}).get("tags") or [])[:2]:
            for line in list_hf_datasets_by_task(str(tag), 15).splitlines():
                name = line.strip().split(" ")[0]
                if name and not line.startswith("error"):
                    cands.append(name)
        for line in (search_hf_datasets_hyde(task).split("CANDIDATES:")[-1]
                     .splitlines()):
            name = line.strip().split(" ")[0]
            if name and "/" in name or name.isidentifier():
                cands.append(name.strip())
        for line in search_hf_datasets(self.prompt[:80]).splitlines():
            name = line.strip().split(" ")[0]
            if name:
                cands.append(name)
        seen: set[str] = set()
        banks = []
        for did in cands:
            if not did or did in seen or len(banks) >= 3:
                continue
            seen.add(did)
            if any(x in did.lower() for x in self.exclude_datasets):
                print(f"[auto banks] {did}: excluded (eval leakage)",
                      flush=True)
                continue
            sel = select_dataset_columns(did, task)
            if sel.startswith("error") and "terminate" in sel:
                sel = select_dataset_columns(did, task)   # transient crash
            cfg = ""
            if sel.startswith("error"):
                # config-required errors name the config: recover and retry
                m = re.findall(r"load_dataset\('[^']+',\s*'([^']+)'", sel)
                if m:
                    cfg = m[0]
                    sel = select_dataset_columns(did, task, config=cfg)
            try:
                plan = json.loads(sel)
            except json.JSONDecodeError:
                print(f"[auto banks] {did}: skipped ({sel[:100]})", flush=True)
                continue
            if plan.get("verdict") != "relevant":
                print(f"[auto banks] {did}: verdict="
                      f"{plan.get('verdict')} ({str(plan.get('reason'))[:90]})",
                      flush=True)
                continue
            items = self.map_rows(fetch_hf_rows(did, n=8, config=cfg), plan)
            good = [i for i in items
                    if i["answers"] and max(len(a) for a in i["answers"]) < 300]
            if len(good) >= 4 and not self.items_fit_task(did, good[:3]):
                good = []
            if len(good) >= 4:
                # answerability screen: a bank the solver scores 0 on with
                # the seed skill has no learnable signal — unknowable content
                # (e.g. fictional-fact sets) or irreparable format mismatch
                res = self.eval_on(self.state["spec"]["seed_skill"], good[:6])
                passed = sum(ok for ok, _ in res)
                if passed == 0:
                    print(f"[auto banks] {did}: answerability screen "
                          f"rejected (solver 0/{len(res)} with seed skill)",
                          flush=True)
                    good = []
            if len(good) >= 4:
                banks.append({"id": did, "config": cfg,
                              "input_columns": plan["input_columns"],
                              "output_column": plan["output_column"]})
                print(f"[auto banks] accepted {did} cfg={cfg or '-'} "
                      f"in={plan['input_columns']} out={plan['output_column']}",
                      flush=True)
            else:
                print(f"[auto banks] {did}: sample validation failed "
                      f"({len(good)}/8 usable)", flush=True)
        if not banks:
            print("[auto banks] no usable dataset found -> SYNTHESIS mode "
              "(router: generate branch)", flush=True)
        self.state["banks"] = []
        self.save()
        self.state["banks"] = banks
        self.save()

    def items_fit_task(self, did: str, sample: list[dict]) -> bool:
        """Item-level gate: would these ACTUAL items train the user's task?
        Catches what schema checks cannot — wrong language, wrong answer
        style, degenerate content. Generic; fail-closed on parse failure."""
        from prompt2skill.agents.tools import _rightmost_json
        shown = "\n\n".join(
            f"ITEM {i+1} input:\n{it['input'][:500]}\n"
            f"ITEM {i+1} expected answer: {it['answers'][0][:100]!r}"
            for i, it in enumerate(sample))
        # Item-side FACTS only. Everything "expected" is fixed at SPEC time,
        # from the prompt alone, before any items exist — asking for it here
        # lets the shown items anchor the answer (observed: ARC's letter keys
        # became "what the user expects"). Code compares spec vs item facts.
        out = self.bridge.chat_text(
            [{"role": "user", "content":
              f"Candidate training items from dataset {did}:\n{shown}\n\n"
              "Report facts about these items. Reply with JSON only:\n"
              '{"item_language": "<ISO 639-1 code of the language the '
              'candidate items are written in>",\n'
              ' "item_answer_style": "<what these ITEMS\' expected answers '
              'are — one of: short-text, number, option-letter, long-text, '
              'code, label. option-letter means the answer is a choice key '
              'like A/B/C, even if answer options are listed in the '
              'input>",\n'
              ' "item_task_type": "<what skill these items exercise — one '
              'of: factual-recall, reading-comprehension, '
              'math-problem-solving, coding, translation, classification, '
              'summarization, other>",\n'
              ' "input_complete": <true if each item\'s INPUT contains every '
              "component this task input requires: "
              f"{self.state['spec']['input_desc']!r} — false if any required "
              "component (e.g. a passage, a document, an image reference) "
              "is absent from the items>,\n"
              ' "reason": "..."}'}],
            kind="operator_llm", temperature=0.0, seed=0, max_tokens=400)
        parsed = _rightmost_json(out) or {}
        spec = self.state["spec"]
        req = str(spec.get("request_language", "")).strip().lower()[:2]
        got = str(parsed.get("item_language", "")).strip().lower()[:2]
        want = str(spec.get("expected_answer_style", "")).strip().lower()
        have = str(parsed.get("item_answer_style", "")).strip().lower()
        style_match = bool(want) and (want == have or
                                      {want, have} == {"short-text", "number"})
        wtype = str(spec.get("task_type", "")).strip().lower()
        itype = str(parsed.get("item_task_type", "")).strip().lower()
        # QA-family adjacency: RC data trains factoid conventions (measured:
        # SQuAD skill transfer) — everything else must match exactly
        type_match = bool(wtype) and (
            wtype == itype or
            {wtype, itype} == {"factual-recall", "reading-comprehension"})
        ok = (bool(req) and req == got
              and style_match and type_match
              and parsed.get("input_complete") is True)
        if not ok:
            print(f"[auto banks] {did}: item-level gate rejected "
                  f"(request={req or '?'} items={got or '?'} "
                  f"want_style={want or '?'} item_style={have or '?'} "
                  f"want_type={wtype or '?'} item_type={itype or '?'} "
                  f"input_complete={parsed.get('input_complete')}; "
                  f"{str(parsed.get('reason', ''))[:80]})", flush=True)
        return ok

    @staticmethod
    def _flatten_cell(val: str) -> str:
        """Structured cells (nested dict/list reprs) → readable text."""
        v = val
        if isinstance(v, str) and v[:1] in "{[":
            try:
                v = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                return val
        strings: list[str] = []

        def walk(x):
            if isinstance(x, str):
                if x.strip():
                    strings.append(x.strip())
            elif isinstance(x, dict):
                for xv in x.values():
                    walk(xv)
            elif isinstance(x, (list, tuple)):
                for xv in x:
                    walk(xv)
        walk(v)
        return " ".join(strings) if strings else val

    def map_rows(self, raw: str, plan: dict) -> list[dict]:
        if not raw.lstrip().startswith("["):
            return []
        out = []
        for r in json.loads(raw):
            cells = {c: self._flatten_cell(str(r.get(c, "")).strip())
                     for c in plan["input_columns"]}
            parts = [p for p in cells.values() if p]
            if len(plan["input_columns"]) > 1:
                inp = "\n\n".join(
                    f"{c.replace('_', ' ').title()}:\n{cells[c][:5000]}"
                    for c in plan["input_columns"] if cells.get(c))
            else:
                inp = parts[0][:5000] if parts else ""
            ans = _answers(r.get(plan["output_column"], ""))
            if inp and ans:
                out.append({"input": inp, "answers": ans})
        return out

    # ---------- stage 2: the v2 loop ----------
    def clean_fetch(self, n: int) -> list[dict]:
        from prompt2skill.agents.tools import fetch_hf_rows
        seen = {_norm(i["input"])[:120] for i in
                self.state["train"] + self.state["frozen_val"]}
        out: list[dict] = []
        banks = self.state["banks"]
        stalls = 0
        while len(out) < n and stalls < 2 * len(banks):
            for b in banks:
                cur = self.state["cursors"].get(b["id"], 0)
                raw = fetch_hf_rows(b["id"], n=max(40, n), skip=cur,
                                    config=b.get("config", ""))
                self.state["cursors"][b["id"]] = cur + max(40, n)
                items = self.map_rows(raw, b)
                fresh = 0
                cand = []
                for it in items:
                    ni = _norm(it["input"])
                    if ni[:120] in seen:
                        continue
                    if any(q and q in ni for q in self.exclude_questions):
                        continue
                    seen.add(ni[:120])
                    cand.append(it)
                if self.difficulty_filter and cand:
                    # difficulty matching: keep only items the CURRENT skill
                    # fails — the pool tracks the solver's frontier, so
                    # acceptance/frozen-val measure gains where signal lives
                    with ThreadPoolExecutor(self.conc) as ex:
                        res = list(ex.map(
                            lambda it: self.solve(self.state["skill"], it)[0],
                            cand))
                    kept = [it for it, ok in zip(cand, res) if not ok]
                    print(f"[difficulty-filter] kept {len(kept)}/{len(cand)} "
                          "solver-hard items", flush=True)
                    cand = kept
                for it in cand:
                    out.append(it)
                    fresh += 1
                    if len(out) >= n:
                        break
                stalls = stalls + 1 if fresh == 0 else 0
                if len(out) >= n:
                    break
        self.save()
        return out

    DIRECT_PROBE = ("Give the final answer inside <answer></answer> "
                    "tags.")

    def probe_tier(self, items: list[dict]) -> dict:
        """Tier items relative to the CURRENT skill: mastered (current
        solves), frontier (current fails but seed or direct variant solves —
        reachable), deep (all probes fail). Test-free: pool-internal only."""
        with ThreadPoolExecutor(self.conc) as ex:
            cur = list(ex.map(lambda it: self.solve(
                self.state["skill"], it)[0], items))
        mastered = [it for it, ok in zip(items, cur) if ok]
        fails = [it for it, ok in zip(items, cur) if not ok]
        frontier, deep = [], []
        if fails:
            seed = self.state["spec"]["seed_skill"]
            with ThreadPoolExecutor(self.conc) as ex:
                s_ok = list(ex.map(lambda it: self.solve(seed, it)[0], fails))
            rest = [it for it, ok in zip(fails, s_ok) if not ok]
            frontier += [it for it, ok in zip(fails, s_ok) if ok]
            if rest:
                with ThreadPoolExecutor(self.conc) as ex:
                    d_ok = list(ex.map(lambda it: self.solve(
                        self.DIRECT_PROBE, it)[0], rest))
                frontier += [it for it, ok in zip(rest, d_ok) if ok]
                deep += [it for it, ok in zip(rest, d_ok) if not ok]
        print(f"[curriculum] tiered {len(items)}: mastered={len(mastered)} "
              f"frontier={len(frontier)} deep={len(deep)}", flush=True)
        return {"mastered": mastered, "frontier": frontier, "deep": deep}

    def curriculum_round(self, rnd: int, n_cands: int) -> dict:
        """One v2 round on the frontier tier with SIPDO-style mixed
        acceptance (70% fresh frontier + 30% fresh mastered replay) and a
        no-worse-on-replay guard."""
        st = self.state
        if not st["frozen_val"]:
            # accumulate until the frontier band is big enough to train on
            t = {"mastered": [], "frontier": [], "deep": []}
            for _ in range(4):
                raw = self.clean_fetch(450)
                tt = self.probe_tier(raw)
                for k in t:
                    t[k].extend(tt[k])
                if len(t["frontier"]) >= 150:
                    break
            random.Random(0).shuffle(t["mastered"])
            random.Random(0).shuffle(t["frontier"])
            frozen = (t["mastered"][:40] + t["frontier"][:60]
                      + t["deep"][:40])
            st["frozen_val"] = frozen
            fz = {_norm(i["input"])[:120] for i in frozen}
            st["train"] = [i for i in t["frontier"][60:]
                           if _norm(i["input"])[:120] not in fz][:200]
            st["replay"] = [i for i in t["mastered"][40:]
                            if _norm(i["input"])[:120] not in fz][:150]
            st["deep_park"] = [i for i in t["deep"][40:]
                               if _norm(i["input"])[:120] not in fz][:300]
            st.setdefault("stage", 0)
            st.setdefault("champions", [])
            self.save()
        train = st["train"]
        res = self.eval_on(st["skill"], train)
        fails = [dict(it, got=g) for it, (ok, g) in zip(train, res) if not ok]
        score = 1 - len(fails) / max(1, len(train))
        cands = self.reflect_candidates(fails, score, n_cands, rnd)
        # fresh mixed acceptance batch: probe a fresh fetch, split by tier
        fresh_raw = self.clean_fetch(160)
        t = self.probe_tier(fresh_raw)
        fresh = t["frontier"][:84] + t["mastered"][:36]
        n_front = min(84, len(t["frontier"]))
        st.setdefault("replay", []).extend(t["mastered"][36:66])
        st.setdefault("deep_park", []).extend(t["deep"][:60])
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for c in cands:
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            rw = sum(1 for (a, _), (b, _) in
                     zip(cr[n_front:], inc[n_front:]) if a and not b)
            rl = sum(1 for (a, _), (b, _) in
                     zip(cr[n_front:], inc[n_front:]) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            if (w - l > best_stat[0] and w > l and z >= 1.0
                    and rl - rw <= 1):          # no-worse on replay
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0],
                                   "z": round(best_stat[1], 2),
                                   "stage": st["stage"]})
            st["skill"] = best
        # promotion: incumbent mastery of fresh frontier, or dryness handled
        # by caller via history
        inc_front = sum(ok for ok, _ in inc[:n_front]) / max(1, n_front)
        rec = {"round": rnd, "stage": st["stage"], "train": len(train),
               "train_score": round(score, 4), "n_cands": len(cands),
               "accepted": accepted, "margin": best_stat[0],
               "z": round(best_stat[1], 2),
               "frontier_mastery": round(inc_front, 3)}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[curr s{st['stage']} r{rnd}] train={len(train)} "
              f"score={score:.3f} cands={len(cands)} accepted={accepted} "
              f"margin=+{best_stat[0]} z={best_stat[1]:.2f} "
              f"frontier_mastery={inc_front:.2f}", flush=True)
        if inc_front >= 0.7 or self._stage_dry(2):
            self.advance_stage()
        return rec

    def _stage_dry(self, k: int) -> bool:
        h = [r for r in self.state["history"]
             if r.get("stage") == self.state["stage"]]
        return len(h) >= k and all(not r["accepted"] for r in h[-k:])

    def advance_stage(self) -> None:
        """Re-tier under the new incumbent; deep items that became solvable
        migrate to frontier; champion gate: no-worse than previous champion
        on the replay slice."""
        st = self.state
        prev = st["champions"][-1] if st["champions"] else None
        replay_slice = st.get("replay", [])[:60]
        if prev and replay_slice:
            cur_r = self.eval_on(st["skill"], replay_slice)
            prev_r = self.eval_on(prev, replay_slice)
            w = sum(1 for (a, _), (b, _) in zip(cur_r, prev_r) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cur_r, prev_r) if b and not a)
            if l - w > 2:
                print(f"[curriculum] REGRESSION on replay (-{l - w}): "
                      "reverting to previous champion", flush=True)
                st["skill"] = prev
        st["champions"].append(st["skill"])
        pool = st.get("deep_park", []) + st.get("train", [])
        t = self.probe_tier(pool[:400])
        st["train"] = t["frontier"][:250]
        st.setdefault("replay", []).extend(t["mastered"][:80])
        st["deep_park"] = t["deep"]
        st["stage"] = st.get("stage", 0) + 1
        self.save()
        print(f"[curriculum] STAGE -> {st['stage']}: frontier="
              f"{len(st['train'])} deep={len(st['deep_park'])} "
              f"replay={len(st.get('replay', []))}", flush=True)

    def solve(self, skill: str, it: dict) -> tuple[bool, str]:
        mode = self.state["spec"]["match_mode"]
        try:
            resp = self.bridge.chat_text(
                [{"role": "system", "content": skill},
                 {"role": "user", "content": it["input"]}],
                kind="rollout", temperature=0.0, seed=0,
                max_tokens=int(os.environ.get("P2S_ROLLOUT_MAXTOK", 0))
                or (7000 if mode == "numeric" else 1200))
        except Exception as e:
            if "content filter" in str(e).lower() or "400" in str(e)[:40]:
                return False, "[blocked]"
            raise
        m = re.findall(r"<answer>(.*?)</answer>", resp, flags=re.S)
        got = (m[-1] if m else resp).strip()
        return matches(mode, it["answers"], got), got

    def eval_on(self, skill: str, items: list[dict]) -> list[tuple[bool, str]]:
        with ThreadPoolExecutor(self.conc) as ex:
            return list(ex.map(lambda it: self.solve(skill, it), items))

    def reflect_candidates(self, fails: list[dict], score: float,
                           k: int, rnd: int) -> list[str]:
        cands = []
        spec = self.state["spec"]
        for j in range(k):
            random.Random(rnd * 100 + j).shuffle(fails)
            shown = "\n".join(
                f"- input: {f['input'][:200]!r}\n  correct: "
                f"{f['answers'][0]!r}; model said: {f['got'][:60]!r}"
                for f in fails[:8])
            if self.diagnose_mode:
                diagnosis = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": DIAGNOSE.format(
                        prompt=self.prompt, input_desc=spec["input_desc"],
                        skill=self.state["skill"], score=score,
                        failures=shown)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=6000).strip()
                if len(diagnosis) < 20:
                    continue
                self.state["last_diagnosis"] = diagnosis
                text = self.bridge.chat_text(
                    [{"role": "user", "content": REPHRASE.format(
                        skill=self.state["skill"], diagnosis=diagnosis)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=1500).strip()
            else:
                text = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": REFLECT.format(
                        prompt=self.prompt, input_desc=spec["input_desc"],
                        skill=self.state["skill"], score=score,
                        failures=shown)}],
                    kind="operator_llm", temperature=0.9, seed=rnd * 100 + j,
                    max_tokens=6000).strip()
            if len(text) > 40:
                cands.append(text)
        return cands

    # ---------- SIPDO mode: per-round weakness-targeted synthesis ----------
    def synthesize_items(self, n: int, diagnosis: str) -> list[dict]:
        """Generate new items from the frontier agent, grounded in real
        examples and aimed at the current diagnosis. Generic: the agent is
        responsible for emitting only items it has verified; a solver-side
        probe gate (seed/direct) then drops items no probe can solve
        (indistinguishable from wrong ground truth)."""
        pool = self.state["train"][-200:]
        rng = random.Random(1000 + len(self.state["history"]))
        ground = rng.sample(pool, min(6, len(pool))) if pool else []
        examples = ("\n\n".join(
            f"EXAMPLE {i + 1}\nINPUT: {g['input'][:800]}\n"
            f"ANSWER: {g['answers'][0]}" for i, g in enumerate(ground))
            or "(no examples available - invent representative items that "
               "faithfully match the task description, varied in topic, "
               "phrasing, and difficulty)")
        seen = {_norm(i["input"])[:120] for i in
                self.state["train"] + self.state["frozen_val"]
                + self.state.get("synth", [])}
        out: list[dict] = []
        for attempt in range(3):
            if len(out) >= n:
                break
            try:
                text = self.reflect_bridge.chat_text(
                    [{"role": "user", "content": SYNTH.format(
                        prompt=self.prompt,
                        task=self.state["spec"]["task_description"],
                        examples=examples,
                        diagnosis=diagnosis or "(no diagnosis yet - target "
                        "generally challenging variations of the examples)",
                        n=min(30, n - len(out)))}],
                    kind="operator_llm", temperature=1.0,
                    seed=attempt + len(self.state["history"]) * 10,
                    max_tokens=12000)
            except Exception as e:
                print(f"[sipdo] synth call failed: {str(e)[:120]}",
                      flush=True)
                continue
            rows = None
            try:
                rows = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r"\[.*\]", text, flags=re.S)
                if m:
                    try:
                        rows = json.loads(m.group(0))
                    except json.JSONDecodeError:
                        rows = None
            if not isinstance(rows, list):
                continue
            for r in rows if isinstance(rows, list) else []:
                inp = str(r.get("input", "")).strip()[:5000]
                ans = [str(a).strip() for a in (r.get("answers") or [])
                       if str(a).strip()][:6]
                ni = _norm(inp)
                if not inp or not ans or ni[:120] in seen:
                    continue
                if any(q and q in ni for q in self.exclude_questions):
                    continue
                seen.add(ni[:120])
                out.append({"input": inp, "answers": ans, "synth": True})
        if not out:
            return []
        seed_sk = self.state["spec"]["seed_skill"]
        with ThreadPoolExecutor(self.conc) as ex:
            s_ok = list(ex.map(lambda it: self.solve(seed_sk, it)[0], out))
        valid = [it for it, ok in zip(out, s_ok) if ok]
        rest = [it for it, ok in zip(out, s_ok) if not ok]
        if rest:
            with ThreadPoolExecutor(self.conc) as ex:
                d_ok = list(ex.map(lambda it: self.solve(
                    self.DIRECT_PROBE, it)[0], rest))
            valid += [it for it, ok in zip(rest, d_ok) if ok]
        print(f"[sipdo] synthesized {len(out)}, probe-validated "
              f"{len(valid)}", flush=True)
        return valid

    def sipdo_round(self, rnd: int, n_cands: int) -> dict:
        """Plain v2 round + always-on weakness-targeted synthesis: the
        reflector sees failures from the natural real mix PLUS generated
        items aimed at the last diagnosis; acceptance stays anchored on
        fresh REAL items so synthesis cannot skew the gate."""
        st = self.state
        no_banks = not st["banks"]
        if not st["frozen_val"]:
            if no_banks:
                items = self.synthesize_items(180, "")
            else:
                items = self.clean_fetch(400)
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:150]
            st["train"] = items[150:]
            self.save()
        if rnd > 0 and not no_banks:
            st["train"].extend(self.clean_fetch(150))
            self.save()
        synth = self.synthesize_items(90 if no_banks else 45,
                                      st.get("last_diagnosis", ""))
        st.setdefault("synth", []).extend(synth)
        self.save()
        train = st["train"][-260:] + st["synth"][-90:]
        res = self.eval_on(st["skill"], train)
        fails = [dict(it, got=g) for it, (ok, g) in zip(train, res)
                 if not ok]
        score = 1 - len(fails) / max(1, len(train))
        cands = self.reflect_candidates(fails, score, n_cands, rnd)
        fresh = (self.synthesize_items(120, st.get("last_diagnosis", ""))
                 if no_banks else self.clean_fetch(120))
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for c in cands:
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0],
                                   "z": round(best_stat[1], 2)})
            st["skill"] = best
        rec = {"round": rnd, "train": len(train), "n_synth": len(synth),
               "train_score": round(score, 4), "n_cands": len(cands),
               "accepted": accepted, "margin": best_stat[0],
               "z": round(best_stat[1], 2)}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[sipdo r{rnd}] train={len(train)} (+{len(synth)} synth) "
              f"score={score:.3f} cands={len(cands)} accepted={accepted} "
              f"margin=+{best_stat[0]} z={best_stat[1]:.2f}", flush=True)
        return rec

    def round(self, rnd: int, n_cands: int) -> dict:
        st = self.state
        if not st["frozen_val"]:
            items = self.clean_fetch(400)
            random.Random(0).shuffle(items)
            st["frozen_val"] = items[:150]
            st["train"] = items[150:]
            self.save()
        if rnd > 0:
            st["train"].extend(self.clean_fetch(150))
            self.save()
        train = st["train"]
        res = self.eval_on(st["skill"], train)
        fails = [dict(it, got=g) for it, (ok, g) in zip(train, res) if not ok]
        score = 1 - len(fails) / max(1, len(train))
        cands = self.reflect_candidates(fails, score, n_cands, rnd)
        fresh = self.clean_fetch(120)
        inc = self.eval_on(st["skill"], fresh)
        best, best_stat = None, (0, 0.0)
        for c in cands:
            cr = self.eval_on(c, fresh)
            w = sum(1 for (a, _), (b, _) in zip(cr, inc) if a and not b)
            l = sum(1 for (a, _), (b, _) in zip(cr, inc) if b and not a)
            z = (abs(w - l) - 1) / math.sqrt(w + l) if w + l else 0.0
            if w - l > best_stat[0] and w > l and z >= 1.0:
                best, best_stat = c, (w - l, z)
        accepted = best is not None
        if accepted:
            st["accepted"].append({"round": rnd, "skill": best,
                                   "margin": best_stat[0],
                                   "z": round(best_stat[1], 2)})
            st["skill"] = best
        rec = {"round": rnd, "train": len(train),
               "train_score": round(score, 4), "n_cands": len(cands),
               "accepted": accepted, "margin": best_stat[0],
               "z": round(best_stat[1], 2)}
        st["history"].append(rec)
        st["round"] = rnd + 1
        self.save()
        print(f"[auto r{rnd}] train={len(train)} score={score:.3f} "
              f"cands={len(cands)} accepted={accepted} "
              f"margin=+{best_stat[0]} z={best_stat[1]:.2f}", flush=True)
        return rec

    def finalize(self) -> None:
        from prompt2skill.seed_initialization import initial_skill
        st = self.state
        # the user's own prompt is always a candidate: the system's floor is
        # the prompt itself (derived seeds can be WORSE than the user's words
        # - measured: entailment seed 0.221 vs prompt-as-skill 0.82)
        prompt_skill = (self.prompt.strip() + " Put the final answer inside "
                        "<answer></answer> tags.")
        cands = {"prompt": prompt_skill,
                 "seed": initial_skill(st, st["spec"]["seed_skill"]), "final": st["skill"]}
        for a in st["accepted"]:
            cands[f"r{a['round']}"] = a["skill"]
        if not st["frozen_val"]:
            # nothing to select on (e.g. synthesis yielded no validated
            # items): ship the least-fabricated candidate — the prompt
            fallback = initial_skill(st, prompt_skill)
            print("[auto final-select] empty frozen val -> ship initial fallback",
                  flush=True)
            out = self.wd / "final_skill"
            out.mkdir(exist_ok=True)
            (out / "SKILL.md").write_text(
                "---\nname: skill\ndescription: closed-loop auto skill\n"
                "---\n" + fallback, encoding="utf-8")
            print(f"FINAL = initial fallback (no val) at {out}", flush=True)
            return
        scores = {}
        for name, skill in cands.items():
            res = self.eval_on(skill, st["frozen_val"])
            scores[name] = sum(ok for ok, _ in res) / len(res)
            print(f"[auto final-select] {name}: {scores[name]:.3f} on frozen "
                  f"val ({len(st['frozen_val'])})", flush=True)
        # ties break toward the least-fabricated candidate: prompt, then seed
        winner = max(scores, key=lambda k: (scores[k], k == "prompt",
                                            k == "seed"))
        out = self.wd / "final_skill"
        out.mkdir(exist_ok=True)
        (out / "SKILL.md").write_text(
            "---\nname: skill\ndescription: closed-loop auto skill\n---\n"
            + cands[winner], encoding="utf-8")
        print(f"FINAL = {winner} ({scores[winner]:.3f}) at {out}", flush=True)


SPEC_PROMPT += "\n\n" + ANSWER_CONTRACT
SYNTH += "\n\n" + ANSWER_CONTRACT


def write(path, value):
    from .artifacts import write_json
    write_json(path, value)


def checked_count(items, expected, stage):
    if len(items) != expected:
        raise RuntimeError(f"Insufficient {stage} items: {len(items)}/{expected}")
    return items


class AutoLoop(_AutoLoop):
    def derive_spec(self):
        super().derive_spec()
        if self.state.get("setup_review_complete"):
            return
        from prompt2skill.agents.tools import _rightmost_json
        candidate = self.state["spec"]
        write(self.wd / "proposed-spec.json", candidate)
        for attempt in range(3):
            raw = self.reflect_bridge.chat_text(
                [{"role": "user", "content": SETUP_REVIEW.format(
                    request=self.prompt, contract=ANSWER_CONTRACT,
                    candidate=json.dumps(candidate, ensure_ascii=False))}],
                kind="operator_llm", temperature=0, seed=attempt,
                max_tokens=2400)
            result = _rightmost_json(raw)
            write(self.wd / f"setup-review-{attempt}.json", {"response": result})
            try:
                spec = reviewed_spec(result)
            except ValueError:
                continue
            spec["seed_skill"] = spec["seed_skill"].rstrip() + "\n\n" + ANSWER_CONTRACT
            self.state["spec"] = spec
            self.state["skill"] = spec["seed_skill"]
            self.state["setup_review_complete"] = True
            self.save()
            (self.wd / "seed_skill/SKILL.md").write_text(
                "---\nname: skill\ndescription: reviewed generic setup\n---\n" + spec["seed_skill"])
            print("[setup review]", json.dumps({k: spec[k] for k in
                  ("match_mode", "expected_answer_style", "task_type")}), flush=True)
            return
        raise RuntimeError("Shared setup consistency review failed")

    def clean_fetch(self, n):
        return checked_count(super().clean_fetch(n), n, "retrieved")

    def synthesize_items(self, n, diagnosis):
        # The original method emits at most 90 items per call. Accumulate
        # to the requested size with a fixed attempt cap and deduplication.
        out = []
        seen = {_norm(i["input"])[:120] for i in self.state.get("all_synthetic", [])}
        for _ in range(12):
            if len(out) >= n:
                break
            for item in super().synthesize_items(n - len(out), diagnosis):
                key = _norm(item["input"])[:120]
                if key not in seen:
                    seen.add(key)
                    out.append(item)
                    if len(out) == n:
                        break
        checked_count(out, n, "generated")
        self.state.setdefault("all_synthetic", []).extend(out)
        self.save()
        return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="p2s-auto", description="Build a text skill from a task request.")
    ap.add_argument("workdir")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--exclude-datasets", default="")
    ap.add_argument("--exclude-questions", default="")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--cands", type=int, default=5)
    ap.add_argument("--solver-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--solver-model", default="Qwen/Qwen3-32B")
    ap.add_argument("--diagnose-mode", action="store_true")
    ap.add_argument("--difficulty-filter", action="store_true")
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--sipdo", action="store_true")
    ap.add_argument("--reflector-base-url", default="")
    ap.add_argument("--reflector-model", default="")
    ap.add_argument("--seed-skill", type=Path, help="Frozen skill file/directory used to initialize a fresh run")
    args = ap.parse_args()
    os.environ["P2S_TARGET_LLM_BASE_URL"] = args.solver_base_url
    os.environ["P2S_TARGET_MODEL"] = args.solver_model
    excl_q: set[str] = set()
    if args.exclude_questions:
        data = json.loads(Path(args.exclude_questions).read_text())
        for row in (data if isinstance(data, list) else [data]):
            for key in ("question", "problem", "input"):
                if isinstance(row, dict) and row.get(key):
                    excl_q.add(_norm(row[key]))
    loop = AutoLoop(Path(args.workdir), args.prompt,
                    args.solver_base_url, args.solver_model,
                    args.exclude_datasets.split(","), excl_q,
                    reflector_base_url=args.reflector_base_url,
                    reflector_model=args.reflector_model)
    loop.diagnose_mode = args.diagnose_mode
    loop.difficulty_filter = args.difficulty_filter
    loop.curriculum = args.curriculum
    loop.sipdo = args.sipdo
    loop.derive_spec()
    from prompt2skill.seed_initialization import initialize_external_seed
    if initialize_external_seed(loop.state, loop.wd, args.seed_skill):
        loop.save()
    loop.discover_banks()
    no_accept = 0
    for record in reversed(loop.state["history"]):
        if record["accepted"]:
            break
        no_accept += 1
    if not loop.state["banks"]:
        print("[auto] no banks -> forcing synthesis (sipdo) mode", flush=True)
        loop.sipdo = True
        if not loop.state["frozen_val"]:
            items = loop.synthesize_items(400, "")
            random.Random(0).shuffle(items)
            loop.state["frozen_val"] = items[:150]
            loop.state["train"] = items[150:]
            loop.save()
    while loop.state["round"] < args.rounds and no_accept < 3:
        if loop.curriculum:
            rec = loop.curriculum_round(loop.state["round"], args.cands)
        elif loop.sipdo:
            rec = loop.sipdo_round(loop.state["round"], args.cands)
        else:
            rec = loop.round(loop.state["round"], args.cands)
        no_accept = 0 if rec["accepted"] else no_accept + 1
        if no_accept >= 3:
            print("stopping: 3 rounds without an accepted candidate",
                  flush=True)
            break
    loop.finalize()


if __name__ == "__main__":
    main()
