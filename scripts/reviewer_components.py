"""One-run component comparisons using the existing controlled P2S runner."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import finish_paper_ablations as continuation
import paper_ablations as paper
from prompt2skill.ablation import digest, read_json, write_json
from run_component_ablations_parallel import Experiment as ParallelExperiment

OUT = ROOT / "runs/reviewer-components-20261108"
CONFIG = ROOT / "configs/reviewer_components.json"


def spending_ceiling(contract, override=None):
    if override is None:
        return contract["campaign_ceiling_usd"]
    allowance = override["campaign_allowance_usd"]
    if (isinstance(allowance, bool) or not isinstance(allowance, (int, float))
            or not math.isfinite(allowance) or allowance <= 0):
        raise ValueError("campaign spending allowance must be positive and finite")
    return min(contract["config"]["proxy_spend_ceiling_usd"],
               contract["starting_spend_usd"] + allowance)


def extended_source_ids(previous, discovered, excluded, limit):
    retained = [row["id"] for row in previous]
    if limit < len(retained):
        raise ValueError("source extension cannot remove previous candidates")
    if limit == len(retained):
        return retained
    for name in discovered:
        if name not in retained and not any(token in name.lower() for token in excluded):
            retained.append(name)
        if len(retained) >= limit:
            break
    return retained


def normalize_skill(text):
    value = text.strip()
    fenced = re.fullmatch(r"```(?:markdown|md|text)?\s*\n(.*?)\n```", value, re.S)
    if fenced:
        value = fenced.group(1).strip()
    wrapped = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", value, re.S)
    return wrapped.group(1).strip() if wrapped else value


def last_incumbent(records):
    if not records:
        raise ValueError("a completed optimization trajectory is required")
    record = records[-1]
    chosen = record["chosen"]
    return record["incumbent"] if chosen is None else record["candidates"][chosen]


def selection_order(summary, final):
    checkpoints = summary["checkpoints"]
    return list(dict.fromkeys([checkpoints[0]["skill"], summary["seed_skill"],
                               final, *[row["skill"] for row in checkpoints]]))


def author_prompt(spec, examples):
    return (
        "Write one reusable skill (system prompt) for Qwen3-32B. Infer general "
        "procedures from the task specification and the 10 input-reference examples. "
        "Do not copy example-specific answers or entities into the skill. You have "
        "no solver rollouts, errors, evaluation scores, or test data. Keep the skill "
        "under 40 lines. Return only plain skill text, with no preamble, code fence, "
        "or enclosing answer tags. Instruct the FUTURE SOLVER to put its final "
        "answer inside <answer></answer> tags; do not wrap your own skill in them.\n"
        "TASK SPECIFICATION:\n" + json.dumps({key: value for key, value in spec.items()
                                             if key != "seed_skill"}) +
        "\nEXAMPLES:\n" + json.dumps([{"input": row["input"], "answers": row["answers"]}
                                      for row in examples], ensure_ascii=False)
    )


class Experiment(continuation.Experiment):
    propose = ParallelExperiment.propose

    def __init__(self, out, cfg, task):
        cfg = {**cfg, "solver_base_url": f"http://127.0.0.1:{cfg['task_ports'][task]}/v1"}
        super().__init__(out / task, cfg)
        self.task = task
        self.session.cfg = cfg
        contract = read_json(out / "execution-contract.json")
        self.deadline = contract["deadline"]
        original_guard = self.session.guard
        original_chat = self.session.chat

        def guarded_budget():
            path = out / "spending-guard.json"
            override = read_json(path) if path.exists() else None
            self.session.cfg = {**cfg, "proxy_spend_ceiling_usd": spending_ceiling(contract, override)}
            original_guard()

        def guarded_chat(*args, **kwargs):
            if time.time() >= self.deadline:
                raise paper.BudgetPause("campaign wall-time limit reached")
            return original_chat(*args, **kwargs)

        self.session.guard = guarded_budget
        self.session.chat = guarded_chat

    def demos(self, task, seed):
        return []

    def specification(self, task, seed, count, demos):
        (self.out / "artifacts" / task / f"rep{seed}" / "k0").mkdir(parents=True, exist_ok=True)
        spec = super().specification(task, seed, count, demos)
        spec = {**spec, "seed_skill": normalize_skill(spec["seed_skill"])}
        write_json(self.out / "artifacts" / task / f"rep{seed}" / "k0/spec.json", spec)
        return spec

    def candidates(self, task, seed, count, spec):
        amendment_path = self.out.parent / "acquisition-extension.json"
        if task != "squad" or not amendment_path.exists():
            return super().candidates(task, seed, count, spec)
        from huggingface_hub import HfApi
        amendment = read_json(amendment_path)
        folder = self.out / "artifacts" / task / f"rep{seed}" / f"k{count}"
        path = folder / "discovery-extended.json"
        if path.exists():
            return read_json(path)
        previous = read_json(folder / "discovery.json")
        plan_path = folder / "search-plan-extended.json"
        if plan_path.exists():
            plan = read_json(plan_path)
        else:
            for attempt in range(3):
                response = self.session.chat(f"extended-search/{task}/{seed}/{count}/{attempt}",
                    [{"role": "user", "content":
                      "Suggest four additional public dataset catalog search keywords for "
                      "the task below. Sources must support English passage-based reading "
                      "comprehension with short answer text, not answer-choice letters. "
                      "Use dataset repository name fragments, not descriptive sentences. "
                      "Do not name evaluation benchmarks. No corpus, examples, solver "
                      "scores, or test results are provided. Return JSON "
                      "{\"queries\":[four keywords],\"tags\":[one task tag]}.\n" +
                      spec["task_description"]}], actor="author", temperature=.3,
                    seed=seed, max_tokens=2000 * (attempt + 1))
                try:
                    plan = paper.parse_json(response, dict)
                except ValueError:
                    continue
                queries, tags = plan.get("queries"), plan.get("tags", [])
                if (isinstance(queries, list) and queries
                        and isinstance(tags, list)
                        and all(isinstance(value, str) and value.strip() for value in queries + tags)):
                    break
            else:
                raise paper.AcquisitionFailure("extended dataset search plan did not validate")
            write_json(plan_path, plan)
        api = HfApi()
        found = []
        tags = list(dict.fromkeys(previous["search_plan"].get("tags", []) + plan.get("tags", [])))
        queries = list(dict.fromkeys(previous["search_plan"].get("queries", []) + plan.get("queries", [])[:4]))
        for tag in tags[:2]:
            found.extend(row.id for row in api.list_datasets(filter="task_categories:" + str(tag),
                         sort="downloads", direction=-1, limit=amendment["catalog_limit"]))
        for query in queries:
            found.extend(row.id for row in api.list_datasets(search=str(query),
                         sort="downloads", direction=-1, limit=amendment["catalog_limit"]))
        names = extended_source_ids(previous["sources"], found,
                    self.cfg["tasks_config"][task]["exclude_datasets"], amendment["source_limit"])
        known = {row["id"]: row for row in previous["sources"]}
        sources = []
        for name in names:
            if name in known:
                sources.append(known[name])
            else:
                try:
                    sources.append({"id": name, "revision": api.dataset_info(name).sha})
                except Exception:
                    sources.append({"id": name, "unavailable": True})
        result = {"search_plan": previous["search_plan"], "additional_search_plan": plan,
                  "sources": sources, "extension": amendment,
                  "original_discovery_hash": digest(previous)}
        write_json(path, result)
        self.progress(stage="extended_source_validation", task=task, candidates=len(sources))
        with ThreadPoolExecutor(amendment["inspection_concurrency"]) as executor:
            list(executor.map(lambda source: self.inspect_source(task, seed, count, spec, source), sources))
        return result

    def optimize_condition(self, arm, spec, split):
        summary = self.optimize(self.task, 0, arm, spec, split)
        folder = self.out / "runs" / self.task / "rep0" / arm
        records = [read_json(folder / "rounds" / f"{rnd}.json")
                   for rnd in range(self.cfg["rounds"])]
        final = last_incumbent(records)
        values = {row["skill"]: row["score"] for row in summary["checkpoints"]}
        ordered = selection_order(summary, final)
        chosen = max(ordered, key=values.__getitem__)
        summary.update(skill=chosen, last_incumbent=final,
                       validation_score=values[chosen],
                       selection_rule="Direct, seed, final incumbent, earlier accepted skills",
                       checkpoints=[{"skill": text, "score": values[text]} for text in ordered],
                       selected_index=ordered.index(chosen))
        write_json(folder / "selection.json", summary)
        (folder / "SKILL.md").write_text(chosen + "\n")
        (folder / "last_incumbent.md").write_text(final + "\n")
        return summary

    def construct(self):
        frozen_path = self.out / "frozen-skills.json"
        if frozen_path.exists():
            frozen = read_json(frozen_path)
            if frozen["hashes"] != {label: digest(text) for label, text in frozen["skills"].items()}:
                raise ValueError("previously frozen skills changed")
            self.progress(stage="skills_frozen", task=self.task, reused=True)
            return
        self.progress(stage="prepare", task=self.task)
        base, demos, spec, full = self.prepare(self.task, 0)
        write_json(self.out / "data-summary.json", {
            "specification": spec, "full_split_hash": digest(full),
            "partition_counts": {"reflection": len(full["train"]),
                                 "acceptance": sum(map(len, full["acceptance"])),
                                 "selection": len(full["validation"])},
            "retrieved_sources": sorted({row.get("source", "unknown")
                                          for row in full["train"]})})
        self.optimize_condition("full", spec, full)
        synthetic_spec, synthetic = self.arm_data(self.task, 0, "data_synthetic",
                                                  base, demos, spec, full)
        self.optimize_condition("data_synthetic", synthetic_spec, synthetic)
        examples = list(full["train"])
        random.Random(9710).shuffle(examples)
        examples = examples[:self.cfg["skill_examples"]]
        if len(examples) != 10:
            raise ValueError("exactly ten reflection examples are required")
        write_json(self.out / "author-examples.json", examples)
        prompt = author_prompt(spec, examples)
        skills = {}
        for label, actor in (("gpt55_10_examples", "author"),
                             ("qwen32b_10_examples", "solver")):
            response = self.session.chat(f"example-author/{self.task}/{label}",
                [{"role": "user", "content": prompt}], actor=actor,
                temperature=.7, seed=0, max_tokens=6000)
            skill = normalize_skill(response)
            if len(skill) < 40:
                raise ValueError("skill author returned an unusable skill")
            skills[label] = skill
            path = self.out / "skills" / label / "SKILL.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(skill + "\n")
        full_summary = read_json(self.out / "runs" / self.task / "rep0/full/selection.json")
        synthetic_summary = read_json(self.out / "runs" / self.task /
                                       "rep0/data_synthetic/selection.json")
        skills.update(full_p2s=full_summary["skill"],
                      description_only_synthesis=synthetic_summary["skill"],
                      last_incumbent=full_summary["last_incumbent"])
        write_json(self.out / "frozen-skills.json", {
            "skills": skills, "hashes": {label: digest(text) for label, text in skills.items()},
            "frozen_at": time.time(), "examples_hash": digest(examples),
            "baseline_budget_note": "One author call each; not equal realized optimization compute"})
        self.progress(stage="skills_frozen", task=self.task)

    def evaluate_frozen(self):
        frozen = read_json(self.out / "frozen-skills.json")
        task_cfg = self.cfg["tasks_config"][self.task]
        items = paper.test_items(self.task, task_cfg["test_n"])
        by_skill, results = {}, {}
        for label, skill in frozen["skills"].items():
            self.progress(stage="target_evaluation", task=self.task, condition=label)
            hashed = digest(skill)
            if hashed not in by_skill:
                predictions = self.session.evaluate(skill, items,
                    f"target/{self.task}/{hashed}", mode=task_cfg["test_metric"],
                    max_tokens=task_cfg["test_max_tokens"])
                by_skill[hashed] = {"n": len(predictions),
                    "correct": sum(row["ok"] for row in predictions),
                    "score": sum(row["ok"] for row in predictions) / len(predictions),
                    "skill_hash": hashed}
                write_json(self.out / "evaluations" / (hashed + ".json"), predictions)
            results[label] = by_skill[hashed]
            write_json(self.out / "results.json", results)
        self.progress(stage="complete", task=self.task)
        return results


def run_phase(experiments, method):
    with ThreadPoolExecutor(len(experiments)) as executor:
        return list(executor.map(lambda experiment: getattr(experiment, method)(), experiments))


def freeze_contract(out, cfg):
    path = out / "execution-contract.json"
    files = [CONFIG, Path(__file__), ROOT / "scripts/paper_ablations.py",
             ROOT / "scripts/finish_paper_ablations.py",
             ROOT / "scripts/run_component_ablations_parallel.py", ROOT / "prompt2skill/ablation.py"]
    code = {str(file.relative_to(ROOT)): digest(file.read_text()) for file in files}
    if path.exists():
        contract = read_json(path)
        if contract["config"] != cfg or contract["code"] != code:
            raise ValueError("frozen campaign configuration or code changed")
        return contract
    from proxy_budget_guard import proxy_reader
    spend = proxy_reader()()
    contract = {"config": cfg, "code": code, "created_at": time.time(),
                "deadline": time.time() + cfg["max_hours"] * 3600,
                "starting_spend_usd": spend,
                "campaign_ceiling_usd": min(cfg["proxy_spend_ceiling_usd"],
                                             spend + cfg["campaign_allowance_usd"]),
                "authorization": "User authorized one SQuAD and SearchQA run, and stopping GPU jobs",
                "target_evaluation_barrier": "All four optimization trajectories and both author baselines frozen"}
    write_json(path, contract)
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "run", "status"])
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    if args.command == "status":
        for task in cfg["tasks"]:
            path = OUT / task / "progress.json"
            print(json.dumps({"task": task, "progress": read_json(path) if path.exists() else None}))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = freeze_contract(OUT, cfg)
        cfg = {**cfg, "proxy_spend_ceiling_usd": contract["campaign_ceiling_usd"]}
        experiments = [Experiment(OUT, cfg, task) for task in cfg["tasks"]]
        for experiment in experiments:
            experiment.session.guard()
            models = paper.endpoint_health(experiment.session.solver.cfg.base_url)
            if cfg["solver_model"] not in models:
                raise ValueError("incorrect solver model at configured endpoint")
        if args.command == "preflight":
            print(json.dumps({"preflight": "passed", "tasks": cfg["tasks"],
                              "deadline": contract["deadline"]}))
            return
        try:
            write_json(OUT / "status.json", {"stage": "construction", "at": time.time()})
            run_phase(experiments, "construct")
            write_json(OUT / "optimization.complete.json", {"at": time.time(),
                "skill_hashes": {experiment.task: read_json(experiment.out / "frozen-skills.json")["hashes"]
                                 for experiment in experiments}})
            write_json(OUT / "status.json", {"stage": "target_evaluation", "at": time.time()})
            results = run_phase(experiments, "evaluate_frozen")
            write_json(OUT / "results.json", dict(zip(cfg["tasks"], results)))
            lines = ["# Reviewer component comparisons", "", "One independent run per task; Qwen3-32B solver.",
                     "", "| Condition | SQuAD EM (%) | SearchQA containment EM (%) |",
                     "|---|---:|---:|"]
            for label in results[0]:
                lines.append("| " + " | ".join([label, *[f"{100 * result[label]['score']:.2f}"
                                                        for result in results]]) + " |")
            lines.extend(["", "The 10-example baselines use one author call each, not equal realized optimization compute.",
                          "Last-incumbent export reuses the full P2S trajectory. Target evaluation starts only after all skills freeze.",
                          "No across-run standard deviation or statistical superiority is inferred.", ""])
            (OUT / "REPORT.md").write_text("\n".join(lines))
            write_json(OUT / "status.json", {"stage": "complete", "at": time.time()})
        except Exception as exc:
            write_json(OUT / "status.json", {"stage": "paused_budget" if isinstance(exc, paper.BudgetPause)
                                              else "failed", "error_type": type(exc).__name__,
                                              "at": time.time()})
            raise


if __name__ == "__main__":
    main()