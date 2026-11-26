"""Exercise the official SkillOpt trainer through the pilot adapter, offline."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
M = runpy.run_path(str(ROOT / "scripts/reviewer_skillopt.py"))
base = M["base"]


class SkillOptPilotTests(unittest.TestCase):
    def test_native_loop_exports_own_best_and_stops_before_over_budget_step(self):
        with tempfile.TemporaryDirectory(prefix="skillopt-native-smoke-") as tmp:
            folder = Path(tmp)
            for split in ["train", "val", "test"]:
                rows = [] if split == "test" else [{"id": split + str(i), "input": "Question " + str(i),
                    "question": "Question " + str(i), "answers": ["ok"], "context": ""} for i in range(4)]
                base.write(folder / "data" / split / "items.json", rows)
            seed = folder / "seed.md"
            seed.write_text("Seed instructions without repaired formatting.")
            cfg = M["flatten_config"](M["load_config"](str(M["OUT"] / "upstream/configs/searchqa/default.yaml")))
            cfg.update(train_size=4, batch_size=2, num_epochs=2, accumulation=1, seed=0,
                       skill_init=str(seed), out_root=str(folder / "native"), split_dir=str(folder / "data"),
                       sel_env_num=4, eval_test=False, analyst_workers=1, minibatch_size=2,
                       max_solver_evaluations=10, reasoning_effort="")
            actual_calls = []

            class FakeSession:
                def evaluate(self, task, skill, items, key, **kwargs):
                    actual_calls.append(len(items))
                    outcomes = ["FORMAT FIX" in skill or i % 2 == 0 for i in range(len(items))]
                    return [{"id": x["id"], "ok": ok, "f1": float(ok),
                             "prediction": "ok" if ok else "bad", "response": "ok" if ok else "bad"}
                            for x, ok in zip(items, outcomes)]

            stages = []

            def fake_editor(system, user, stage="optimizer", **kwargs):
                stages.append(stage)
                edits = [{"op": "append", "content": "FORMAT FIX " + str(i)}
                         for i in range(6 if stage == "merge" else 4)]
                return json.dumps({"batch_size": 2, "failure_summary": [{"failure_type": "format", "count": 2, "description": "Fix format"}],
                                   "patch": {"edits": edits}, "edits": edits}), {"prompt_tokens": 0, "completion_tokens": 0}

            adapter = M["PilotAdapter"]("squad", FakeSession(), cfg)
            with patch.object(M["transport"], "chat_optimizer", fake_editor), patch.object(base, "status"), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(M["SolverBudgetReached"]):
                    M["ReflACTTrainer"](cfg, adapter).train()
            self.assertEqual(sum(actual_calls), 10)
            self.assertEqual(adapter.used, 10)
            self.assertIn("FORMAT FIX", (folder / "native/best_skill.md").read_text())
            self.assertIn("analyst", stages)
            self.assertIn("ranking", stages)
            self.assertIn("merge", stages)
            with self.assertRaises(M["CampaignHalt"]):
                adapter.build_eval_env(4, "valid_unseen", 0)

    def test_terminal_evaluation_requires_both_frozen_skills(self):
        with tempfile.TemporaryDirectory(prefix="skillopt-barrier-") as tmp:
            original = M["terminal"].__globals__["OUT"]
            M["terminal"].__globals__["OUT"] = Path(tmp)
            try:
                with self.assertRaises(AssertionError):
                    M["terminal"](None, "squad", {"tasks": ["searchqa", "squad"]})
            finally:
                M["terminal"].__globals__["OUT"] = original


if __name__ == "__main__":
    unittest.main()
