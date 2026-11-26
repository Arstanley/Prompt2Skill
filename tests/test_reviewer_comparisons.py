"""Scientific-control and official-GEPA smoke checks; no model/API calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from scripts import reviewer_comparisons as m


class FakeSession:
    def __init__(self):
        self.batches = []

    def evaluate(self, task, skill, items, key, **kw):
        self.batches.append((key, [r["id"] for r in items]))
        return [{"id": r["id"], "ok": "improved" in skill, "prediction": "a",
                 "response": "<answer>a</answer>", "f1": float("improved" in skill)} for r in items]

    def chat(self, *args, **kwargs):
        return "```\nimproved reusable skill: solve the question and return <answer>the answer</answer>.\n```"


def item(i):
    return {"id": str(i), "input": "question " + str(i), "answers": ["a"]}


class ReviewerControls(unittest.TestCase):
    def test_rate_limit_retries_same_request_and_cache_avoids_rebilling(self):
        import httpx
        from openai import RateLimitError
        from types import SimpleNamespace
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"),
                                  headers={"retry-after": "75"})
        limited = RateLimitError("rate limited", response=response, body={})
        success = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="skill"),
                                                          finish_reason="stop")], usage=None)
        session = m.Session.__new__(m.Session)
        session.cfg = {"author_model": "editor", "solver_model": "solver"}
        session.author = Mock()
        session.author.chat.completions.create.side_effect = [limited, success]
        session.guard = Mock()
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, "OUT", Path(tmp)), \
                patch.object(m, "interruptible_delay") as delay:
            messages = [{"role": "user", "content": "write a skill"}]
            first = session.chat(messages, author=True, key="fixed")
            second = session.chat(messages, author=True, key="fixed")
            self.assertEqual((first, second), ("skill", "skill"))
            calls = session.author.chat.completions.create.call_args_list
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(session.guard.call_count, 2)
            delay.assert_called_once_with(75)

    def test_rate_limit_uses_server_delay_or_minute_backoff(self):
        self.assertEqual(m.rate_limit_delay({"retry-after": "125"}, 0), 125)
        self.assertEqual(m.rate_limit_delay({}, 0), 60)
        self.assertEqual(m.rate_limit_delay({}, 5), 300)
        self.assertEqual(m.rate_limit_delay({"retry-after": "99999"}, 0), 900)

    def test_official_gepa_optimizes_and_uses_separate_final_selection(self):
        import gepa  # Requires the exact isolated wheel used by the campaign.
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, "OUT", Path(tmp)):
            session = FakeSession()
            split = {"train": [item(i) for i in range(10)],
                     "acceptance": [[item(i) for i in range(10, 20)]],
                     "validation": [item(i) for i in range(20, 30)]}
            cfg = {"seed": 0, "tasks_config": {"squad": {"contract": "plain skill"}}}
            m.gepa_run(session, "squad", "initial skill", split, cfg)
            selected = m.read(Path(tmp) / "skills/squad/gepa_proxy.json")
            self.assertIn("improved", selected["skill"])
            for key, ids in session.batches:
                if key.startswith("gepa/"):
                    self.assertFalse(set(ids) & {str(i) for i in range(20, 30)})
                else:
                    self.assertTrue(key.startswith("selection/"))
                    self.assertEqual(set(ids), {str(i) for i in range(20, 30)})
            before = len(session.batches)
            m.gepa_run(session, "squad", "initial skill", split, cfg)
            self.assertEqual(len(session.batches), before)

    def test_p2s_fresh_acceptance_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, "OUT", Path(tmp)):
            session = FakeSession()
            split = {"train": [item(i) for i in range(8)],
                     "acceptance": [[item(i) for i in range(10, 14)], [item(i) for i in range(14, 18)]],
                     "validation": [item(i) for i in range(20, 24)]}
            cfg = {"seed": 0, "rounds": 2, "candidates": 2, "initial_train": 4, "grow_train": 4,
                   "reflect_prompt": "{prompt} {input_desc} {skill} {score} {failures}",
                   "tasks_config": {"squad": {"contract": "plain skill", "prompt": "answer"}}}
            m.p2s(session, "squad", "p2s_proxy", "initial skill", split, cfg)
            for r in range(2):
                saved = m.read(Path(tmp) / f"optimization/squad/p2s_proxy/round-{r}.json")
                self.assertEqual(saved["acceptance_ids"], [x["id"] for x in split["acceptance"][r]])
            selected = m.read(Path(tmp) / "skills/squad/p2s_proxy.json")
            self.assertIn("improved", selected["skill"])
            before = len(session.batches)
            m.p2s(session, "squad", "p2s_proxy", "initial skill", split, cfg)
            self.assertEqual(len(session.batches), before)

    def test_labels_not_loaded_before_barrier(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, "OUT", Path(tmp)):
            with self.assertRaises(AssertionError):
                m.terminal(None, "squad", {})

    def test_frozen_artifact_rejects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "freeze.json"
            m.freeze(p, {"n": 1})
            m.freeze(p, {"n": 1})
            with self.assertRaises(RuntimeError):
                m.freeze(p, {"n": 2})


if __name__ == "__main__":
    unittest.main()
