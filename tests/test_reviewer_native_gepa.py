"""Verify that native GEPA exports its own return value, with no extra selector."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import reviewer_seed_envelope_repair as repair


class NativeSelection(unittest.TestCase):
    def test_uses_official_best_and_all_development_items_without_selection_calls(self):
        def item(i):
            return {"id": str(i), "input": str(i), "answers": ["a"]}
        split = {"train": [item(i) for i in range(4)],
                 "acceptance": [[item(4), item(5)], [item(6), item(7)]],
                 "validation": [item(8), item(9)]}
        candidates = [{"SKILL.md": "initial"}, {"SKILL.md": "official winner"}]
        result = SimpleNamespace(candidates=candidates, val_aggregate_scores=[.2, .8],
                                 best_idx=1, best_candidate=candidates[1], total_metric_calls=42)
        session = Mock()
        cfg = {"seed": 0, "gepa": {"max_optimization_rollouts": 7400,
                "max_iterations": 25, "reflection_minibatch_size": 8}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(repair, "OUT", Path(tmp)), \
             patch.object(repair.experiment, "OUT", Path(tmp)), \
             patch("gepa.optimize", return_value=result) as optimize, \
             patch.object(repair.experiment, "select", side_effect=AssertionError("extra selector called")):
            selected = repair.gepa_native_run(session, "squad", "initial", split, cfg)
            self.assertEqual(selected["skill"], "official winner")
            self.assertEqual(selected["selection_rollouts"], 0)
            self.assertEqual(selected["selection_policy"], "gepa_native_development_best")
            self.assertEqual([r["id"] for r in optimize.call_args.kwargs["valset"]],
                             [str(i) for i in range(4, 10)])
            self.assertEqual(optimize.call_args.kwargs["max_metric_calls"], 7400)
            session.evaluate.assert_not_called()
            repair.gepa_native_run(session, "squad", "initial", split, cfg)
            optimize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
