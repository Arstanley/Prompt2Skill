"""Checks that protect the matched-backbone comparison from training leakage."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import automl_matched_backbone as exp


class MatchedBackboneTests(unittest.TestCase):
    def test_response_only_labels_and_padding_preserve_japanese(self):
        from transformers import AutoTokenizer
        cfg = exp.configuration("32b")
        tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], local_files_only=True)
        rows = [{"input": "文字列sの先頭3文字を取得する", "output": "s[:3]"},
                {"input": "リストを逆順にする", "output": "items[::-1]"}]
        encoded = exp.encode_training(tokenizer, "mconala", rows, cfg)
        for row, item in zip(rows, encoded):
            prefix = tokenizer(exp.render(tokenizer, "mconala", row), add_special_tokens=False)["input_ids"]
            self.assertEqual(item["labels"][:len(prefix)], [-100] * len(prefix))
            self.assertEqual(item["input_ids"][:len(prefix)], prefix)
            target = item["labels"][len(prefix):]
            self.assertEqual(target[-1], tokenizer.eos_token_id)
            self.assertEqual(tokenizer.decode(target[:-1]), "<answer>" + row["output"] + "</answer>")
            self.assertIn(row["input"], tokenizer.decode(prefix))
        batch = exp.collate(encoded, tokenizer, "cpu")
        for i, item in enumerate(encoded):
            n = len(item["input_ids"])
            self.assertTrue((batch["labels"][i, n:] == -100).all())
            self.assertTrue((batch["attention_mask"][i, n:] == 0).all())

    def test_lora_updates_only_adapters_and_unload_resets_next_seed(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.set_num_threads(2)
        cfg = exp.configuration("32b")
        base = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16))
        original = {name: value.detach().clone() for name, value in base.state_dict().items()}
        model, params = exp.attach_lora(base, cfg, 0)
        initial_adapters = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        batch = torch.tensor([[1, 3, 5, 7, 9, 2]])
        labels = batch.clone()
        labels[:, :3] = -100
        model.train()
        optimizer = torch.optim.AdamW(params, lr=1e-2)
        loss = model(input_ids=batch, labels=labels).loss
        loss.backward()
        self.assertTrue(all(p.grad is None for name, p in model.named_parameters() if "lora_" not in name))
        optimizer.step()
        self.assertTrue(any(not torch.equal(p, initial_adapters[name])
                            for name, p in model.named_parameters() if p.requires_grad))
        restored = model.unload()
        self.assertEqual(set(restored.state_dict()), set(original))
        self.assertTrue(all(torch.equal(value, original[name]) for name, value in restored.state_dict().items()))
        second, _ = exp.attach_lora(restored, cfg, 0)
        self.assertTrue(all(torch.equal(p, initial_adapters[name])
                            for name, p in second.named_parameters() if p.requires_grad))

    def test_incomplete_adaptations_block_test_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            cfg = {"tasks": ["mconala"], "seeds": [0]}
            cell = out / "cells/p2s/mconala/s0-n1000"
            cell.mkdir(parents=True)
            (cell / "trained.json").write_text(json.dumps({"completed_at": 1}))
            with patch.object(exp, "setup", return_value=(cfg, out)), patch.object(exp, "load_base") as load:
                with self.assertRaisesRegex(RuntimeError, "All twelve adaptations"):
                    exp.evaluate("32b")
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
