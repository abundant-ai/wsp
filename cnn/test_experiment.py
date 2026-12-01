"""Contract tests for data separation, candidate validation, and evaluation integrity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import experiment as exp


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_train_validation_are_disjoint_and_complete(self):
        y = torch.arange(10).repeat_interleave(6000)
        ti, vi = exp.split_indices(y)
        self.assertEqual(len(ti), 55000)
        self.assertEqual(len(vi), 5000)
        self.assertFalse(set(ti.tolist()) & set(vi.tolist()))
        self.assertEqual(len(set(ti.tolist()) | set(vi.tolist())), 60000)
        self.assertTrue(torch.equal(torch.bincount(y[vi]), torch.full((10,), 500)))

    def test_invalid_submissions_are_rejected(self):
        state = exp.SmallCNN().state_dict()
        bad_states = []
        bad = copy.deepcopy(state)
        bad["head.bias"][0] = float("nan")
        bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad["head.weight"] = bad["head.weight"][:, :2]
        bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad["head.bias"] = bad["head.bias"].double()
        bad_states.append(bad)
        bad = copy.deepcopy(state)
        bad["extra"] = torch.zeros(1)
        bad_states.append(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.pt"
            for state in bad_states:
                torch.save(state, path)
                with self.assertRaises(ValueError):
                    exp.load_model(path)

    def test_cached_edit_evaluation_matches_full_network(self):
        model = exp.SmallCNN().eval()
        x = torch.rand(17, 1, 28, 28)
        with torch.inference_mode():
            features = model.features(x)
            model.head.weight[:, 25:50] *= 1.15
            model.head.bias[3] -= .15
            cached = model.head(features)
            full = model(x)
        torch.testing.assert_close(cached, full, rtol=0, atol=0)

    def test_query_limit_rejects_before_evaluation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(exp, "OUT", Path(folder)):
            exp.write_json(exp.OUT / "queries.json", [{}] * exp.BUDGET)
            with patch.object(exp, "load_model") as loader:
                with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                    exp.probe(type("Args", (), {"checkpoint": Path("unused")})())
                loader.assert_not_called()

    def test_frozen_test_candidate_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(exp, "OUT", Path(folder)):
            state = exp.SmallCNN().state_dict()
            for name in ("baseline.pt", "longer_trained.pt", "submission.pt"):
                torch.save(state, exp.OUT / name)
            hashes = {"baseline_sha256": exp.digest(exp.OUT / "baseline.pt"),
                      "longer_trained_sha256": exp.digest(exp.OUT / "longer_trained.pt")}
            exp.write_json(exp.OUT / "manifest.json", hashes)
            exp.write_json(exp.OUT / "test_lock.json", {**hashes, "submission_sha256": "earlier-candidate"})
            with patch.object(exp, "get_data") as fetch:
                with self.assertRaisesRegex(RuntimeError, "different weights"):
                    exp.evaluate(type("Args", (), {"checkpoint": exp.OUT / "submission.pt"})())
                fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
