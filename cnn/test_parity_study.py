import copy
import unittest

import torch

import parity_study as study


class ParityStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_three_partitions_are_disjoint_and_balanced(self):
        y = torch.arange(10).repeat_interleave(6000)
        groups = study.partition(y)
        all_ids = torch.cat(list(groups.values()))
        self.assertEqual(len(all_ids), 60000)
        self.assertEqual(len(all_ids.unique()), 60000)
        for name, count in (("train", 50000), ("feedback", 5000), ("selection", 5000)):
            self.assertEqual(len(groups[name]), count)
            self.assertTrue(torch.equal(torch.bincount(y[groups[name]]), torch.full((10,), count // 10)))

    def test_all_edit_operations_preserve_schema_and_input_state(self):
        model = study.SmallCNN()
        original = study.cpu_state(model)
        saved = copy.deepcopy(original)
        ops = sum(study.operations(), [])
        self.assertEqual(len(ops), 484)
        changed_keys = set()
        for op in ops:
            candidate = study.apply_edit(original, op)
            model.load_state_dict(candidate, strict=True)
            for key, value in candidate.items():
                self.assertEqual(value.shape, original[key].shape)
                self.assertEqual(value.dtype, original[key].dtype)
                self.assertTrue(torch.isfinite(value).all())
                if not torch.equal(value, original[key]):
                    changed_keys.add(key)
        self.assertEqual(changed_keys, set(original))
        for key in original:
            torch.testing.assert_close(original[key], saved[key], rtol=0, atol=0)

    def test_exact_parity_is_full_gap_recovery(self):
        import numpy as np
        early = np.array([True, False, False, False])
        final = np.array([True, True, True, False])
        result = study.comparison(early, final, final)
        self.assertEqual(result["gap_closed_pct"], 100.)
        self.assertEqual(result["remaining_gap_pp"], 0.)
        self.assertEqual(result["candidate_minus_final_ci95_pp"], [0., 0.])

    def test_head_refit_does_not_modify_convolutions(self):
        torch.manual_seed(91)
        model = study.SmallCNN()
        initial = study.cpu_state(model)
        x = torch.rand(40, 1, 28, 28)
        y = torch.arange(10).repeat(4)
        result, report = study.head_refit(initial, x[:30], y[:30], x[30:], y[30:])
        for key in initial:
            if key.startswith("conv"):
                torch.testing.assert_close(result[key], initial[key], rtol=0, atol=0)
        self.assertEqual(len(report["trace"]), 5)
        self.assertTrue(all(value.grad is None for value in result.values()))


if __name__ == "__main__":
    unittest.main()
