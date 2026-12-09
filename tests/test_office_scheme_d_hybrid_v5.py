from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Categorical, Normal, kl_divergence

from scripts import office_scheme_d_hybrid_v5 as trial
from scripts.agent_workflow import read_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays


class StabilityStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trial.v4.setup_torch()
        _, pairs, cls.signals, cls.labels, tracks, test = trial.v2.input_data()
        cls.pair = pairs[0]
        cls.track = {key: arr[:16] for key, arr in tracks[cls.pair[1]].items()}
        cls.val = trial.validation_track()
        assert cls.val["category"].shape == test["category"].shape
        assert not np.array_equal(cls.val["category"], test["category"])

    def test_new_loop_replays_both_v4_constituents_bit_for_bit(self):
        fitting = self.pair, self.signals, self.labels, self.track, self.val
        with TemporaryDirectory(dir="/tmp") as tmp:
            for name, plan in (("head-lr", trial.HEAD_PLAN), ("split-clip", trial.Plan(head_lr=trial.v2.LR, split=True))):
                old, new = Path(tmp) / name, Path(tmp) / f"check-{name}"
                trial.v4.fit_variant(name, *fitting, old)
                now = trial.fit(name, plan, *fitting, new)
                expected = read_json(old / "summary.json")
                self.assertEqual(now["final_weight_sha256"], expected["final_weight_sha256"])
                self.assertEqual(now["validation"], expected["heldout"])
                left, right = read_arrays(old / "rollout.npz"), read_arrays(new / "rollout.npz")
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key])
                np.testing.assert_array_equal(read_arrays(old / "updates.npz")["records"],
                                              read_arrays(new / "updates.npz")["records"][:, :6])

    def test_each_stability_arm_changes_one_field(self):
        def differences(left, right):
            return {key for key, value in asdict(left).items() if value != asdict(right)[key]}

        self.assertEqual(differences(trial.HEAD_PLAN, trial.COMBO_PLAN), {"split"})
        for base in (trial.HEAD_PLAN, trial.COMBO_PLAN):
            for change in trial.CHANGES.values():
                self.assertEqual(differences(base, replace(base, **change)), set(change))
        self.assertAlmostEqual(trial.lr_factor(0, 6000, .2), 1.)
        self.assertAlmostEqual(trial.lr_factor(5999, 6000, .2), .2)

    def test_larger_rollout_keeps_adam_budget_and_true_terminals(self):
        plan = replace(trial.COMBO_PLAN, rollout_steps=16)
        with TemporaryDirectory(dir="/tmp") as tmp:
            folder = Path(tmp) / "bigger"
            row = trial.fit("larger", plan, self.pair, self.signals, self.labels, self.track, self.val, folder)
            records = read_arrays(folder / "updates.npz")["records"]
            self.assertEqual((row["ppo_updates"], row["adam_updates"]), (16, 96))
            np.testing.assert_array_equal(records[:, 5], np.zeros(16))
            self.assertLess(records[:, 0].max(), 1e-4)

    def test_gradient_threshold_replaces_the_single_existing_call(self):
        plan = replace(trial.HEAD_PLAN, max_grad_norm=.25)
        with TemporaryDirectory(dir="/tmp") as tmp:
            target = Path(tmp) / "clipped"
            real_clip = torch.nn.utils.clip_grad_norm_
            with patch.object(torch.nn.utils, "clip_grad_norm_", wraps=real_clip) as clip:
                trial.fit("reclip", plan, self.pair, self.signals, self.labels, self.track, self.val, target)
            self.assertEqual(clip.call_count, 96)
            self.assertTrue(all(call.args[1] == .25 for call in clip.call_args_list))

    def test_kl_matches_torch_reference_and_backpropagates(self):
        first = Categorical(logits=torch.tensor([[.1, -.3], [.5, .7]]))
        logits = torch.tensor([[.3, -.6], [.9, .3]], requires_grad=True)
        mu = torch.tensor([.1, -.3], requires_grad=True)
        second = Categorical(logits=logits)
        a, b = Normal(torch.tensor([.0, .2]), torch.tensor([.6, 1.1])), Normal(mu, torch.tensor([1., .8]))
        actual = trial.policy_kl(first.logits, a.loc, a.scale, second, b)
        expected = (kl_divergence(first, second) + kl_divergence(a, b)).mean()
        torch.testing.assert_close(actual, expected)
        self.assertTrue(all(float(g.norm()) > 0 for g in torch.autograd.grad(actual, (logits, mu))))

    def test_combo_gate_requires_both_average_and_minimum(self):
        def rows(selected):
            cases = {trial.HEAD: [.6, .7, .65], trial.SPLIT: [.56, .73, .61], trial.COMBO: selected}
            return [{"arm": arm, "seed": seed, "validation": {"reward": value}}
                    for arm, scores in cases.items() for seed, value in zip((42, 43, 44), scores, strict=True)]

        self.assertEqual(trial.combination_gate(rows([.58, .79, .72]))["reference"], trial.HEAD)
        self.assertTrue(trial.combination_gate(rows([.62, .72, .68]))["passed"])


if __name__ == "__main__":
    unittest.main()
