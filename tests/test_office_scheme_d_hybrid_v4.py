from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v4 as trial
from scripts.agent_workflow import read_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays
from scripts.chapter4 import baseline
from scripts.office_hybrid_optimum import expected_reward, optimum
from scripts.train_synthetic_office_ppo import clipped_policy_loss


class SchemeDOneVariableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trial.setup_torch()
        _, pairs, cls.signals, cls.labels, tracks, test = trial.v2.input_data()
        cls.pair = pairs[0]
        cls.track = {key: data[:16] for key, data in tracks[cls.pair[1]].items()}
        cls.validation = trial.validation_track()
        np.testing.assert_equal(cls.validation["category"].shape, test["category"].shape)
        assert not np.array_equal(cls.validation["category"], test["category"])

    def test_variants_have_v2_weights_and_only_the_intended_setup_change(self):
        v2 = trial.v2
        reference = v2.make_agent("joint-cppo", self.signals, self.labels, self.pair[0])
        for arm in trial.ARMS:
            variant = trial.make_variant(arm, v2.make_agent, "joint-cppo", self.signals, self.labels, self.pair[0])
            self.assertEqual(baseline.fingerprint(variant), baseline.fingerprint(reference))
            groups = variant.optimizer.state_dict()["param_groups"]
            expected = reference.optimizer.state_dict()["param_groups"]
            if arm == "head-lr":
                expected[-1]["lr"] = trial.HEAD_LR
            self.assertEqual(groups, expected)
            self.assertEqual(variant.feature_extractor.training, arm != "freeze-bn")
            self.assertTrue(all(p.requires_grad for p in variant.feature_extractor.parameters()))

    def test_instrumented_v2_replays_the_original_loop_bit_for_bit(self):
        with TemporaryDirectory(dir="/tmp") as p:
            archived, instrumented = Path(p) / "v2", Path(p) / "same"
            inputs = self.pair, self.signals, self.labels, self.track, self.validation
            expected = trial.v2.fit("joint-cppo", *inputs, archived, print)
            actual = trial.fit_variant(trial.BASELINE, *inputs, instrumented)
            self.assertEqual(actual["validation"], expected["heldout"])
            for name in ("rollout.npz", "updates.npz"):
                left, right = (read_arrays(folder / name) for folder in (archived, instrumented))
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key])
            self.assertEqual(read_json(instrumented / "summary.json")["final_weight_sha256"],
                             expected["final_weight_sha256"])

    def test_all_four_arms_execute_with_v2_cadence(self):
        with TemporaryDirectory(dir="/tmp") as part:
            for arm in trial.ARMS:
                folder = Path(part) / arm
                trial.fit_variant(arm, self.pair, self.signals, self.labels, self.track, self.validation, folder)
                logged = read_arrays(folder / "updates.npz")["records"]
                self.assertEqual(logged.shape, (32, 6))
                self.assertEqual(logged[-1, 4], 96)
                self.assertLess(logged[:, 0].max(), 1e-4)
                self.assertTrue((logged[:, 1:4].max(axis=0) > 0).all())
                state = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
                counters = [value.item() for key, value in state["feature_extractor"].items()
                            if key.endswith("num_batches_tracked")]
                self.assertEqual(set(counters), {0} if arm == "freeze-bn" else {128})

    def test_decay_changes_scale_without_changing_mean_or_initial_scale(self):
        agent = trial.v2.make_agent("joint-cppo", self.signals, self.labels, self.pair[0])
        dist = trial.v2.distributions(agent, torch.from_numpy(self.signals), torch.from_numpy(self.labels))
        self.assertIs(trial.scale_distribution(dist, trial.scale_factor(0)), dist)
        end = trial.scale_factor(trial.v2.EPISODES * trial.LENGTH)
        routes, gaussian, value = trial.scale_distribution(dist, end)
        torch.testing.assert_close(value, dist[2])
        torch.testing.assert_close(routes.probs, dist[0].probs)
        torch.testing.assert_close(gaussian.loc, dist[1].loc)
        torch.testing.assert_close(gaussian.scale, dist[1].scale * .25)

    def test_split_gradient_matches_joint_when_both_ratios_equal_one(self):
        x = torch.zeros(4, requires_grad=True)
        y = torch.zeros(4, requires_grad=True)
        adv = torch.tensor([1., -1., 2., -2.])
        joint = clipped_policy_loss(x + y, adv, .2)
        split = trial.split_actor_loss(x, y, adv, .2)
        for left, right in zip(torch.autograd.grad(joint, (x, y)), torch.autograd.grad(split, (x, y)), strict=True):
            torch.testing.assert_close(left, right)
        route = torch.tensor([.5, .5])
        budget = -route
        self.assertNotEqual(clipped_policy_loss(route + budget, adv[:2], .2),
                            trial.split_actor_loss(route, budget, adv[:2], .2))

    def test_theory_matches_dense_grid_and_original_scoring(self):
        q = (np.arange(65536) + .5) / 65536
        for category, row in enumerate(optimum()):
            desk = row["desk"]
            lo, hi = env.BUDGET_WINDOWS[desk]
            budget = row["optimum_minutes"]
            self.assertGreaterEqual(row["optimum_reward"], expected_reward(category, desk, np.linspace(lo, hi, 10001)).max())
            rewards = env.process(category, env.service_quantile(category, q), desk, (budget-lo)/(hi-lo)).reward
            self.assertAlmostEqual(row["optimum_reward"], float(rewards.mean()), delta=1e-5)


if __name__ == "__main__":
    unittest.main()
