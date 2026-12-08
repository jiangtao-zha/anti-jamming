import unittest

import numpy as np
import torch
from torch.distributions import AffineTransform, Normal, TanhTransform, TransformedDistribution

from scripts import office_hybrid_resources as resources
from scripts.audit_chapter3_synthetic_actions import log_unit_jacobian, squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, TICKETS
from scripts.office_scheme_d_hybrid_v2 import (
    ARCHIVE_FACTORY, POLICIES, distributions, fit, input_data, make_agent, policy_moments, score,
)


class OfficeHybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.signals, cls.labels = ARCHIVE_FACTORY.observation_prototypes()

    def test_original_tracks_and_sealed_holdout(self):
        meta, pairs, _, _, tracks, test = input_data()
        self.assertEqual(pairs, [(42, 1701), (43, 1702), (44, 1703)])
        self.assertEqual(meta["environment"]["flow"], "D")
        self.assertEqual(test["category"].shape, (191, 16))
        self.assertEqual(int(test["switched"].sum()), 773)
        self.assertEqual({track["category"].shape for track in tracks.values()}, {(3000, 16)})
        for track in [*tracks.values(), test]:
            low, _, high = np.moveaxis(resources.SERVICE_MINUTES[track["category"]], -1, 0)
            self.assertTrue(np.all((track["required"] >= low) & (track["required"] <= high)))

    def test_all_correct_routes_respond_to_budget(self):
        case = np.arange(len(TICKETS))
        required = resources.service_quantile(case, .5)
        desk = CORRECT_DESK[case]
        too_little = resources.process(case, required, desk, 0.0)
        enough = resources.process(case, required, desk, 1.0)
        wrong = resources.process(case, required, (desk + 1) % len(TICKETS), 1.0)
        self.assertTrue((too_little.used < enough.used).all())
        self.assertFalse(too_little.complete.any())
        self.assertTrue(enough.complete.all())
        self.assertTrue((enough.reward > too_little.reward).all())
        self.assertFalse(wrong.complete.any())
        self.assertTrue((wrong.used == 0).all())
        fixed = resources.process(case, required, desk, resources.DEFAULT_FRACTIONS[desk])
        np.testing.assert_allclose(fixed.budget, resources.DEFAULT_MINUTES[desk], atol=1e-12)
        np.testing.assert_allclose(fixed.budget, resources.service_quantile(case, .8), atol=1e-12)
        for invalid in (-1e-6, 1.001, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                resources.process(0, 7, 1, invalid)
        with self.assertRaises(ValueError):
            resources.process(0, 7, .5, .5)

    def test_fixed_policies_use_department_default_instead_of_continuous_head(self):
        for name in ("discrete-cppo", "standard-ppo"):
            agent = make_agent(name, self.signals, self.labels, 42)
            desk, fraction, scale = policy_moments(agent, self.signals, self.labels)
            self.assertIsNone(scale)
            self.assertEqual(agent.actor.num_continuous, 0)
            np.testing.assert_array_equal(fraction, resources.DEFAULT_FRACTIONS[desk])

    def test_joint_density_in_department_minutes_and_boundary_ratio(self):
        agent = make_agent("joint-cppo", self.signals, self.labels, 42)
        agent.feature_extractor.eval()
        x, y = torch.from_numpy(self.signals), torch.from_numpy(self.labels)
        chosen = torch.from_numpy(CORRECT_DESK)
        latent = torch.tensor([-20.0, 20.0, -.8, .5, 1.1], dtype=torch.float64)
        fraction = squash_unit(latent)
        self.assertEqual(fraction[:2].tolist(), [0.0, 1.0])
        window = torch.tensor(resources.BUDGET_WINDOWS)
        low = window[chosen, 0]
        span = window[chosen, 1] - low
        with torch.no_grad():
            route, normal, _ = distributions(agent, x, y)
            old = score(route, normal, chosen, latent)
            for i in range(2, len(chosen)):
                oracle = TransformedDistribution(
                    Normal(normal.loc[i].double(), normal.scale[i].double()),
                    [TanhTransform(), AffineTransform(low[i] + .5 * span[i], .5 * span[i])],
                )
                wanted = route.log_prob(chosen)[i] + oracle.log_prob(low[i] + span[i] * fraction[i])
                actual = old[i] - log_unit_jacobian(latent[i]) - span[i].log()
                torch.testing.assert_close(actual, wanted, atol=1e-7, rtol=1e-7)
            agent.actor.continuous_mean_head.bias.add_(.05)
            agent.actor.discrete_head.bias[0].add_(.15)
            route, normal, _ = distributions(agent, x, y)
            new = score(route, normal, chosen, latent)
            correction = log_unit_jacobian(latent) + span.log()
            self.assertTrue(torch.isfinite(old - correction).all())
            self.assertTrue(torch.isfinite(new - correction).all())
            torch.testing.assert_close((new - correction) - (old - correction), new - old, atol=1e-10, rtol=0)

    def test_training_reaches_both_original_continuous_heads(self):
        _, pairs, _, _, tracks, _ = input_data()
        seed = pairs[0][1]
        train = {name: values[:12] for name, values in tracks[seed].items()}
        validation = {name: values[12:40] for name, values in tracks[seed].items()}
        for method in POLICIES:
            row = fit(method, pairs[0], self.signals, self.labels, train, validation)
            self.assertEqual((row["nonterminal_rollouts"], row["ppo_updates"], row["adam_updates"]), (12, 24, 72))
            self.assertLess(row["max_initial_ratio_error"], 1e-4)
            if method == "joint-cppo":
                self.assertEqual(set(row["continuous_weight_change_norm"]), {
                    "continuous_mean_head", "continuous_log_std_head",
                })
                self.assertGreater(row["max_head_gradients"]["mean"], 0)
                self.assertGreater(row["max_head_gradients"]["scale"], 0)
            else:
                self.assertEqual(row["heldout"]["budget_only_gain"], 0)


if __name__ == "__main__":
    unittest.main()
