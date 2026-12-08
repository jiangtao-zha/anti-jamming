import unittest

import torch
from torch.distributions import AffineTransform, Normal, TanhTransform, TransformedDistribution

from scripts.audit_chapter3_synthetic_actions import DEFAULT_FRACTION, log_unit_jacobian, squash_unit
from scripts.train_synthetic_office_ppo import (
    OfficeEpisodes, OfficePolicy, Settings, clipped_policy_loss, evaluate, execute, gae, train,
)


class SyntheticOfficePPOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_conditional_density_and_ppo_ratio_at_both_endpoints(self):
        cases = torch.tensor([0, 1, 0, 1, 1])
        routes = torch.tensor([1, 0, 0, 1, 0])
        latent = torch.tensor([-20., 20., -0.6, 0.7, 1.2], dtype=torch.float64)
        fractions = squash_unit(latent)
        torch.testing.assert_close(fractions[:2], torch.tensor([0., 1.], dtype=torch.float64))

        model = OfficePolicy(joint=True, hidden=4).double()
        with torch.no_grad():
            model.means.bias.copy_(torch.tensor([-0.4, 0.7]))
            model.raw_log_scale.copy_(torch.tensor([0.1, 0.35]))
            old, _ = model.replay(cases, routes, latent)
            old_density = old - log_unit_jacobian(latent)
            categorical, means, _ = model(cases)
            for i in range(2, len(cases)):
                route = routes[i]
                loc = means[i, route]
                scale = (-1.0 + 2.0 * model.raw_log_scale[route].tanh()).exp()
                independent = TransformedDistribution(Normal(loc, scale), [TanhTransform(), AffineTransform(0.5, 0.5)])
                expected = categorical.logits[i, route] + independent.log_prob(fractions[i])
                torch.testing.assert_close(old_density[i], expected)

            model.means.bias.add_(torch.tensor([0.02, -0.05]))
            model.routes.bias.add_(torch.tensor([0.3, -0.1]))
            new, _ = model.replay(cases, routes, latent)
            new_density = new - log_unit_jacobian(latent)
            self.assertTrue(bool((new != old).all()))
            self.assertTrue(bool(torch.isfinite(new_density).all()))
            torch.testing.assert_close(new_density - old_density, new - old, rtol=0, atol=1e-11)

    def test_selected_route_receives_its_continuous_gradient(self):
        model = OfficePolicy(joint=True, hidden=4)
        cases = torch.tensor([0, 1])
        score, _ = model.replay(cases, torch.zeros_like(cases), torch.tensor([0.4, 0.7]))
        score.sum().backward()
        for grad in (model.means.bias.grad, model.raw_log_scale.grad):
            self.assertGreater(abs(float(grad[0])), 0)
            self.assertEqual(float(grad[1]), 0)

    def test_budget_effect_and_valid_range(self):
        too_little = execute(case=1, route=1, fraction=0.5)
        enough = execute(case=1, route=1, fraction=DEFAULT_FRACTION)
        self.assertEqual((too_little.budget, too_little.consumed, too_little.completed), (5.0, 5.0, False))
        self.assertEqual((enough.budget, enough.consumed, enough.completed), (7.0, 7.0, True))
        self.assertGreater(enough.reward, too_little.reward)
        self.assertLess(execute(1, 1, fraction=1.0).reward, enough.reward)
        self.assertFalse(execute(1, 0, fraction=1.0).completed)
        self.assertEqual(execute(0, 0, fraction=0.0).budget, 1.0)
        for invalid in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                execute(0, 0, invalid)
        with self.assertRaises(ValueError):
            execute(0, 0.5, 0.75)

    def test_discrete_policy_replays_only_route_and_always_uses_default(self):
        model = OfficePolicy(joint=False, hidden=4)
        cases = torch.tensor([0, 1])
        for greedy in (False, True):
            pick = model.pick(cases, greedy)
            scores, _ = model.replay(cases, pick.route, torch.full((2,), 1000.0))
            torch.testing.assert_close(scores, pick.log_prob)
            torch.testing.assert_close(pick.fraction, torch.full((2,), DEFAULT_FRACTION))
        self.assertEqual(set(model.monitored_parameters()), {"route"})
        rows = evaluate(model, "fixed_budget_ppo", 0, cases, horizon=2)
        self.assertTrue(all(row["budget"] == 7.0 for row in rows))

    def test_gae_masks_terminal_but_bootstraps_nonterminal_rollout(self):
        env = OfficeEpisodes(seed=7, horizon=2)
        self.assertEqual([env.step(0, 0.75)[1] for _ in range(3)], [False, True, False])
        rewards = torch.tensor([1., 2., 5.])
        values = torch.tensor([0.4, 0.5, 20.0])
        done = torch.tensor([False, True, False])
        expected = torch.tensor([1 + .9 * .5 - .4 + .9 * .8 * (2 - .5), 2 - .5, 5 + .9 * 4 - 20])
        torch.testing.assert_close(gae(rewards, values, done, torch.tensor(4.), .9, .8), expected)

    def test_clipped_loss_matches_ppo_and_handles_large_clipped_ratio(self):
        log_ratio = torch.tensor([-0.6, -0.1, 0.1, 0.6] * 2, requires_grad=True)
        advantages = torch.tensor([1.] * 4 + [-1.] * 4)
        ratios = log_ratio.exp()
        expected = -torch.minimum(ratios * advantages, ratios.clamp(.8, 1.2) * advantages).mean()
        actual = clipped_policy_loss(log_ratio, advantages, .2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, log_ratio)[0],
                                   torch.autograd.grad(expected, log_ratio)[0])
        large = torch.tensor([1000.0, -1000.0], requires_grad=True)
        at_clip = clipped_policy_loss(large, torch.tensor([1.0, -1.0]), .2)
        torch.testing.assert_close(at_clip, torch.tensor(-0.2))
        at_clip.backward()
        torch.testing.assert_close(large.grad, torch.zeros_like(large))

    def test_small_ppo_run_updates_all_joint_heads(self):
        settings = Settings(horizon=6, rollout_steps=16, updates=2, epochs=2, minibatch=8)
        logs = []
        _, checks = train(True, 11, settings, logs.append)
        self.assertEqual({item["adam_updates"] for item in checks.values()}, {8})
        for name in ("route", "mean", "log_scale"):
            self.assertGreater(checks[name]["weight_change_norm"], 0)
            self.assertGreater(max(row[f"{name}_grad"] for row in logs), 0)
        self.assertLessEqual(max(row["initial_ratio_error"] for row in logs), 1e-5)


if __name__ == "__main__":
    unittest.main()
