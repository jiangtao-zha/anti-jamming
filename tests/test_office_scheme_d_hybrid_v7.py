"""Regression checks for the fixed-prior evaluation protocol."""

import unittest

import numpy as np

from scripts.agent_workflow import WorkflowError
from scripts import office_hybrid_resources as env
from scripts import office_scheme_d_hybrid_v7 as v7


class BiasProtocolTest(unittest.TestCase):
    def test_uniform_physical_minutes_and_unmodified_a(self):
        budgets, fractions = v7.priors()
        expected = np.array([1., .95, 1.05, .90, 1.10])[:, None] * env.DEFAULT_MINUTES
        np.testing.assert_array_equal(budgets, expected)
        np.testing.assert_array_equal(fractions[0], env.DEFAULT_FRACTIONS)
        self.assertTrue(np.all((0 <= fractions) & (fractions <= 1)))

    def test_reject_invalid_bias_and_budget_without_clipping(self):
        with self.assertRaisesRegex(WorkflowError, "exceeds"):
            v7.priors((("F", 11),))
        with self.assertRaisesRegex(WorkflowError, "legal range"):
            v7.priors((("F", 0),), env.BUDGET_WINDOWS[:, 1] + 1)

    def test_fixed_routes_and_exact_paired_decomposition(self):
        track = {"category": np.array([0, 1]), "required": np.array([11., 6.])}
        correct = np.array([1, 4])
        other = np.array([1, 2])
        _, units = v7.priors()
        original = v7.score(track, correct, units[0, correct])
        raised = v7.score(track, correct, units[-1, correct])
        np.testing.assert_array_equal(raised.routed, original.routed)
        self.assertTrue(np.all(raised.complete >= original.complete))
        joint = v7.score(track, other, units[-1, other])
        same_route = v7.score(track, other, units[0, other])
        budget, route = v7.paired_delta(joint, original, same_route)
        np.testing.assert_allclose(budget + route, joint.reward - original.reward)

    def test_reproducible_bank_with_all_markov_states(self):
        first, second = v7.test_track(), v7.test_track()
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(first["category"].shape, (1024, 16))
        self.assertEqual(len(np.unique(first["markov_state"])), 15)


if __name__ == "__main__":
    unittest.main()
