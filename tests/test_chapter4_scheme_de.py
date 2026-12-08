"""Independent probability and causal forecasting checks for the office D/E experiment."""

import unittest

import numpy as np

from scripts.chapter4 import office_dynamics_de as dynamics, scheme_c as study, scheme_de


class SchemeDETests(unittest.TestCase):
    def test_transition_rows_against_given_probabilities(self):
        for name in ("D", "E"):
            model = dynamics.kernel(name)
            for row, (category, phase) in enumerate(model.states):
                expected = np.zeros(len(model.states))
                index = {tuple(state): i for i, state in enumerate(model.states)}
                if name == "D":
                    hazard = 0.65241 if phase == 3 else 0.05
                    expected[index[category, min(phase + 1, 3)]] = 1 - hazard
                    for offset in range(1, 5):
                        expected[index[(category + offset) % 5, 1]] = hazard * (0.90 if offset == 1 else 0.10 / 3)
                elif phase:
                    expected[index[category, 0]] = 0.20
                    expected[index[(category + phase) % 5, phase]] = 0.80
                else:
                    expected[index[category, 0]] = 0.9143
                    expected[index[(category - 1) % 5, -1]] = 0.0857 / 2
                    expected[index[(category + 1) % 5, 1]] = 0.0857 / 2
                np.testing.assert_allclose(model.matrix[row], expected, atol=1e-14, rtol=0)

    def test_exact_history_gain_matches_independent_calculations(self):
        d = 1 / (1 + 0.95 + 0.95**2 / 0.65241)
        e = 0.0857 / (0.0857 + 0.20)
        expected = {"C": (0.30, 0), "D": (d, d * 0.95**2 / 0.65241 * (0.65241 * 0.9 - (1 - 0.65241))),
                    "E": (e, e * (0.80 - 0.20))}
        for name, (switch, gain) in expected.items():
            model = dynamics.kernel(name)
            proof = dynamics.check_kernel(model)
            first = dynamics.history_joint(model, 1)
            third = dynamics.history_joint(model, 3)
            np.testing.assert_allclose(proof["stationary_category_share"], np.full(5, 0.2), atol=1e-14, rtol=0)
            self.assertAlmostEqual(proof["stationary_switch_rate"], switch)
            self.assertAlmostEqual(first.max(axis=1).sum(), 1 - switch)
            self.assertAlmostEqual(third.max(axis=1).sum() - first.max(axis=1).sum(), gain)

    def test_causal_filter_recognizes_duration_and_direction(self):
        for name, history, q_stay, q_next in (("D", [2, 2, 2], 0.34759, 0.587169),
                                             ("E", [1, 2], 0.20, 0.80)):
            model = dynamics.kernel(name)
            np.testing.assert_array_equal(model.category, study.STATE_CATEGORY)
            past = np.full((1, study.WINDOW), -1)
            past[0, -len(history):] = history
            _, clock = past.shape
            q = study.markov_posterior(past, np.array([clock]), transition=model.matrix,
                                       clock_prior=model.clock_prior(16))[0]
            np.testing.assert_allclose([q[2], q[3]], [q_stay, q_next], atol=1e-14, rtol=0)

    def test_reset_data_match_masks_and_keep_naturally_equal_paths(self):
        profile = study.PROFILES["smoke"]
        d, _ = scheme_de.dataset(dynamics.kernel("D"), profile)
        e, keys = scheme_de.dataset(dynamics.kernel("E"), profile)
        np.testing.assert_array_equal(d["test_mask"], e["test_mask"])
        self.assertFalse(np.array_equal(d["test_category"], e["test_category"]))
        self.assertTrue((d["test_state"][:, 0] % 3 == 0).all())
        self.assertTrue((e["test_state"][:, 0] % 3 == 1).all())
        self.assertLess(len({row.tobytes() for row in e["test_category"]}), len(e["test_category"]))
        seed = str(study.run.SEEDS[0])
        entropies = [tuple(group["path_entropy"]) for group in (keys["test"], *keys[seed].values())]
        self.assertEqual(len(set(entropies)), 3)

    def test_history_depths_use_the_same_scoring_steps(self):
        paths = np.array([[0, 0, 1, 2, 3, 4], [4, 2, 2, 2, 1, 4]])
        for depth in (1, 2, 3):
            keys, target = dynamics.empirical_contexts(paths, depth)
            self.assertEqual(len(keys), 6)
            np.testing.assert_array_equal(target, [2, 3, 4, 2, 1, 4])


if __name__ == "__main__":
    unittest.main()
