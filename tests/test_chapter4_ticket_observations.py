import unittest

import numpy as np
import torch

from scripts.chapter4.missing import (
    VARIANTS, Scenario, TicketGRU, complete_with_gru, history, last_observed, observe, sample_missing,
)
from scripts.chapter4.run import PROFILES, SCENARIOS, SPLITS, build_banks


class OutageTests(unittest.TestCase):
    def test_all_quotas_and_burst_lengths_are_exact_and_reproducible(self):
        for shape in ((10, 16), (160, 16)):
            for scenario in SCENARIOS:
                with self.subTest(shape=shape, scenario=scenario):
                    a = sample_missing(shape, scenario, np.random.default_rng(131))
                    b = sample_missing(shape, scenario, np.random.default_rng(131))
                    np.testing.assert_array_equal(a, b)
                    self.assertEqual(int(a.sum()), round(a.size * scenario.rate))
                    if scenario.mode == "burst":
                        for episode in a:
                            edges = np.diff(np.r_[False, episode, False].astype(np.int8))
                            run_lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
                            self.assertTrue(np.all(run_lengths == scenario.block))

    def test_infeasible_quota_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_missing((1, 16), Scenario("burst", 0.25, 8), np.random.default_rng(8))

    def test_episode_split_is_disjoint_and_repeated_generation_is_exact(self):
        first, masks, _ = build_banks(PROFILES["smoke"], 0, set())
        second, after, _ = build_banks(PROFILES["smoke"], 0, set())
        seen = set()
        for name in SPLITS:
            np.testing.assert_array_equal(first[name], second[name])
            np.testing.assert_array_equal(masks[name], after[name])
            for row in first[name]:
                identity = tuple(row)
                self.assertNotIn(identity, seen)
                seen.add(identity)


class CausalityTests(unittest.TestCase):
    def setUp(self):
        self.features = np.arange(48, dtype=np.float32).reshape(2, 8, 3) + 1
        self.outage = np.array([[False, False, True, True, True, False, False, False],
                                [True, True, False, True, False, False, False, False]])

    def test_hidden_targets_future_and_other_episodes_cannot_affect_history(self):
        baseline = observe(self.features, self.outage)
        edited = self.features.copy()
        edited[self.outage] = 9999
        edited[0, 5:] = -8888
        edited[1] = 7777
        changed = observe(edited, self.outage)
        query = (4, np.array([0]), np.array([4]))
        features, available = history(baseline, *query)
        altered, after = history(changed, *query)
        torch.testing.assert_close(features, altered, rtol=0, atol=0)
        torch.testing.assert_close(available, after)
        self.assertTrue(available.item())
        self.assertEqual(0.0, features[0, -1, :-1].sum().item())
        self.assertAlmostEqual(3 / 5, features[0, -1, -1].item())

    def test_first_frame_short_history_and_episode_reset(self):
        visible = observe(self.features, self.outage)
        last = last_observed(visible)
        np.testing.assert_array_equal(last[1, :2], 0)
        np.testing.assert_array_equal(last[0, 4], self.features[0, 1])
        e, t = np.array([1, 1, 0]), np.array([0, 1, 4])
        for window, expected in [(2, [False, False, False]), (4, [False, False, True])]:
            _, present = history(visible, window, e, t)
            self.assertEqual(expected, present.tolist())

    def test_gru_does_not_alter_visible_features_and_zeros_unavailable_history(self):
        variant = next(v for v in VARIANTS if v.key == "mask_gru")
        model = TicketGRU(3, variant).eval()
        visible = observe(self.features, self.outage)
        filled = complete_with_gru(visible, model, variant.window)
        np.testing.assert_array_equal(filled[~self.outage], self.features[~self.outage])
        np.testing.assert_array_equal(filled[1, :2], 0)
        clear = observe(self.features, np.zeros_like(self.outage))
        np.testing.assert_array_equal(complete_with_gru(clear, model, variant.window), self.features)


if __name__ == "__main__":
    unittest.main()
