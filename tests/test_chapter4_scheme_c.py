"""Small deterministic regressions for the Scheme C GRU and analytic comparison."""

import itertools
import unittest

import numpy as np
import torch

from scripts.chapter4 import scheme_c as study
from scripts.chapter4.missing import TicketGRU, history, observe
from scripts.chapter4.verify_scheme_c import verify_masks


class SchemeCTest(unittest.TestCase):
    def test_archive_split_and_exact_burst_quota(self):
        _, _, archive, keep, earlier = study.archive_inputs()
        self.assertEqual(len(archive), 192)
        self.assertEqual(int(keep.sum()), 191)
        arrays, _ = study.dataset(study.PROFILES["smoke"], archive, keep, earlier)
        verify_masks(arrays["test_mask"])
        corrupted = arrays["test_mask"].copy()
        corrupted[1, 0, 0] ^= True
        with self.assertRaisesRegex(ValueError, "quota"):
            verify_masks(corrupted)
        seen = earlier | {row.tobytes() for row in archive}
        for split in ("train", "validation"):
            tracks = arrays[f"{study.run.SEEDS[0]}_{split}_category"]
            keys = {row.tobytes() for row in tracks}
            self.assertEqual(len(keys), len(tracks))
            self.assertTrue(keys.isdisjoint(seen))
            seen.update(keys)

    def test_analytic_filter_matches_short_path_enumeration(self):
        # At step 3, categories were visible at steps 0 and 2.
        past = np.full((1, study.WINDOW), -1)
        past[0, -3] = 2
        past[0, -1] = 2
        rates = (1 / 6, 1 / 4, 5 / 12)
        expected = np.zeros(5)
        for middle, current in itertools.product(range(5), repeat=2):
            mass, category, age = 0.2, 2, 1
            for observed in (middle, 2, current):
                hazard = rates[age - 1]
                mass *= 1 - hazard if observed == category else hazard / 4
                age = min(age + 1, 3) if observed == category else 1
                category = observed
            expected[current] += mass
        actual = study.markov_posterior(past, np.array([3]))[0]
        np.testing.assert_allclose(actual, expected / expected.sum(), atol=1e-14, rtol=0)

    def test_known_duration_changes_analytic_confidence(self):
        past = np.full((2, study.WINDOW), -1)
        past[:, -3:] = [[1, 1, 2], [2, 2, 2]]
        steps = np.repeat(study.WINDOW, 2)
        posterior = study.markov_posterior(past, steps)
        np.testing.assert_allclose(posterior[:, 2], [5 / 6, 7 / 12])
        self.assertEqual(posterior.argmax(axis=1).tolist(), [2, 2])
        last_only = study.markov_posterior(past, steps, last_only=True)
        np.testing.assert_allclose(last_only[0], last_only[1])

    def test_hidden_truth_future_and_previous_episode_cannot_change_a_query(self):
        features = np.arange(2 * 16 * 4, dtype=np.float32).reshape(2, 16, 4)
        mask = np.zeros((2, 16), dtype=bool)
        mask[1, 6:9] = True
        altered = features.copy()
        altered[0] += 130
        altered[1, 6:] -= 750
        query = (np.array([1]), np.array([7]))
        x, available = history(observe(features, mask), study.WINDOW, *query)
        other, available_other = history(observe(altered, mask), study.WINDOW, *query)
        torch.testing.assert_close(x, other, atol=0, rtol=0)
        model = TicketGRU(4, study.VARIANTS[0]).eval()
        torch.testing.assert_close(model(x, available), model(other, available_other), atol=0, rtol=0)
        categories = (features[..., 0] % 5).astype(int)
        modified = categories.copy()
        modified[0] = (modified[0] + 2) % 5
        modified[1, 6:] = (modified[1, 6:] + 1) % 5
        before, after = [study.visible_history(np.where(mask, -1, cs), *query) for cs in (categories, modified)]
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(study.markov_posterior(before, query[1]),
                                      study.markov_posterior(after, query[1]))

    def test_empty_history_uses_episode_prior(self):
        past = np.full((3, study.WINDOW), -1)
        np.testing.assert_allclose(study.markov_posterior(past, np.array([0, 1, 10])),
                                   np.full((3, 5), 0.2), atol=1e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
