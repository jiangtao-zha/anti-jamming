"""Causal residual compensation on synthetic office-ticket feature queries."""

import unittest

import numpy as np
import torch
from torch import nn

from scripts.chapter4 import baseline, gru_adaptation as study
from scripts.chapter4.missing import TicketGRU, history, last_observed, observe


class ResidualGRUTest(unittest.TestCase):
    def setUp(self):
        # Position four deliberately holds a genuine, visible zero feature.
        self.features = np.arange(2 * 9 * 3, dtype=np.float32).reshape(2, 9, 3)
        self.features[0, 4] = 0
        self.episode = np.array([0])
        self.step = np.array([6])
        torch.manual_seed(2718)
        self.model = study.ResidualTicketGRU(3, study.VARIANT).eval()

    def predict(self, visible):
        inputs, available = history(visible, study.WINDOW, self.episode, self.step)
        captured = []

        def capture(_model, arguments):
            captured.append(arguments[0].detach().clone())

        with torch.no_grad():
            handle = self.model.sequence.register_forward_pre_hook(capture)
            try:
                prediction = self.model(inputs, available)
            finally:
                handle.remove()
        return inputs, captured[0], self.model.anchor(inputs), prediction

    def test_outside_window_missing_truth_future_and_other_episode_do_not_leak(self):
        missing = np.ones(self.features.shape[:2], dtype=bool)
        missing[0, [0, 1, 4, 7]] = False
        left = observe(self.features, missing)
        corrupted = self.features.copy()
        corrupted[0, [0, 1, 3, 5, 6, 7]] += 123
        corrupted[1] += 456
        missing[0, 1] = True
        missing[1] = False
        right = observe(corrupted, missing)
        x, learned, anchor, predicted = self.predict(left)
        y, learned_again, anchor_again, predicted_again = self.predict(right)
        np.testing.assert_allclose(x[0, :, -1], [0.2, 0.4, 0, 0.2, 0.4], atol=1e-7)
        np.testing.assert_allclose(y[0, :, -1], [0.4, 0.6, 0, 0.2, 0.4], atol=1e-7)
        torch.testing.assert_close(x[..., -2], y[..., -2], rtol=0, atol=0)
        torch.testing.assert_close(x[0, :, -2], torch.tensor([0., 0., 1., 0., 0.]), rtol=0, atol=0)
        torch.testing.assert_close(anchor, torch.zeros_like(anchor), rtol=0, atol=0)
        for first, second in ((learned, learned_again), (anchor, anchor_again), (predicted, predicted_again)):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(learned[..., -2:], torch.zeros_like(learned[..., -2:]), rtol=0, atol=0)

        actor = nn.Linear(8, 5).eval().requires_grad_(False)
        categories = baseline.category_codes(np.array([-1]))
        p = actor(torch.cat((predicted, categories), dim=-1)).softmax(dim=-1)
        q = actor(torch.cat((predicted_again, categories), dim=-1)).softmax(dim=-1)
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(p.argmax(dim=-1), q.argmax(dim=-1), rtol=0, atol=0)

    def test_anchor_respects_observation_flags_and_takes_latest_valid_position(self):
        missing = np.ones(self.features.shape[:2], dtype=bool)
        missing[0, [2, 4]] = False
        _, _, anchor, predicted = self.predict(observe(self.features, missing))
        torch.testing.assert_close(anchor, torch.zeros_like(anchor), rtol=0, atol=0)
        self.assertTrue(torch.count_nonzero(predicted), "The valid zero frame still permits a GRU prediction")
        missing[0, 4] = True
        _, _, anchor, _ = self.predict(observe(self.features, missing))
        torch.testing.assert_close(anchor, torch.from_numpy(self.features[0, 2:3]), rtol=0, atol=0)

    def test_locf_uses_whole_episode_where_residual_window_is_empty(self):
        missing = np.ones(self.features.shape[:2], dtype=bool)
        missing[0, [0, 1, 7]] = False
        missing[1] = False
        self.features[0, 0] += 10
        before = observe(self.features, missing)
        missing[0, 1] = True
        changed = self.features.copy()
        changed[0, 7] += 100
        changed[1] += 1000
        after = observe(changed, missing)
        for source, latest in ((before, 1), (after, 0)):
            _, _, anchor, predicted = self.predict(source)
            torch.testing.assert_close(anchor, torch.zeros_like(anchor), rtol=0, atol=0)
            torch.testing.assert_close(predicted, torch.zeros_like(predicted), rtol=0, atol=0)
            np.testing.assert_array_equal(last_observed(source)[0, 6], self.features[0, latest])
        missing[0, 0] = True
        first = observe(changed, missing)
        np.testing.assert_array_equal(last_observed(first)[0, 0], 0)

    def test_parameter_count_matches_archived_gru(self):
        residual = study.ResidualTicketGRU(256, study.VARIANT)
        ordinary = TicketGRU(256, study.reference.ORIGINAL)
        self.assertEqual(sum(p.numel() for p in residual.parameters()), 36480)
        self.assertEqual(sum(p.numel() for p in ordinary.parameters()), 36480)


if __name__ == "__main__":
    unittest.main()
