import unittest

import numpy as np

from scripts import benchmark_ticket_routing as routing


class TicketEvaluationTests(unittest.TestCase):
    def test_returns_stop_at_the_end_of_each_ticket_episode(self):
        n = routing.LENGTH
        values = np.linspace(-0.4, 0.6, 2 * n, dtype=np.float32)
        rewards = np.zeros_like(values)
        rewards[n - 1] = 1
        rewards[n] = 2
        np.testing.assert_array_equal(routing.advantages(rewards, values, False), rewards - values)
        actual = routing.advantages(rewards, values, True)
        expected = np.zeros_like(actual)
        for j in reversed(range(len(rewards))):
            expected[j] = rewards[j] - values[j]
            if (j + 1) % n:
                expected[j] += routing.GAMMA * (values[j + 1] + routing.GAE_LAMBDA * expected[j + 1])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        rewards[n:] += 100
        np.testing.assert_array_equal(routing.advantages(rewards, values, True)[:n], actual[:n])

    def test_one_ticket_delay_fails_exactly_at_switches(self):
        paths = np.array([[0, 0, 1, 1, 2], [4, 4, 3, 3, 3]])
        truth = routing.CORRECT_DESK[paths]
        delayed = truth.copy()
        delayed[:, 1:] = truth[:, :-1]
        result = routing.score_choices(paths, delayed)
        self.assertAlmostEqual(result["greedy_hit"], 0.7)
        self.assertEqual(result["switch_hit"], 0)
        self.assertEqual(result["stay_hit"], 1)
        self.assertEqual(result["greedy_perfect_episode"], 0)

    def test_sampled_episode_probability_uses_each_decision(self):
        import torch

        paths = np.array([[0, 1, 2, 3, 4, 4], [4, 3, 2, 1, 0, 0]])
        uniform = torch.zeros(routing.N_TICKETS, len(routing.DESKS))
        scores = routing.assess(uniform, paths)
        self.assertAlmostEqual(scores["expected_sample_reward"], 1 / 5)
        self.assertAlmostEqual(scores["expected_sample_perfect_episode"], (1 / 5) ** 6)
