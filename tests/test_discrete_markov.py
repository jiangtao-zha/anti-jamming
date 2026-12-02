from dataclasses import replace
import unittest

import numpy as np

from rl_framework.discrete_markov import (
    CATEGORY_COUNT, LAST_CATEGORY, LEVEL_COUNT, MODE_COUNT, DiscreteMarkovEnv,
)


class DiscreteMarkovTests(unittest.TestCase):
    def test_default_joint_chain_is_reachable_and_uniform_at_stationarity(self):
        env = DiscreteMarkovEnv()
        for matrix in (env.category_matrix, env.level_matrix):
            self.assertTrue((matrix >= 0).all())
            np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=0, atol=1e-12)
            self.assertTrue((matrix.diagonal() > 0).all())
        joint = np.kron(env.category_matrix, env.level_matrix)
        self.assertTrue((np.linalg.matrix_power(joint, LEVEL_COUNT - 1) > 0).all())
        uniform = np.full(len(joint), 1.0 / len(joint))
        np.testing.assert_allclose(uniform @ joint, uniform, rtol=0, atol=1e-12)

    def test_validation_rejects_invalid_probabilities_and_nonadjacent_levels(self):
        env = DiscreteMarkovEnv()
        wrong_sum = env.category_matrix.copy()
        wrong_sum[0, 0] = 0.5
        negative = env.category_matrix.copy()
        negative[0, :2] = (1.0, -0.16)
        nonadjacent = env.level_matrix.copy()
        nonadjacent[0] = (0.9, 0.0, 0.0, 0.1)
        for config in (
            {'category_matrix': np.eye(5)}, {'category_matrix': wrong_sum}, {'category_matrix': negative},
            {'last_category_variants': (float('nan'), 0.5)}, {'last_category_variants': (0.0, 0.0)},
            {'level_matrix': nonadjacent}, {'episode_length': 0},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                DiscreteMarkovEnv(**config)

    def test_seeds_reproduce_exogenous_paths_independently_of_actions(self):
        left, right = DiscreteMarkovEnv(), DiscreteMarkovEnv()
        initial = left.reset(seed=99)
        self.assertEqual(initial, right.reset(seed=99))
        for step in range(1, left.episode_length + 1):
            a, done_a = left.step(0)
            b, done_b = right.step(MODE_COUNT - 1)
            self.assertEqual(b.mode, MODE_COUNT - 1)
            self.assertEqual(a, replace(b, mode=0))
            self.assertEqual(done_a, step == left.episode_length)
            self.assertEqual(done_a, done_b)
        with self.assertRaises(RuntimeError):
            left.step(0)
        self.assertEqual(left.reset(seed=99), initial)

    def test_custom_configuration_and_variant_persistence(self):
        to_last = np.zeros((CATEGORY_COUNT, CATEGORY_COUNT))
        to_last[:, LAST_CATEGORY] = 1
        env = DiscreteMarkovEnv(category_matrix=to_last, level_matrix=np.eye(LEVEL_COUNT),
                                last_category_variants=(0.0, 1.0), episode_length=3)
        initial = env.reset(seed=13)
        with self.assertRaises(ValueError):
            env.step(MODE_COUNT)
        self.assertEqual(env.steps, 0)
        for step in range(1, 4):
            state, done = env.step(step)
            self.assertEqual((state.category, state.level, state.variant, state.mode),
                             (LAST_CATEGORY, initial.level, 1, step))
            self.assertEqual(done, step == 3)

    def test_realized_transition_frequencies_and_variant_coverage(self):
        env = DiscreteMarkovEnv(seed=601)
        counts = np.zeros((CATEGORY_COUNT, LEVEL_COUNT, CATEGORY_COUNT, LEVEL_COUNT), dtype=np.int64)
        entries = np.zeros(2, dtype=np.int64)
        visited = set()
        for _ in range(4_000):
            current = env.reset()
            for step in range(env.episode_length):
                following, done = env.step(step % MODE_COUNT)
                counts[current.category, current.level, following.category, following.level] += 1
                if following.category == LAST_CATEGORY:
                    if current.category == LAST_CATEGORY:
                        self.assertEqual(current.variant, following.variant)
                    else:
                        entries[following.variant] += 1
                visited.add((following.category, following.level, following.variant))
                self.assertEqual(done, step == env.episode_length - 1)
                current = following

        expected_states = {(category, level, variant)
                           for category in range(CATEGORY_COUNT) for level in range(LEVEL_COUNT)
                           for variant in range(2 if category == LAST_CATEGORY else 1)}
        self.assertEqual(visited, expected_states)
        joint = np.kron(env.category_matrix, env.level_matrix)
        audits = (
            ('class', counts.sum(axis=(1, 3)), env.category_matrix),
            ('level', counts.sum(axis=(0, 2)), env.level_matrix),
            ('joint', counts.reshape(joint.shape), joint),
            ('variant entry', entries[None, :], env.variant_probabilities[None, :]),
        )
        for name, observations, expected in audits:
            with self.subTest(matrix=name):
                trials = observations.sum(axis=1, keepdims=True)
                self.assertTrue((trials > 0).all())
                self.assertFalse(observations[expected == 0].any())
                deviation = np.abs(observations / trials - expected)
                tolerance = 6 * np.sqrt(expected * (1 - expected) / trials) + 2 / trials
                self.assertTrue((deviation <= tolerance).all())
                print(f'{name}: {int(trials.sum())} draws, max absolute frequency error {deviation.max():.6f}')
