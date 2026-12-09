from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v3 as trial
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import LENGTH
from scripts.office_hybrid_optimum import expected_reward, marginal_reward, optimum


class OfficeHybridOptimizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_optimum_matches_formula_grid_and_independent_service_scoring(self):
        quantiles = (np.arange(65536) + .5) / 65536
        for i, row in enumerate(optimum()):
            desk = row["desk"]
            low, high = env.BUDGET_WINDOWS[desk]
            grid = np.linspace(low, high, 10001)
            actual = float(row["optimum_reward"])
            self.assertGreater(row["headroom"], 0.04)
            self.assertGreaterEqual(actual, expected_reward(i, desk, grid).max())
            self.assertAlmostEqual(float(marginal_reward(i, row["optimum_minutes"])), 0.0, places=12)
            for name in ("default", "optimum"):
                need = env.service_quantile(i, quantiles)
                normalized = (row[f"{name}_minutes"] - low) / (high - low)
                empirical = env.process(i, need, desk, normalized).reward.mean()
                self.assertAlmostEqual(row[f"{name}_reward"], float(empirical), delta=1e-5)

    def test_exploration_and_budget_head_initial_defaults(self):
        signals, labels = trial.v2.ARCHIVE_FACTORY.observation_prototypes()
        for candidate in trial.CANDIDATES:
            joint = trial.JointPolicy(candidate, signals, labels, 42)
            _, means, _ = joint.forward(torch.from_numpy(signals), torch.from_numpy(labels))
            for row in squash_unit(means).detach().numpy():
                np.testing.assert_allclose(row, env.DEFAULT_FRACTIONS, rtol=0, atol=6e-8)
        self.assertEqual(trial.exploration(0), trial.INITIAL_SCALE)
        self.assertAlmostEqual(trial.exploration(trial.ANNEAL_EPISODES * LENGTH), trial.FINAL_SCALE)
        self.assertAlmostEqual(trial.exploration(trial.v2.EPISODES * LENGTH), trial.FINAL_SCALE)

    def test_selection_prioritizes_worst_validation_seed(self):
        controls = {42: .65, 43: .65, 44: .65}
        rows = [
            {"candidate": candidate, "seed": seed, "validation": {"reward": reward}}
            for candidate, rewards in zip(trial.CANDIDATES, ((.61, .74, .74), (.67, .67, .67)), strict=True)
            for seed, reward in zip(controls, rewards, strict=True)
        ]
        chosen, _ = trial.rank_selection(rows, controls)
        self.assertEqual(chosen, "paired-advantage")

    def test_both_configurations_learn_on_the_original_scheme_d_tracks(self):
        _, pairs, signals, labels, tracks, test = trial.v2.input_data()
        pair = pairs[0]
        validation = trial.validation_track()
        self.assertEqual(validation["category"].shape, test["category"].shape)
        self.assertFalse(np.array_equal(validation["category"], test["category"]))
        small = {name: values[:16] for name, values in tracks[pair[1]].items()}
        with TemporaryDirectory(dir="/tmp") as output:
            for candidate in trial.CANDIDATES:
                row = trial.fit(candidate, pair, signals, labels, small, validation, Path(output) / candidate, print)
                self.assertEqual((row["steps"], row["ppo_updates"], row["adam_updates"]), (256, 32, 96))
                self.assertGreater(row["budget_head_change_norm"], 0)
                self.assertLess(row["max_ratio_error"], 1e-4)


if __name__ == "__main__":
    unittest.main()
