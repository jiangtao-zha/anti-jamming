from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import office_scheme_d_hybrid_v6 as trial
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays
from scripts.chapter4 import baseline


class SchemeDV6Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trial.v5.v4.setup_torch()
        _, cls.pairs, cls.signals, cls.labels, cls.tracks, cls.original = trial.v2.input_data()
        cls.pair = cls.pairs[0]
        cls.monitor = trial.bank(trial.MONITOR_SEED, trial.MONITOR_EPISODES)

    def test_6000_episode_tracks_and_draws_preserve_every_original_prefix(self):
        for pair in self.pairs:
            seed, path = pair
            track = trial.training_track(path)
            self.assertEqual(track["category"].shape, (6000, 16))
            for key, expected in self.tracks[path].items():
                np.testing.assert_array_equal(track[key][:3000], expected)
            draws, _ = trial.rollout_inputs(pair, 96000)
            np.testing.assert_array_equal(draws[:48000].numpy(),
                                          trial.v2.cadence.uniforms((seed, path), trial.v2.cadence.PHASE))

    def test_new_pair_streams_and_banks_are_distinct_and_reproducible(self):
        fresh = trial.bank(trial.FRESH_TEST_SEED, trial.FRESH_TEST_EPISODES)
        self.assertEqual(fresh["category"].shape, (512, 16))
        for key, value in trial.bank(trial.FRESH_TEST_SEED, trial.FRESH_TEST_EPISODES).items():
            np.testing.assert_array_equal(value, fresh[key])
        self.assertFalse(np.array_equal(fresh["category"][:191], self.original["category"]))
        self.assertFalse(np.array_equal(fresh["category"][:256], self.monitor["category"]))
        a, b = [trial.training_track(path, 16) for _, path in trial.ADDED_PAIRS]
        self.assertFalse(np.array_equal(a["category"], b["category"]))

    def test_observation_changes_no_rng_state_model_weights_or_train_mode(self):
        for method in trial.METHODS:
            agent = trial.make_agent(method, self.signals, self.labels, self.pair[0])
            rng = torch.get_rng_state()
            fingerprint = baseline.fingerprint(agent)
            table = trial.policy_table(agent, self.signals, self.labels)
            score = trial.deterministic_score(table, self.monitor)
            _, old = trial.v2.evaluate(agent, self.signals, self.labels, self.monitor)
            np.testing.assert_array_equal(score.reward, old["reward"])
            self.assertEqual(baseline.fingerprint(agent), fingerprint)
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            self.assertTrue(agent.feature_extractor.training)

    def test_instrumented_loop_exactly_replays_cppo_and_standard_updates(self):
        track = {k: v[:16] for k, v in self.tracks[self.pair[1]].items()}
        inputs = self.pair, self.signals, self.labels, track, self.monitor
        with TemporaryDirectory(dir="/tmp") as tmp, patch.object(trial, "EVAL_EVERY", 4):
            for method in trial.METHODS:
                old, new = (Path(tmp) / f"{tag}-{method}" for tag in ("old", "new"))
                if method == trial.CPPO:
                    reference = trial.v5.fit(trial.v5.COMBO, trial.v5.COMBO_PLAN, *inputs, old)
                else:
                    reference = trial.v2.fit(trial.STANDARD, *inputs, old)
                run = trial.fit(method, *inputs, new)
                self.assertEqual(run["checkpoints"][-1]["model_sha256"], reference["final_weight_sha256"])
                expected, actual = (read_arrays(folder / "rollout.npz") for folder in (old, new))
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
                old_updates, new_updates = (read_arrays(folder / "updates.npz")["records"] for folder in (old, new))
                np.testing.assert_array_equal(new_updates[:, :old_updates.shape[1]], old_updates)
                snap = read_arrays(new / "monitor_snapshots.npz")
                np.testing.assert_array_equal(snap["episode"], [0, 4, 8, 12, 16])
                self.assertTrue(np.isfinite(snap["reward"]).all())


if __name__ == "__main__":
    unittest.main()
