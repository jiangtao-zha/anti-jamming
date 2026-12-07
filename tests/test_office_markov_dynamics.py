import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import office_markov_dynamics as runner
from scripts import verify_office_markov_dynamics as verifier


class OfficeDynamicsTests(unittest.TestCase):
    def test_candidate_draws_match_independent_replay(self):
        seeds = (19101, [11701, 16, 1], [1702, 600, 1])
        for flow in runner.FLOWS:
            for seed in seeds:
                with self.subTest(flow=flow, seed=seed):
                    tracks = runner.track_fields(runner.flow_paths(flow, seed, 16))
                    expected = verifier.references(flow, seed, 16)
                    for field, array in expected.items():
                        np.testing.assert_array_equal(tracks[field], array)

    def test_counterexample_flags_a_changed_probability_with_the_same_top1(self):
        with TemporaryDirectory() as temp:
            path, track = self.prediction_fixture(temp)
            fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
            witness = {}
            with self.assertRaises(verifier.Mismatch) as caught:
                verifier.predict_file(path, "capped_age", 19101, track, verifier.finite_age_weights(), mutation=witness)
            self.assertEqual(caught.exception.details,
                             {"field": "q0", "expected": 5 / 6, "actual": 0.7,
                              "key": ["capped_age", "holdout", 19101, 0, 1]})
            self.assertIs(witness["same_top1"], True)
            self.assertNotEqual(witness["original_row_sha256"], witness["mutated_row_sha256"])
            self.assertEqual(fingerprint, hashlib.sha256(path.read_bytes()).hexdigest())
            verifier.predict_file(path, "capped_age", 19101, track, verifier.finite_age_weights())

    def test_truncated_integer_scores_fail_even_with_correct_probabilities(self):
        with TemporaryDirectory() as temp:
            path, track = self.prediction_fixture(temp)
            with np.load(path, allow_pickle=False) as valid:
                data = {key: valid[key] for key in valid.files}
            weights = verifier.finite_age_weights()
            for key in ("q0_log_loss", "qH_log_loss", "q0_brier", "qH_brier"):
                with self.subTest(score=key):
                    corrupted = dict(data)
                    corrupted[key] = data[key].astype(np.int64)
                    np.savez_compressed(path, **corrupted)
                    with self.assertRaises(verifier.Mismatch) as caught:
                        verifier.predict_file(path, "capped_age", 19101, track, weights)
                    self.assertIn(key, caught.exception.details["field"])

    @staticmethod
    def prediction_fixture(temp):
        track = verifier.references("capped_age", 19101, 2)
        q0, qh = runner.exact_predictions("capped_age", track["category"], track["age"],
                                          runner.transition_manifest())
        probabilities, _ = runner.score_predictions(track["category"], q0, qh)
        path = Path(temp) / "prediction.npz"
        np.savez_compressed(path, **probabilities)
        return path, track
