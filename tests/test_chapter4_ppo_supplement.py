import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.chapter4 import baseline, run, supplement


class SupplementTests(unittest.TestCase):
    def test_extension_is_paired_and_disjoint_from_fixed_banks(self):
        banks, _, hashes = supplement.fixed_banks(supplement.BASELINE / "formal", run.PROFILES["formal"].pairs)
        paths, _ = supplement.training_paths(banks, 1000)
        repeated, _ = supplement.training_paths(banks, 1000)
        fixed = {tuple(row) for bank in banks.values() for split in run.SPLITS for row in bank[split]}
        for pair, path in paths.items():
            self.assertEqual(path.shape, (1000, baseline.archive.LENGTH))
            self.assertEqual(len(hashes[str(run.SEEDS[pair])]), 64)
            np.testing.assert_array_equal(path[:600], baseline.original_paths(pair))
            np.testing.assert_array_equal(repeated[pair], path)
            self.assertTrue(fixed.isdisjoint(tuple(row) for row in path))

    def test_shared_prefix_is_identical_to_independent_ppo_run(self):
        paths = baseline.original_paths(0)[:8]
        thread_count = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                prefix, final, standalone = (Path(directory) / name for name in ("prefix", "final", "standalone"))
                for out in (prefix, final, standalone):
                    out.mkdir()
                nested = baseline.train_endpoints(0, paths, 32, {4: prefix, 8: final}, retain_updates=True)
                single = baseline.train_endpoints(0, paths[:4], 32, {4: standalone}, retain_updates=True)
                self.assertEqual(nested[4]["frozen_weights_sha256"], single[4]["frozen_weights_sha256"])
                self.assertEqual(nested[4]["ppo_adam_updates"], 24)
                self.assertEqual(nested[8]["ppo_adam_updates"], 48)
                self.assertEqual((prefix / "ppo_updates.csv").read_bytes(), (standalone / "ppo_updates.csv").read_bytes())
                with np.load(prefix / "ppo_steps.npz") as a, np.load(standalone / "ppo_steps.npz") as b:
                    for name in ("categories", "choices", "rewards"):
                        np.testing.assert_array_equal(a[name], b[name])
        finally:
            torch.set_num_threads(thread_count)


if __name__ == "__main__":
    unittest.main()
