"""Exercise the real PPO critic targets at the relevant rollout boundaries."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from rl_framework.utils import RolloutBuffer
from scripts.office_scheme_d_3000ep import reference


def critic_targets(rewards, values, dones):
    """Read targets passed to the first epoch of the live PPO critic loss."""
    bank = reference.archive
    signals, labels = bank.observation_prototypes()
    agent = bank.make_agent(reference.MODES["Standard PPO"], signals, labels, 42)
    buffer = RolloutBuffer()
    for i, (reward, value, done) in enumerate(zip(rewards, values, dones, strict=True)):
        category = i % len(labels)
        buffer.store(signals[category], labels[category], 0, bank.EMPTY_ACTION,
                     -math.log(len(labels)), float(reward), bool(done), float(value))
    recorded = []
    loss = F.mse_loss

    def capture(predicted, target, *args, **kwargs):
        recorded.append(target.detach().numpy().copy())
        return loss(predicted, target, *args, **kwargs)

    # Keep the test sample order so episode-specific targets can be compared directly.
    with patch.object(F, "mse_loss", side_effect=capture), patch.object(
            torch, "randperm", side_effect=lambda n, device: torch.arange(n, device=device)):
        agent.update(buffer)
    steps = len(rewards) // bank.MINIBATCH
    return np.concatenate(recorded[:steps * 2:2])


class CadenceBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_32_step_batch_blocks_second_episode_from_first_targets(self):
        rewards = np.tile([0.0, 1.0], 16)
        values = np.linspace(-0.25, 0.30, 32)
        done = np.arange(1, 33) % 16 == 0
        both = critic_targets(rewards, values, done)
        one = critic_targets(rewards[:16], values[:16], done[:16])
        np.testing.assert_array_equal(one, both[:16])

        changed = rewards.copy()
        changed[16:] += 0.55
        altered = critic_targets(changed, values, done)
        np.testing.assert_array_equal(altered[:16], both[:16])
        self.assertFalse(np.allclose(altered[16:], both[16:]))

        # Mutating the internal terminal flag must change the first episode's target.
        invalid = done.copy()
        invalid[15] = False
        self.assertFalse(np.allclose(critic_targets(changed, values, invalid)[:16], one))

    def test_8_step_bootstrap_enters_targets_once(self):
        r = np.tile([0.0, 1.0], 4)
        v = np.linspace(-0.15, 0.20, 8)
        flags = np.zeros(8, dtype=bool)
        updated = r.copy()
        updated[-1] += 0.99 * 0.25
        actual = critic_targets(updated, v, flags) - critic_targets(r, v, flags)
        expected = 0.99 * 0.25 * (0.99 * 0.95) ** np.arange(7, -1, -1)
        np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
