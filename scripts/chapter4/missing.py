"""Signal outages and causal feature history for synthetic office-ticket episodes."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Scenario:
    mode: str
    rate: float
    block: int = 0

    @property
    def key(self):
        return f"{self.mode}_{round(100 * self.rate):02d}_{self.block}"


def sample_missing(shape, scenario, rng):
    """Sample an exact split-wide quota with no cross-episode outage blocks."""
    episodes, steps = shape
    quota = scenario.rate * episodes * steps
    count = round(quota)
    if not 0 <= scenario.rate <= 1 or not np.isclose(count, quota, atol=1e-10, rtol=0):
        raise ValueError("The configured missing rate must give an integral split-wide quota")
    missing = np.zeros(shape, dtype=bool)
    if scenario.mode == "complete" and count == 0:
        return missing
    if scenario.mode == "random":
        missing.ravel()[rng.choice(missing.size, count, replace=False)] = True
        return missing
    if scenario.mode != "burst" or not 1 <= scenario.block <= steps:
        raise ValueError("Invalid outage mechanism or run length")
    block = scenario.block
    capacity = (steps + 1) // (block + 1)
    if count % block or count // block > episodes * capacity:
        raise ValueError("Exact separated blocks cannot fit the configured quota")
    slots = rng.choice(episodes * capacity, count // block, replace=False)
    per_episode = np.bincount(slots // capacity, minlength=episodes)
    for episode, runs in enumerate(per_episode):
        if runs:
            # Randomly distribute unused steps before, between, and after the blocks.
            free = steps - runs * block - (runs - 1)
            starts = np.sort(rng.choice(free + runs, runs, replace=False)) + np.arange(runs) * block
            missing[episode, (starts[:, None] + np.arange(block)).ravel()] = True
    return missing


@dataclass(frozen=True)
class Visible:
    values: np.ndarray
    missing: np.ndarray
    previous: np.ndarray
    age: np.ndarray


def observe(features, missing):
    if features.ndim != 3 or missing.shape != features.shape[:2] or missing.dtype != np.bool_:
        raise ValueError("Expected [episode, step, feature] and a matching Boolean outage mask")
    time = np.arange(missing.shape[1])
    previous = np.maximum.accumulate(np.where(missing, -1, time), axis=1)
    age = np.where(previous >= 0, time - previous, missing.shape[1] + 1)
    return Visible(np.where(missing[..., None], 0, features), missing.copy(), previous, age)


def last_observed(visible):
    episodes, steps = np.nonzero(visible.missing & (visible.previous >= 0))
    routed = visible.values.copy()
    routed[episodes, steps] = visible.values[episodes, visible.previous[episodes, steps]]
    return routed


def history(visible, window, episodes, steps):
    """Use W prior positions and a blank query at t. Never pass current feature values."""
    if window < 1:
        raise ValueError("History window must be positive")
    offsets = np.arange(-window, 1)
    positions = steps[:, None] + offsets
    source = positions.clip(min=0)
    has_frame = (positions >= 0) & (offsets < 0) & ~visible.missing[episodes[:, None], source]
    values = np.where(has_frame[..., None], visible.values[episodes[:, None], source], 0)
    gaps = np.where(positions >= 0, visible.age[episodes[:, None], source], window + 1)
    # A blank query at t carries the elapsed time since the preceding valid slot.
    # For training or tests that query an observed position, that position still supplies no input.
    before = visible.previous[episodes, (steps - 1).clip(min=0)]
    gaps[:, -1] = np.where((steps > 0) & (before >= 0), steps - before, window + 1)
    gaps = np.minimum(gaps, window + 1).astype(np.float32) / (window + 1)
    inputs = np.concatenate((values, has_frame[..., None].astype(np.float32), gaps[..., None]), axis=-1)
    return torch.from_numpy(inputs), torch.from_numpy(has_frame.any(axis=1))


@dataclass(frozen=True)
class Variant:
    key: str
    window: int
    mask: bool
    gap: bool


VARIANTS = (
    Variant("gru", 4, False, False),
    Variant("mask_only", 4, True, False),
    Variant("gap_only", 4, False, True),
    Variant("mask_gru", 4, True, True),
    Variant("mask_gru_w2", 2, True, True),
    Variant("mask_gru_w8", 8, True, True),
)


class TicketGRU(nn.Module):
    def __init__(self, dimension, variant, hidden=32):
        super().__init__()
        self.register_buffer("channels", torch.tensor([variant.mask, variant.gap]), persistent=False)
        self.sequence = nn.GRU(dimension + 2, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, dimension)

    def forward(self, inputs, available):
        observed = torch.cat((inputs[..., :-2], inputs[..., -2:] * self.channels), dim=-1)
        _, hidden = self.sequence(observed)
        return torch.where(available[:, None], self.readout(hidden[0]), 0)


@torch.no_grad()
def complete_with_gru(visible, model, window, batch_size=256):
    completed = visible.values.copy()
    episodes, steps = np.nonzero(visible.missing)
    for start in range(0, len(episodes), batch_size):
        batch = slice(start, start + batch_size)
        x, has_history = history(visible, window, episodes[batch], steps[batch])
        completed[episodes[batch], steps[batch]] = model(x, has_history).numpy()
    return completed
