"""Independent categorical Markov chains for an abstract finite-horizon benchmark."""

from dataclasses import dataclass
from operator import index

import numpy as np


CATEGORY_COUNT = 6
LEVEL_COUNT = 4
MODE_COUNT = 21
LAST_CATEGORY = CATEGORY_COUNT - 1
DEFAULT_CATEGORY = tuple(tuple(0.80 if i == j else 0.04 for j in range(CATEGORY_COUNT))
                         for i in range(CATEGORY_COUNT))
DEFAULT_LEVEL = (
    (0.9, 0.1, 0.0, 0.0),
    (0.1, 0.8, 0.1, 0.0),
    (0.0, 0.1, 0.8, 0.1),
    (0.0, 0.0, 0.1, 0.9),
)


def probabilities(values, shape, name):
    array = np.array(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f'{name} must have shape {shape} and contain finite nonnegative probabilities')
    sums = array.sum(axis=-1, keepdims=True)
    if not np.allclose(sums, 1.0, rtol=0, atol=1e-12):
        raise ValueError(f'Each row of {name} must sum to one')
    array /= sums
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class MarkovState:
    category: int
    level: int
    variant: int
    mode: int


class DiscreteMarkovEnv:
    """Advance two exogenous chains and record the action as the next mode."""

    def __init__(self, *, category_matrix=DEFAULT_CATEGORY, level_matrix=DEFAULT_LEVEL,
                 last_category_variants=(0.5, 0.5), episode_length=16, seed=None):
        self.category_matrix = probabilities(category_matrix, (CATEGORY_COUNT, CATEGORY_COUNT), 'category_matrix')
        self.level_matrix = probabilities(level_matrix, (LEVEL_COUNT, LEVEL_COUNT), 'level_matrix')
        far = np.abs(np.arange(LEVEL_COUNT)[:, None] - np.arange(LEVEL_COUNT)) > 1
        if self.level_matrix[far].any():
            raise ValueError('Level transitions may only stay or move one level')
        self.variant_probabilities = probabilities(last_category_variants, (2,), 'last_category_variants')
        self.episode_length = index(episode_length)
        if self.episode_length < 1:
            raise ValueError('episode_length must be positive')
        self._rng = np.random.default_rng(seed)
        self.state = None
        self.steps = 0

    def _enter_category(self, category):
        if category == LAST_CATEGORY:
            return int(self._rng.choice(2, p=self.variant_probabilities))
        return 0

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        category = int(self._rng.integers(CATEGORY_COUNT))
        level = int(self._rng.integers(LEVEL_COUNT))
        self.state = MarkovState(category, level, self._enter_category(category), mode=0)
        self.steps = 0
        return self.state

    def step(self, action):
        if self.state is None or self.steps == self.episode_length:
            raise RuntimeError('Reset the environment before starting another episode')
        action = index(action)
        if not 0 <= action < MODE_COUNT:
            raise ValueError(f'action must be in [0, {MODE_COUNT - 1}]')
        previous = self.state
        category = int(self._rng.choice(CATEGORY_COUNT, p=self.category_matrix[previous.category]))
        level = int(self._rng.choice(LEVEL_COUNT, p=self.level_matrix[previous.level]))
        variant = previous.variant if category == previous.category else self._enter_category(category)
        self.state = MarkovState(category, level, variant, mode=action)
        self.steps += 1
        return self.state, self.steps == self.episode_length
