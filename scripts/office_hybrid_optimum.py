"""Expected rewards under the unchanged Scheme D service-time distribution."""

import numpy as np

from scripts import office_hybrid_resources as env
from scripts.benchmark_ticket_routing import CORRECT_DESK, TICKETS


def expected_terms(category, budget):
    """CDF, density, and E[1 / demand; demand > budget] for a triangular demand."""
    low, mode, high = env.SERVICE_MINUTES[category]
    budget = np.asarray(budget, dtype=np.float64)
    left, right = np.clip(budget, low, mode), np.clip(budget, mode, high)
    slope_left = 2.0 / ((high - low) * (mode - low))
    slope_right = 2.0 / ((high - low) * (high - mode))
    cdf = np.where(budget < mode, .5 * slope_left * (left - low)**2,
                   1.0 - .5 * slope_right * (high - right)**2)
    density = np.where(budget < mode, slope_left * (left - low), slope_right * (high - right))
    tail = (slope_left * (mode - left - low * np.log(mode / left))
            + slope_right * (high * np.log(high / right) - (high - right)))
    return cdf, density, tail


def expected_reward(category, desk, budget):
    if desk != CORRECT_DESK[category]:
        return -env.COST_PER_MINUTE * np.asarray(budget)
    cdf, _, tail = expected_terms(category, budget)
    return (env.COMPLETION_VALUE * cdf + env.PROGRESS_VALUE * (cdf + budget * tail)
            - env.COST_PER_MINUTE * budget)


def marginal_reward(category, budget):
    _, density, tail = expected_terms(category, budget)
    return env.COMPLETION_VALUE * density + env.PROGRESS_VALUE * tail - env.COST_PER_MINUTE


def optimum():
    rows = []
    for category, ticket in enumerate(TICKETS):
        desk = int(CORRECT_DESK[category])
        low, high = env.BUDGET_WINDOWS[desk]
        _, mode, demand_max = env.SERVICE_MINUTES[category]
        candidates = [low, np.clip(mode, low, high), np.clip(demand_max, low, high), high]
        start, end = max(low, mode), min(high, demand_max)
        # The reward is convex before the mode and strictly concave from mode to demand_max.
        if start < end and marginal_reward(category, start) > 0 > marginal_reward(category, end):
            for _ in range(55):
                middle = (start + end) / 2
                if marginal_reward(category, middle) > 0:
                    start = middle
                else:
                    end = middle
            candidates.append((start + end) / 2)
        budget = float(max(candidates, key=lambda value: expected_reward(category, desk, value)))
        default = float(env.DEFAULT_MINUTES[desk])
        best = float(expected_reward(category, desk, budget))
        baseline = float(expected_reward(category, desk, default))
        if best <= -env.COST_PER_MINUTE * min(env.BUDGET_WINDOWS[:, 0]):
            raise ValueError("An incorrect route may have a larger theoretical reward")
        rows.append({"category": ticket, "desk": desk, "default_minutes": default, "optimum_minutes": budget,
                     "default_reward": baseline, "optimum_reward": best, "headroom": best - baseline})
    return rows
