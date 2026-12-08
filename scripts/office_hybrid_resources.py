"""Processing time and capacity accounting for the five Scheme D office tickets."""

from typing import NamedTuple

import numpy as np

from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, TICKETS


# Illustrative service time (minimum, most common, maximum) in ticket order.
SERVICE_MINUTES = np.array([
    [5, 8, 14], [3, 5, 9], [6, 10, 18], [12, 20, 36], [4, 8, 16],
], dtype=np.float64)
# Reservation windows in department order: facilities, finance, IT, legal, people.
BUDGET_WINDOWS = np.array([
    [2, 22], [2, 18], [2, 20], [5, 44], [2, 12],
], dtype=np.float64)
DEFAULT_QUANTILE = 0.8
COMPLETION_VALUE = 0.7
PROGRESS_VALUE = 0.3
COST_PER_MINUTE = 0.015


def service_quantile(category, quantile):
    low, mode, high = np.moveaxis(SERVICE_MINUTES[category], -1, 0)
    mass_at_mode = (mode - low) / (high - low)
    return np.where(quantile <= mass_at_mode, low + np.sqrt(quantile * (high - low) * (mode - low)),
                    high - np.sqrt((1 - quantile) * (high - low) * (high - mode)))


DEFAULT_MINUTES = np.empty(len(DESKS))
DEFAULT_MINUTES[CORRECT_DESK] = service_quantile(np.arange(len(TICKETS)), DEFAULT_QUANTILE)
DEFAULT_FRACTIONS = (DEFAULT_MINUTES - BUDGET_WINDOWS[:, 0]) / np.diff(BUDGET_WINDOWS, axis=1).ravel()


def service_times(category, path_seed, *, heldout=False):
    rng = np.random.default_rng([path_seed, 41027, int(heldout)])
    return service_quantile(category, rng.random(category.shape))


class ServiceResult(NamedTuple):
    budget: np.ndarray
    used: np.ndarray
    routed: np.ndarray
    complete: np.ndarray
    reward: np.ndarray


def process(category, required, desk, fraction):
    """Use the same departmental reservation and scoring rule during sampling and evaluation."""
    category, required, desk, fraction = np.broadcast_arrays(category, required, desk, fraction)
    if category.dtype.kind not in "iu" or np.any((category < 0) | (category >= len(TICKETS))):
        raise ValueError("Invalid ticket category")
    if desk.dtype.kind not in "iu" or np.any((desk < 0) | (desk >= len(DESKS))):
        raise ValueError("Invalid department")
    if np.any(~np.isfinite(fraction) | (fraction < 0) | (fraction > 1)):
        raise ValueError("Resource fraction must lie in [0, 1]")
    if np.any(~np.isfinite(required) | (required <= 0)):
        raise ValueError("Service time must be positive and finite")
    low, high = np.moveaxis(BUDGET_WINDOWS[desk], -1, 0)
    budget = low + fraction * (high - low)
    routed = desk == CORRECT_DESK[category]
    used = np.where(routed, np.minimum(required, budget), 0.0)
    complete = routed & (budget >= required)
    reward = COMPLETION_VALUE * complete + PROGRESS_VALUE * used / required - COST_PER_MINUTE * budget
    return ServiceResult(budget, used, routed, complete, reward)


def summarize(result, required, mask=slice(None)):
    budget = result.budget[mask]
    used = result.used[mask]
    routed = result.routed[mask]
    complete = result.complete[mask]
    return {
        "count": int(budget.size), "reward": float(result.reward[mask].mean()),
        "route_accuracy": float(routed.mean()), "completion": float(complete.mean()),
        "budget_minutes": float(budget.mean()), "used_minutes": float(used.mean()),
        "unused_minutes": float((budget - used).mean()),
        "service_value": float((COMPLETION_VALUE * complete + PROGRESS_VALUE * used / required[mask]).mean()),
        "capacity_cost": float(COST_PER_MINUTE * budget.mean()),
    }


def specification():
    return {
        "tickets": dict(zip(TICKETS, SERVICE_MINUTES.tolist(), strict=True)),
        "departments": {name: {"budget_window_minutes": BUDGET_WINDOWS[i].tolist(),
                               "fixed_default_minutes": float(DEFAULT_MINUTES[i])} for i, name in enumerate(DESKS)},
        "default_quantile": DEFAULT_QUANTILE, "completion_value": COMPLETION_VALUE,
        "progress_value": PROGRESS_VALUE, "cost_per_reserved_minute": COST_PER_MINUTE,
        "service_rng": ["path_seed", 41027, "heldout flag"],
    }


def scan():
    """Vary the actual reservation while holding the ticket and chosen department constant."""
    fractions = np.linspace(0, 1, 41)
    rows = []
    for category, ticket in enumerate(TICKETS):
        required = float(service_quantile(category, .5))
        for desk, department in enumerate(DESKS):
            outcome = process(category, required, desk, fractions)
            correct = desk == CORRECT_DESK[category]
            if correct:
                assert outcome.used[0] < outcome.used[-1] and set(outcome.complete) == {False, True}
            else:
                assert not outcome.complete.any() and not outcome.used.any()
            assert np.all(np.diff(outcome.budget) > 0) and np.ptp(outcome.reward) > 0
            for i, fraction in enumerate(fractions):
                rows.append({
                    "ticket": ticket, "department": department, "correct_department": bool(correct),
                    "required_minutes": required, "fraction": float(fraction), "budget_minutes": float(outcome.budget[i]),
                    "used_minutes": float(outcome.used[i]), "complete": bool(outcome.complete[i]),
                    "reward": float(outcome.reward[i]),
                })
    return rows
