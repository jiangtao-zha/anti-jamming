"""Reward decomposition and distribution diagnostics for the fixed Scheme D task."""

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as study
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, TICKETS
from scripts.office_hybrid_optimum import expected_reward


QUADRATURE_NODES, QUADRATURE_WEIGHTS = np.polynomial.hermite.hermgauss(64)
QUADRATURE_WEIGHTS = QUADRATURE_WEIGHTS / np.sqrt(np.pi)


def describe_policy(policy, track, theoretical):
    desk, fraction = study.greedy(policy)
    outcome = study.deterministic_score(policy, track)
    category, required = track["category"], track["required"]
    same_desk_fixed = env.process(category, required, desk[category], env.DEFAULT_FRACTIONS[desk[category]])
    lo, hi = env.BUDGET_WINDOWS[desk].T
    minutes = lo + fraction * (hi - lo)
    states = []
    for i, name in enumerate(TICKETS):
        target = theoretical[i]["optimum_minutes"]
        valid = desk[i] == CORRECT_DESK[i]
        mask = category == i
        scores = env.summarize(outcome, required, mask)
        expected = float(expected_reward(i, desk[i], minutes[i]))
        states.append({
            "category": name, "chosen_strategy": DESKS[desk[i]], "correct_strategy": DESKS[CORRECT_DESK[i]],
            "strategy_correct": bool(valid), "correct_strategy_probability": float(policy.probabilities[i, CORRECT_DESK[i]]),
            "budget_minutes": float(minutes[i]), "same_strategy_default_minutes": float(env.DEFAULT_MINUTES[desk[i]]),
            "optimum_minutes": target, "minutes_gap_if_correct": float(minutes[i] - target) if valid else None,
            "latent_mean": float(policy.mean[i]) if policy.mean.size else None,
            "latent_variance": float(policy.std[i])**2 if policy.std.size else None,
            "reward": scores["reward"], "completion": scores["completion"],
            "budget_only_gain": float((outcome.reward[mask] - same_desk_fixed.reward[mask]).mean()),
            "expected_reward": expected, "expected_regret": theoretical[i]["optimum_reward"] - expected,
        })
    valid = [row for row in states if row["strategy_correct"]]
    average = env.summarize(outcome, required)
    result = average | {
        "same_strategy_fixed_reward": float(same_desk_fixed.reward.mean()),
        "budget_only_gain": float((outcome.reward - same_desk_fixed.reward).mean()),
        "minutes_mae_if_correct": float(np.mean([abs(r["minutes_gap_if_correct"]) for r in valid])) if valid else None,
        "expected_regret_if_correct": float(np.mean([r["expected_regret"] for r in valid])) if valid else None,
        "uniform_expected_regret": float(np.mean([r["expected_regret"] for r in states])),
        "correct_category_count": len(valid),
    }
    return result, states


def modeled_exploration(policy):
    """Use the analytic demand model and Gaussian quadrature on the uniform category mix."""
    greedy_desk, _ = study.greedy(policy)
    is_joint = bool(policy.mean.size)
    low, high = env.BUDGET_WINDOWS.T
    stats = []
    for i, probabilities in enumerate(policy.probabilities):
        if is_joint:
            center = .5 * (np.tanh(float(policy.mean[i])) + 1)
            noisy = .5 * (np.tanh(float(policy.mean[i]) + np.sqrt(2.) * float(policy.std[i]) * QUADRATURE_NODES) + 1)
            minutes = low + (high - low) * center
        else:
            minutes = env.DEFAULT_MINUTES
        fixed = np.array([float(expected_reward(i, d, b)) for d, b in enumerate(minutes)])
        if is_joint:
            varying = np.array([
                np.dot(QUADRATURE_WEIGHTS, expected_reward(i, d, low[d] + (high[d] - low[d]) * noisy))
                for d in range(len(DESKS))
            ])
        else:
            varying = fixed
        greedy_reward = fixed[greedy_desk[i]]
        route_sampled = probabilities @ fixed
        both_sampled = probabilities @ varying
        stats.append((greedy_reward, route_sampled - greedy_reward, both_sampled - route_sampled, both_sampled))
    fields = ("model_greedy_reward", "model_discrete_exploration", "model_continuous_exploration",
              "model_sampled_reward")
    return dict(zip(fields, np.mean(stats, axis=0).tolist(), strict=True))


def training_decomposition(raw, track, method):
    """Change one action component at a time on the identical realized training step."""
    category, demand = (track[key].ravel() for key in ("category", "required"))
    chosen, greedy = raw["desk"], raw["greedy_desk"]
    baseline = env.process(category, demand, greedy, env.DEFAULT_FRACTIONS[greedy])
    if method == study.CPPO:
        point = squash_unit(torch.from_numpy(raw["normal_mean"])).numpy()
        fixed_mean = env.process(category, demand, greedy, point)
        sampled_desk = env.process(category, demand, chosen, point)
        mean_reward, route_reward = fixed_mean.reward, sampled_desk.reward
    else:
        mean_reward, route_reward = baseline.reward, raw["reward"]
    values = {
        "training_greedy_reward": mean_reward,
        "training_greedy_route_default_reward": baseline.reward,
        "training_greedy_budget_only_gain": mean_reward - baseline.reward,
        "training_discrete_exploration": route_reward - mean_reward,
        "training_continuous_exploration": raw["reward"] - route_reward,
        "training_sampled_route_accuracy": raw["routed"],
        "training_greedy_route_accuracy": baseline.routed,
    }
    np.testing.assert_allclose(baseline.reward + values["training_greedy_budget_only_gain"]
                               + values["training_discrete_exploration"] + values["training_continuous_exploration"],
                               raw["reward"], rtol=0, atol=1e-14)
    return values
