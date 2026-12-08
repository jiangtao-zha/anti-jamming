"""Exact and simulated state-history comparisons for synthetic office flows C, D and E."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

from scripts.benchmark_ticket_routing import LENGTH, TICKETS, write_csv
from scripts.chapter4 import run
from scripts.office_markov_dynamics import transition_manifest


N_CATEGORIES = len(TICKETS)
ENVIRONMENTS = ("C", "D", "E")
MEMORY = 3
D_HAZARD = (0.05, 0.05, 0.65241)
D_FORWARD = 0.90
E_STAY = 0.9143
E_FORWARD = 0.80
STATIONARY_BANKS = {"frequency_fit": (64, 2048, (98201, 1)), "test": (64, 4096, (98201, 2))}


@dataclass(frozen=True)
class Kernel:
    name: str
    phase_name: str
    states: np.ndarray
    matrix: np.ndarray
    initial: np.ndarray

    @property
    def category(self):
        return self.states[:, 0]

    def stationary(self):
        equations = self.matrix.T - np.eye(len(self.initial))
        equations[-1] = 1
        rhs = np.zeros(len(self.initial))
        rhs[-1] = 1
        return np.linalg.solve(equations, rhs)

    def clock_prior(self, length):
        prior = np.empty((length, len(self.initial)))
        prior[0] = self.initial
        for time in range(1, length):
            prior[time] = prior[time - 1] @ self.matrix
        return prior


def kernel(name):
    if name == "C":
        packed = transition_manifest()["flows"]["capped_age"]
        return Kernel(name, "capped_run_age", np.asarray(packed["states"]), np.asarray(packed["matrix"]),
                      np.asarray(packed["initial"]))
    if name == "D":
        phases, start, phase_name = (1, 2, 3), 1, "capped_run_age"
    elif name == "E":
        phases, start, phase_name = (-1, 0, 1), 0, "previous_direction"
    else:
        raise ValueError(f"Unknown office environment {name!r}")
    states = np.array([(c, phase) for c in range(N_CATEGORIES) for phase in phases])
    index = {tuple(s): i for i, s in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    for row, (category, phase) in enumerate(states):
        if name == "D":
            hazard = D_HAZARD[phase - 1]
            matrix[row, index[category, min(phase + 1, 3)]] = 1 - hazard
            for offset in range(1, N_CATEGORIES):
                target = (category + offset) % N_CATEGORIES
                chance = D_FORWARD if offset == 1 else (1 - D_FORWARD) / (N_CATEGORIES - 2)
                matrix[row, index[target, 1]] = hazard * chance
        elif phase == 0:
            matrix[row, index[category, 0]] = E_STAY
            for direction in (-1, 1):
                target = (category + direction) % N_CATEGORIES
                matrix[row, index[target, direction]] = (1 - E_STAY) / 2
        else:
            target = (category + phase) % N_CATEGORIES
            matrix[row, index[target, phase]] = E_FORWARD
            matrix[row, index[category, 0]] = 1 - E_FORWARD
    return Kernel(name, phase_name, states, matrix, (states[:, 1] == start) / N_CATEGORIES)


def check_kernel(model):
    """Cross-check matrix balance against independent renewal formulas."""
    matrix, initial = model.matrix, model.initial
    np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(initial.sum(), 1, atol=1e-14, rtol=0)
    if (initial < 0).any() or (matrix < 0).any():
        raise ValueError("Negative probability in environment")
    if not np.all(np.linalg.matrix_power(matrix + np.eye(len(matrix)), len(matrix) - 1) > 0):
        raise ValueError("The transition matrix is not irreducible")

    if model.name == "D":
        age_weights = np.array([1, 0.95, 0.95**2 / 0.65241])
        exact_switch = 1 / age_weights.sum()
        exact_phase = age_weights * exact_switch
    elif model.name == "E":
        leaving = 1 - 0.9143
        exact_switch = leaving / (leaving + 1 - 0.80)
        exact_phase = np.array([exact_switch / 2, 1 - exact_switch, exact_switch / 2])
    else:
        exact_switch = 0.30
        exact_phase = np.array([0.30, 0.25, 0.45])

    pi = model.stationary()
    category = np.bincount(model.category, weights=pi, minlength=N_CATEGORIES)
    changes = model.category[:, None] != model.category[None, :]
    hazard = np.sum(matrix * changes, axis=1)
    switches = float(pi @ hazard)
    np.testing.assert_allclose(pi @ matrix, pi, atol=1e-13, rtol=0)
    np.testing.assert_allclose(pi, np.tile(exact_phase / N_CATEGORIES, N_CATEGORIES), atol=1e-13, rtol=0)
    np.testing.assert_allclose(category, 1 / N_CATEGORIES, atol=1e-13, rtol=0)
    np.testing.assert_allclose(switches, exact_switch, atol=1e-13, rtol=0)
    return {"stationary": pi.tolist(), "stationary_category_share": category.tolist(),
            "stationary_switch_rate": switches, "renewal_switch_rate": exact_switch,
            "reset_episode_switch_rate": float((model.clock_prior(LENGTH)[:-1] @ hazard).mean()),
            "stationary_residual_max": float(np.max(np.abs(pi @ matrix - pi)))}


def sample_states(model, entropy, episodes, length, *, stationary=False):
    rng = np.random.default_rng(entropy)
    p0 = model.stationary() if stationary else model.initial
    initial = np.cumsum(p0)
    initial[-1] = 1
    cumulative = np.cumsum(model.matrix, axis=1)
    cumulative[:, -1] = 1
    states = np.empty((episodes, length), dtype=np.uint8)
    states[:, 0] = np.searchsorted(initial, rng.random(episodes), side="right")
    for step in range(1, length):
        states[:, step] = (rng.random(episodes)[:, None] >= cumulative[states[:, step - 1]]).sum(axis=1)
    return states


def history_joint(model, depth):
    """Return the stationary joint mass Pr(last k categories, next category)."""
    membership = np.eye(N_CATEGORIES)[model.category]
    pi = model.stationary()
    joint = np.zeros((N_CATEGORIES**depth, N_CATEGORIES))
    for idx, context in enumerate(np.ndindex((N_CATEGORIES,) * depth)):
        mass = pi * membership[:, context[0]]
        for category in context[1:]:
            mass = (mass @ model.matrix) * membership[:, category]
        joint[idx] = (mass @ model.matrix) @ membership
    return joint


def empirical_contexts(paths, depth):
    """Use identical target positions for every depth and stay within rows."""
    windows = np.lib.stride_tricks.sliding_window_view(paths, depth + 1, axis=1)[:, MEMORY - depth:]
    key = windows[..., :-1] @ (N_CATEGORIES ** np.arange(depth - 1, -1, -1))
    return key.ravel(), windows[..., -1].ravel()


def prediction_rows(model, fit, test):
    records = []
    for depth in range(1, MEMORY + 1):
        joint = history_joint(model, depth)
        mass = joint.sum(axis=1, keepdims=True)
        probability = np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)
        key_fit, target_fit = empirical_contexts(fit, depth)
        key, truth = empirical_contexts(test, depth)
        count = np.bincount(key_fit * N_CATEGORIES + target_fit, minlength=joint.size).reshape(joint.shape)
        empirical = (count + 0.5) / (count.sum(axis=1, keepdims=True) + 0.5 * N_CATEGORIES)
        latest = np.arange(len(joint)) % N_CATEGORIES
        changed_optimum = probability.max(axis=1) > probability[np.arange(len(joint)), latest] + 1e-12
        with np.errstate(divide="ignore"):
            entropy = -(joint * np.log(np.maximum(probability, 1e-15))).sum()
        records.append({"environment": model.name, "history": depth, "source": "stationary_exact",
                        "samples": 0, "accuracy": float(joint.max(axis=1).sum()), "nll": float(entropy),
                        "brier": float((mass.ravel() * (1 - (probability**2).sum(axis=1))).sum()),
                        "best_excludes_latest": float(mass[changed_optimum].sum())})
        for source, table in (("stationary_filter_test", probability), ("frequency_fit_test", empirical)):
            q = table[key]
            predicted = q.argmax(axis=1)
            truth_prob = q[np.arange(len(truth)), truth]
            equally_best = q[np.arange(len(truth)), latest[key]] >= q.max(axis=1) - 1e-12
            records.append({"environment": model.name, "history": depth, "source": source, "samples": len(truth),
                            "accuracy": float((predicted == truth).mean()),
                            "nll": float(-np.log(np.maximum(truth_prob, 1e-15)).mean()),
                            "brier": float((1 + (q**2).sum(axis=1) - 2 * truth_prob).mean()),
                            "best_excludes_latest": float((~equally_best).mean())})
    return records


def duration_rows(model, paths):
    durations = np.concatenate([np.diff(np.flatnonzero(row[1:] != row[:-1]) + 1) for row in paths])
    # Fully observed runs begin and end at actual category switches.
    selected = model.category == 0
    phase = model.states[selected, 1]
    starts = (phase != 0) / 2 if model.name == "E" else (phase == 1).astype(float)
    inside = model.matrix[np.ix_(selected, selected)]
    exit_probability = 1 - inside.sum(axis=1)
    remaining = starts.copy()
    records = []
    for steps in range(1, 41):
        records.append({"environment": model.name, "length": steps,
                        "theory": float(remaining @ exit_probability),
                        "simulated": float((durations == steps).mean())})
        remaining = remaining @ inside
    records.append({"environment": model.name, "length": ">40", "theory": float(remaining.sum()),
                    "simulated": float((durations > 40).mean())})
    return records, {"complete_runs": len(durations), "mean_duration": float(durations.mean()),
                     "theory_mean_duration": float(starts @ np.linalg.solve(np.eye(len(starts)) - inside,
                                                                          np.ones(len(starts)))),
                     "duration_at_most_two": float((durations <= 2).mean())}


def execute(output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty dynamics output directory")
    predictions, runs, transition_rows, raw, reports = [], [], [], {}, {}
    for name in ENVIRONMENTS:
        model = kernel(name)
        analytic = check_kernel(model)
        paths = {}
        for split, (episodes, length, entropy) in STATIONARY_BANKS.items():
            raw[f"{name}_{split}"] = sample_states(model, entropy, episodes, length, stationary=True)
            paths[split] = model.category[raw[f"{name}_{split}"]]
        test = paths["test"]
        stats, counts = duration_rows(model, test)
        runs.extend(stats)
        predictions.extend(prediction_rows(model, paths["frequency_fit"], test))
        adjacent = (test[:, :-1] * N_CATEGORIES + test[:, 1:]).ravel()
        transition = np.bincount(adjacent, minlength=N_CATEGORIES**2).reshape(N_CATEGORIES, N_CATEGORIES)
        for old, new in np.ndindex(transition.shape):
            transition_rows.append({"environment": name, "from_category": old, "to_category": new,
                                    "count": int(transition[old, new]),
                                    "empirical_conditional": float(transition[old, new] / transition[old].sum())})
        switch_rate = (transition.sum() - transition.trace()) / transition.sum()
        simulated_share = np.bincount(test.ravel(), minlength=N_CATEGORIES) / test.size
        # Tolerances are coarse sampling checks. Exact balance is verified separately.
        if abs(switch_rate - analytic["stationary_switch_rate"]) > 0.01:
            raise ValueError(f"Simulation switch rate mismatch for {name}")
        np.testing.assert_allclose(simulated_share, analytic["stationary_category_share"], atol=0.015, rtol=0)
        reports[name] = {"states": model.states.tolist(), "phase": model.phase_name, "matrix": model.matrix.tolist(),
                         "initial": model.initial.tolist(), **analytic, **counts,
                         "empirical_switch_rate": float(switch_rate), "empirical_category_share": simulated_share.tolist(),
                         "test_steps": int(test.size)}
        print(f"{name}: theory switch {analytic['stationary_switch_rate']:.8f}, "
              f"test switch {switch_rate:.5f}, {test.size:,} steps", flush=True)
    np.savez_compressed(output / "stationary_states.npz", **raw)
    write_csv(output / "history_prediction.csv", predictions)
    write_csv(output / "run_lengths.csv", runs)
    write_csv(output / "empirical_transitions.csv", transition_rows)
    run.write_json(output / "dynamics.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "categories": TICKETS, "banks": STATIONARY_BANKS, "reports": reports,
        "rates": {"D_hazards": D_HAZARD, "D_forward": D_FORWARD, "E_stay_if_equal": E_STAY,
                  "E_forward_if_different": E_FORWARD},
        "frequency_fit": "independent trajectories, Jeffreys smoothing 0.5 per category",
        "test_window": "successor positions starting at index 3 for all history lengths",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    execute(args.output)


if __name__ == "__main__":
    main()
