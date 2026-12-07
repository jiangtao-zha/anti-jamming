"""Independently replay the approved office experiment and audit its evidence."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rl_framework.config import Config
from rl_framework.ppo_agent import PPOAgent
from scripts.agent_workflow import Workflow, WorkflowError, digest, identity, read_json, require, write_json
from scripts.benchmark_ticket_routing import tickets as archived_tickets


FLOWS = ("symmetric", "directed", "capped_age")
CATEGORIES = ("expense", "leave", "building access", "contract", "account")
DESKS = ("facilities", "finance", "IT", "legal", "people")
CORRECT_DESK = np.array([DESKS.index(desk) for desk in ("finance", "people", "facilities", "legal", "IT")])
INPUT_MODES = {"CPPO": "signal_and_jammer", "Standard PPO": "jammer_only"}
FIXED = ("Current category", "One-ticket delay")
HAZARDS = (1 / 6, 1 / 4, 5 / 12)
LENGTH = 16
PRODUCER = "executor/markov_executor"
ARCHIVE = Path("results/decision_training/office_600ep")
RUNNER_SOURCES = (
    "scripts/office_markov_dynamics.py",
    "scripts/plot_office_markov_dynamics.py",
    "scripts/benchmark_ticket_routing.py",
    (ARCHIVE / "run_project_models.py").as_posix(),
    "rl_framework/config.py",
    "rl_framework/ppo_agent.py",
    "rl_framework/utils.py",
)
VERIFIER_SOURCE = "scripts/verify_office_markov_dynamics.py"
PREDICTION_METRICS = ("q0_log_loss", "qH_log_loss", "q0_brier", "qH_brier",
                      "q0_accuracy", "qH_accuracy", "log_loss_gain")
ROUTING_METRICS = ("greedy_hit", "macro_hit", "first_hit", "switch_hit", "stay_hit",
                   "greedy_perfect_episode", "expected_sample_reward")
CHECKS = [
    "Complete file hashes, implementation fingerprints, seed schedule and archived provenance",
    "Independent draws, reachable transition tables, finite clock weights, episode keys and censored lengths",
    "Row-by-row Bayesian and frequency probabilities, scores, and identical-accuracy counterexample",
    "Paired office actions, binary desk rewards, per-update accounting, checkpoint replay and CPPO projection",
    "Independently rebuilt analytical, held-out, paired, and across-pair summaries",
]


class Mismatch(Exception):
    def __init__(self, field, expected, actual, key=None):
        super().__init__(field)
        self.details = {"field": field, "expected": expected, "actual": actual}
        if key is not None:
            self.details["key"] = key


def comparable(actual, expected):
    if isinstance(expected, float):
        return isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
    return actual == expected


def compare(actual, expected, field):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise Mismatch(field, sorted(expected), sorted(actual) if isinstance(actual, dict) else actual)
        for key, value in expected.items():
            compare(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise Mismatch(field, f"list of {len(expected)}", f"{type(actual).__name__} of {len(actual)}"
                           if isinstance(actual, (list, dict)) else actual)
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            compare(a, e, f"{field}[{i}]")
    elif not comparable(actual, expected):
        raise Mismatch(field, expected, actual)


def same_array(actual, expected, field, tolerance=0):
    if actual.shape != expected.shape:
        raise Mismatch(field + " shape", expected.shape, actual.shape)
    valid = np.isclose(actual, expected, rtol=0, atol=tolerance) if tolerance else (actual == expected)
    if not np.all(valid):
        index = tuple(int(i) for i in np.argwhere(~valid)[0])
        raise Mismatch(field, expected[index].item(), actual[index].item(), list(index))


def arrays(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        compare(sorted(saved.files), sorted(fields), str(path))
        return {key: saved[key] for key in fields}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def keyed(rows, fields, label):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result:
            raise Mismatch(label, "unique keys", key)
        result[key] = row
    return result


def compare_records(actual, expected, fields, label):
    indexed = keyed(actual, fields, label)
    wanted = keyed(expected, fields, label)
    if indexed.keys() != wanted.keys():
        raise Mismatch(label, [repr(k) for k in wanted.keys() - indexed.keys()],
                       [repr(k) for k in indexed.keys() - wanted.keys()])
    for key, row in wanted.items():
        compare(indexed[key], row, f"{label} {key}")


def seed_schedule(stage):
    if stage == "smoke":
        return 16, ((142, 11701),), 16, (19101,)
    return 600, ((42, 1701), (43, 1702), (44, 1703)), 64, (9101, 9102, 9103)


def references(flow, entropy, episodes):
    """Independently replay NumPy draw order, then reconstruct the age from each episode."""
    rng = np.random.default_rng(entropy)
    current = list(map(int, rng.integers(5, size=episodes)))
    paths = [[code] for code in current]
    uncapped = [1] * episodes
    thresholds = (5 / 6, 3 / 4, 7 / 12)
    for _ in range(15):
        draws = rng.random(episodes)
        offsets = rng.integers(1, 5, size=episodes)
        for e, (draw, offset) in enumerate(zip(draws, offsets, strict=True)):
            threshold = thresholds[min(uncapped[e], 3) - 1] if flow == "capped_age" else 0.7
            move = draw >= threshold
            if move and flow == "directed" and draw < 0.88:
                offset = 1
            code = (paths[e][-1] + int(offset)) % 5 if move else paths[e][-1]
            paths[e].append(code)
            uncapped[e] = 1 if move else uncapped[e] + 1
    category = np.array(paths)
    age = np.ones_like(category)
    switched = np.zeros(category.shape, dtype=bool)
    for e, path in enumerate(paths):
        run_start = 0
        for t in range(1, len(path)):
            if path[t] != path[t - 1]:
                switched[e, t] = True
                run_start = t
            age[e, t] = min(t - run_start + 1, 3)
    terminal = np.tile([False] * 15 + [True], (episodes, 1))
    return {"category": category, "age": age, "switched": switched, "terminal": terminal}


def observed_tracks(track):
    categories, starts, count = Counter(), Counter(), Counter()
    risk, switches = Counter(), Counter()
    completed, censored = Counter(), Counter()
    for categories_row, age_row in zip(track["category"].tolist(), track["age"].tolist(), strict=True):
        starts[categories_row[0]] += 1
        categories.update(categories_row)
        width = 1
        for index, (current, nxt) in enumerate(zip(categories_row[:-1], categories_row[1:], strict=True)):
            a = age_row[index]
            count[current, nxt] += 1
            risk[index, a] += 1
            if current == nxt:
                width += 1
            else:
                completed[width] += 1
                switches[index, a] += 1
                width = 1
        censored[width] += 1
    total = sum(categories.values())
    return {
        "ticket_count": total,
        "category_count": [categories[i] for i in range(5)],
        "category_share": [categories[i] / total for i in range(5)],
        "initial_category_count": [starts[i] for i in range(5)],
        "category_transition_count": [[count[i, j] for j in range(5)] for i in range(5)],
        "at_risk_by_position_and_age": [[risk[t, a] for a in (1, 2, 3)] for t in range(15)],
        "switch_by_position_and_age": [[switches[t, a] for a in (1, 2, 3)] for t in range(15)],
        "completed_run_length_count": [completed[n] for n in range(1, 17)],
        "right_censored_run_length_count": [censored[n] for n in range(1, 17)],
    }


def transition_row(flow, current, hazard=0.3):
    if flow == "directed":
        offsets = (0.7, 0.21, 0.03, 0.03, 0.03)
        return [offsets[(nxt - current) % 5] for nxt in range(5)]
    return [1 - hazard if nxt == current else hazard / 4 for nxt in range(5)]


def finite_age_weights():
    weights = [(1.0, 0.0, 0.0)]
    for _ in range(15):
        first, second, capped = weights[-1]
        weights.append((first / 6 + second / 4 + capped * (5 / 12),
                        first * (5 / 6), second * (3 / 4) + capped * (7 / 12)))
    return weights


def transition_evidence():
    tables = {}
    for flow in FLOWS:
        states = [[c, a] for c in range(5) for a in (1, 2, 3)] if flow == "capped_age" else list(range(5))
        if flow == "capped_age":
            matrix = []
            for c, a in states:
                h = HAZARDS[a - 1]
                matrix.append([h / 4 if other != c and nxt == 1 else
                               1 - h if other == c and nxt == min(a + 1, 3) else 0
                               for other, nxt in states])
            stationary = [[0.3 / 5, 0.25 / 5, 0.45 / 5][a - 1] for _, a in states]
            initial = [0.2 if a == 1 else 0 for _, a in states]
            duration = 1 + (5 / 6) + (5 / 6) * (3 / 4) / (5 / 12)
        else:
            matrix = [transition_row(flow, c) for c in states]
            stationary = initial = [0.2] * 5
            duration = 1 / 0.3
        dense = np.array(matrix)
        residual = float(np.max(np.abs(dense.T @ np.array(stationary) - stationary)))
        require(np.all((dense >= 0) & (dense <= 1)) and np.allclose(dense.sum(1), 1),
                "Invalid probability boundaries or row sum")
        reach = dense > 0
        require(np.diag(reach).any(), "Transition chain has no self-loop")
        for k in range(len(states)):
            reach |= reach[:, k, None] & reach[None, k, :]
        require(reach.all() and residual < 1e-12, "Invalid reachability or stationary weights")
        tables[flow] = {"states": states, "matrix": matrix, "initial": initial, "stationary": stationary,
                        "stationary_residual_max": residual, "mean_run_length": duration}
    return {"flows": tables,
            "age_matrix": [[1 / 6, 5 / 6, 0], [1 / 4, 0, 3 / 4], [5 / 12, 0, 7 / 12]],
            "age_hazard": list(HAZARDS), "age_weights_by_position": [list(w) for w in finite_age_weights()]}


def exact_row(flow, current, position, age, weights):
    if flow != "capped_age":
        row = transition_row(flow, current)
        return row, row
    clock_hazard = sum(w * h for w, h in zip(weights[position], HAZARDS, strict=True))
    return transition_row(flow, current, clock_hazard), transition_row(flow, current, HAZARDS[age - 1])


def analytical(flow, weights):
    result = {k: [] for k in PREDICTION_METRICS}
    for t in range(15):
        q0, _ = exact_row(flow, 0, t, 1, weights)
        conditions = [(1.0, q0)]
        if flow == "capped_age":
            conditions = [(weight, transition_row(flow, 0, h))
                          for weight, h in zip(weights[t], HAZARDS, strict=True)]
        result["q0_log_loss"].append(-sum(q * math.log(q) for q in q0))
        result["qH_log_loss"].append(-sum(w * sum(p * math.log(p) for p in row) for w, row in conditions))
        result["q0_brier"].append(1 - sum(q * q for q in q0))
        result["qH_brier"].append(sum(w * (1 - sum(p * p for p in row)) for w, row in conditions))
        result["q0_accuracy"].append(max(q0))
        result["qH_accuracy"].append(sum(w * max(row) for w, row in conditions))
        result["log_loss_gain"].append(
            sum(w * sum(p * math.log(p / q) for p, q in zip(row, q0, strict=True))
                for w, row in conditions))
    return {"by_position": result, "mean": {k: sum(v) / len(v) for k, v in result.items()}}


def history_counterexample(weights):
    histories = ([0, 0, 0], [0, 1, 0])
    ages = []
    for history in histories:
        a = 1
        for previous, current in zip(history[:-1], history[1:], strict=True):
            a = min(a + 1, 3) if previous == current else 1
        ages.append(a)
    first, second = [exact_row("capped_age", 0, 2, age, weights) for age in ages]
    directed = [exact_row("directed", 0, 2, age, weights) for age in ages]
    require(first[0] == second[0] and directed[0] == directed[1] and
            math.isclose(first[1][0], 7 / 12) and math.isclose(second[1][0], 5 / 6) and
            all(int(np.argmax(q)) == 0 for pair in (first, second) for q in pair),
            "Two legal office histories do not exhibit the planned causal distinction")
    return {"histories": [[CATEGORIES[code] for code in history] for history in histories],
            "clock": 3, "capped_age_q0": first[0], "capped_age_qH": [first[1], second[1]],
            "directed_qH": directed[0][1], "argmax_category": "expense"}


def counts_for(track):
    counts = np.zeros((15, 3, 5), dtype=np.int64)
    for cats, ages in zip(track["category"], track["age"], strict=True):
        for t in range(15):
            counts[t, ages[t] - 1, (cats[t + 1] - cats[t]) % 5] += 1
    return counts


def empirical_row(counts, pooled, current, t, a):
    coarse = pooled[t]
    fine = counts[t, a - 1]
    if fine.sum() == 0:
        fine = coarse
    row0, rowh = [], []
    for target in range(5):
        offset = (target - current) % 5
        row0.append((coarse[offset] + 0.5) / (coarse.sum() + 2.5))
        rowh.append((fine[offset] + 0.5) / (fine.sum() + 2.5))
    return row0, rowh


def predict_file(path, flow, seed, track, weights, counts=None, mutation=None):
    keys = ("next_category", "q0", "qH", "q0_log_loss", "qH_log_loss", "q0_brier", "qH_brier",
            "q0_correct", "qH_correct")
    saved = arrays(path, keys)
    category = track["category"]
    age = track["age"]
    outcomes = category[:, 1:]
    same_array(saved["next_category"], outcomes, f"{path.name} prediction target")
    probability_shape = (*outcomes.shape, 5)
    for label in ("q0", "qH"):
        if saved[label].shape != probability_shape:
            raise Mismatch(f"{path.name} {label} shape", probability_shape, saved[label].shape)
    if mutation is not None:
        current = category[0, 0]
        original = saved["q0"][0, 0].copy()
        changed = np.full(5, 0.075)
        changed[current] = 0.7
        saved["q0"][0, 0] = changed
        mutation.update({
            "type": "stationary-clock", "key": [flow, "holdout", seed, 0, 1], "current_class": int(current),
            "original_q0": original.tolist(), "mutated_q0": changed.tolist(),
            "source_sha256": digest(path), "original_row_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
            "mutated_row_sha256": hashlib.sha256(changed.tobytes()).hexdigest(),
            "same_top1": bool(np.argmax(original) == np.argmax(changed)),
        })
    pooled = counts.sum(axis=1) if counts is not None else None
    totals = dict.fromkeys(PREDICTION_METRICS, 0.0)
    recomputed = {
        f"{label}_{measure}": np.empty(outcomes.shape, dtype=dtype)
        for label in ("q0", "qH")
        for measure, dtype in (("log_loss", np.float64), ("brier", np.float64), ("correct", np.bool_))
    }
    for e, t in np.ndindex(outcomes.shape):
        current, a, target = int(category[e, t]), int(age[e, t]), int(outcomes[e, t])
        if counts is None:
            q0, qh = exact_row(flow, current, t, a, weights)
            require(int(np.argmax(q0)) == current and int(np.argmax(qh)) == current, "Exact argmax changed")
        else:
            q0, qh = empirical_row(counts, pooled, current, t, a)
        for label, row in (("q0", q0), ("qH", qh)):
            actual = saved[label][e, t]
            for j in (current, *(k for k in range(5) if k != current)):
                if not math.isclose(float(actual[j]), float(row[j]), abs_tol=1e-12, rel_tol=0):
                    raise Mismatch(label, float(row[j]), float(actual[j]), [flow, "holdout", seed, e, t + 1])
            nll = -math.log(row[target])
            brier = sum((p - int(j == target)) ** 2 for j, p in enumerate(row))
            correct = int(np.argmax(row)) == target
            for suffix, value in (("log_loss", nll), ("brier", brier), ("correct", correct)):
                recomputed[f"{label}_{suffix}"][e, t] = value
            totals[f"{label}_log_loss"] += nll
            totals[f"{label}_brier"] += brier
            totals[f"{label}_accuracy"] += correct
        totals["log_loss_gain"] += math.log(qh[target] / q0[target])
    for key, expected in recomputed.items():
        same_array(saved[key], expected, f"{path.name} {key}", 1e-12)
    return {"target_count": outcomes.size, **{key: total / outcomes.size for key, total in totals.items()}}


def prototypes():
    observations = np.zeros((5, 2, 64), dtype=np.float32)
    for i in range(5):
        observations[i, 0, i * 8:i * 8 + 8] = 1
        observations[i, 1, 64 - (i + 1) * 4:] = 1
    return observations, np.identity(5, dtype=np.float32)


def office_agent(policy, seed, signals, labels):
    configuration = Config()
    configuration.device = "cpu"
    configuration.antijam_list = list(DESKS)
    configuration.K_epochs = 3
    configuration.minibatch_size = 8
    torch.manual_seed(seed)
    model = PPOAgent((2, 64), 5, configuration, continuous_action=False, input_mode=INPUT_MODES[policy])
    model.feature_extractor.eval()
    with torch.no_grad():
        model.feature_extractor(torch.tensor(signals[:1]), torch.tensor(labels[:1]))
    if policy == "CPPO":
        model.optimizer.add_param_group({"params": list(model.feature_extractor.fc.parameters())})
    return model


@torch.no_grad()
def replay_probabilities(agent, signals, labels):
    x = agent.feature_extractor(torch.tensor(signals), torch.tensor(labels))
    distribution, _, _ = agent.actor(x)
    return distribution.probs.numpy()


def feature_sha(agent):
    if agent.input_mode == INPUT_MODES["Standard PPO"]:
        return None
    state = agent.feature_extractor.fc.state_dict()
    contents = b"".join(tensor.numpy().tobytes() for tensor in state.values())
    return hashlib.sha256(contents).hexdigest()


def fit_verification(folder, flow, policy, init_seed, path_seed, track, signals, labels):
    with torch.no_grad():
        model = office_agent(policy, init_seed, signals, labels)
        initial = replay_probabilities(model, signals, labels)
        initial_feature = feature_sha(model)
    ckpt = torch.load(folder / "agent.pt", map_location="cpu", weights_only=True)
    compare(ckpt["input_mode"], INPUT_MODES[policy], "checkpoint input mode")
    compare(ckpt["continuous_action"], False, "checkpoint action type")
    model.feature_extractor.load_state_dict(ckpt["feature_extractor"])
    model.actor.load_state_dict(ckpt["actor"])
    model.critic.load_state_dict(ckpt["critic"])
    model.optimizer.load_state_dict(ckpt["optimizer"])
    final = replay_probabilities(model, signals, labels)

    paths = track["category"]
    episodes = len(paths)
    raw = arrays(folder / "rollout.npz", ("action", "reward", "draw", "probability", "log_probability", "value"))
    draws = np.random.default_rng([init_seed, path_seed, episodes, 2]).random(paths.size, dtype=np.float32)
    require(raw["draw"].dtype == np.float32, "Action uniforms must retain their archival float32 precision")
    same_array(raw["draw"], draws.reshape(paths.shape), f"{folder.name} action uniforms")
    probability = raw["probability"]
    require(probability.shape == (*paths.shape, 5) and np.isfinite(probability).all() and
            np.all(probability >= 0) and np.allclose(probability.sum(axis=-1), 1, rtol=0, atol=1e-6),
            "Invalid rollout action probability")
    # Recover sampling from the recorded categorical distributions in pre-update model order.
    cumulative = np.cumsum(probability.astype(np.float64), axis=-1).astype(np.float32)
    action = np.minimum((cumulative < raw["draw"][..., None]).sum(axis=-1), 4)
    same_array(raw["action"], action, f"{folder.name} sampled action")
    reward = action == CORRECT_DESK[paths]
    same_array(raw["reward"], reward, f"{folder.name} rerouted reward")
    chosen = np.take_along_axis(probability, action[..., None], axis=-1).squeeze(-1)
    require(raw["log_probability"].shape == paths.shape and np.isfinite(raw["log_probability"]).all() and
            np.allclose(np.exp(raw["log_probability"]), chosen, rtol=3e-6, atol=2e-7) and
            raw["value"].shape == paths.shape and np.isfinite(raw["value"]).all(),
            "Invalid rollout action log-probability or value")
    # Check the first rollout against the seeded archive architecture in its training mode.
    initial_agent = office_agent(policy, init_seed, signals, labels)
    initial_agent.feature_extractor.train()
    for block in (slice(0, 8), slice(8, 16)):
        block_category = paths[0, block]
        pre_update = replay_probabilities(initial_agent, signals[block_category], labels[block_category])
        same_array(probability[0, block], pre_update, f"{folder.name} first rollout", 1e-7)

    rows = read_csv(folder / "updates.csv")
    compare(len(rows), episodes, f"{folder.name} update records")
    for e, row in enumerate(rows, start=1):
        for field, expected in (("episode", e), ("steps", e * 16), ("ppo_updates", e),
                                ("adam_updates", e * 6), ("reward_total", int(reward[e - 1].sum()))):
            compare(int(row[field]), expected, f"{folder.name} episode {e} {field}")
        require(math.isfinite(float(row["actor_loss"])) and math.isfinite(float(row["critic_loss"])),
                "Nonfinite training loss")
    adam = episodes * 6
    adam_state = model.optimizer.state
    compare(int(adam_state[model.actor.discrete_head.weight]["step"].item()), adam, "checkpoint Adam steps")
    projection_steps = []
    if policy == "CPPO":
        projection_steps = [int(adam_state[p]["step"].item()) for p in model.feature_extractor.fc.parameters()]
        compare(projection_steps, [adam, adam], "checkpoint CPPO projection steps")
        require(feature_sha(model) != initial_feature, "CPPO projection weights match initialization")
    stored = read_json(folder / "summary.json")
    require(isinstance(stored["seconds"], (int, float)) and math.isfinite(stored["seconds"]) and
            stored["seconds"] > 0, "Missing fit timing")
    expected = {"flow": flow, "policy": policy, "init_seed": init_seed, "path_seed": path_seed,
                "steps": paths.size, "episodes": episodes, "ppo_updates": episodes, "adam_updates": adam,
                "run_reward": float(reward.mean()), "last_1600_reward": float(reward.ravel()[-1600:].mean()),
                "truncated_rollouts": 0, "seconds": stored["seconds"], "projection_adam_steps": projection_steps,
                "projection_initial_sha256": initial_feature, "projection_final_sha256": feature_sha(model)}
    compare(stored, expected, f"{folder.name} fit summary")
    return expected, initial, final, reward


def routing_stats(category, picks, probability):
    counts_by_class = [[0, 0] for _ in range(5)]
    strata = {name: [0, 0] for name in ("first", "switch", "stay")}
    perfect, hits, expected_hits = 0, 0, []
    for e, t in np.ndindex(category.shape):
        c = category[e, t]
        correct_desk = CORRECT_DESK[c]
        hit = int(picks[e, t] == correct_desk)
        name = "first" if t == 0 else "stay" if c == category[e, t - 1] else "switch"
        strata[name][0] += 1
        strata[name][1] += hit
        counts_by_class[c][0] += 1
        counts_by_class[c][1] += hit
        expected_hits.append(float(probability[e, t, correct_desk]))
        hits += hit
        if t == 0:
            perfect += int(np.all(picks[e] == CORRECT_DESK[category[e]]))
    def share(name):
        count, hit = strata[name]
        return hit / count if count else None

    class_rates = [hit / n for n, hit in counts_by_class if n]
    return {"tickets": category.size, "hits": hits, "category_counts_and_hits": counts_by_class,
            "strata_counts_and_hits": strata, "perfect_episodes": perfect, "episodes": len(category),
            "greedy_hit": hits / category.size, "macro_hit": math.fsum(class_rates) / len(class_rates),
            "first_hit": share("first"), "switch_hit": share("switch"), "stay_hit": share("stay"),
            "greedy_perfect_episode": perfect / len(category),
            "expected_sample_reward": math.fsum(expected_hits) / category.size}


def route_file(path, policy, track, output_prob):
    data = arrays(path, ("action", "reward", "probability"))
    cats = track["category"]
    if output_prob is not None:
        probability = output_prob[cats]
        action = np.argmax(probability, axis=-1)
    else:
        action = np.array([[CORRECT_DESK[row[max(0, t - 1)] if policy == FIXED[1] else c]
                            for t, c in enumerate(row)] for row in cats])
        probability = np.eye(5)[action]
    reward = action == CORRECT_DESK[cats]
    same_array(data["probability"], probability, f"{path.name} checkpoint desk probability", 1e-7)
    same_array(data["action"], action, f"{path.name} desk action")
    same_array(data["reward"], reward, f"{path.name} desk reward")
    if policy == FIXED[0]:
        require(np.all(reward), "Direct category policy missed a ticket")
    if policy == FIXED[1]:
        same_array(reward, ~track["switched"], f"{path.name} delayed policy misses")
    return routing_stats(cats, action, probability)


def ranges(rows, keys, metrics):
    collected = defaultdict(list)
    for row in rows:
        collected[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, records in collected.items():
        entry = dict(zip(keys, group, strict=True))
        for field in metrics:
            values = [r[field] for r in records if r[field] is not None]
            if values:
                entry[field] = {"mean": math.fsum(values) / len(values), "min": min(values), "max": max(values),
                                "count": len(values)}
        result.append(entry)
    return result


def compare_paired_routes(data, rows):
    final = [r for r in rows if r["phase"] == "final"]
    pairing = keyed(final, ("flow", "policy", "path_seed", "holdout_seed"), "final office scores")
    contrasts = []
    for init in final:
        flow, policy, seed, holdout = (init[k] for k in ("flow", "policy", "path_seed", "holdout_seed"))
        keys = {"flow": flow, "policy": policy, "path_seed": seed, "holdout_seed": holdout}
        comparisons = {}
        if flow != "symmetric":
            comparisons[f"{flow} minus symmetric"] = pairing["symmetric", policy, seed, holdout]
        if policy == "CPPO":
            comparisons["CPPO minus Standard PPO"] = pairing[flow, "Standard PPO", seed, holdout]
        for label, comparison in comparisons.items():
            deltas = {k: None if init[k] is None or comparison[k] is None else init[k] - comparison[k]
                      for k in ROUTING_METRICS}
            contrasts.append({**keys, "contrast": label, **deltas})
    level_keys = ("flow", "policy", "holdout_seed")
    compare_records(data["levels"], ranges(final, level_keys, ROUTING_METRICS), level_keys, "routing stability")
    compare_records(data["contrasts"], contrasts, (*level_keys, "path_seed", "contrast"), "routing contrasts")
    group_keys = (*level_keys, "contrast")
    compare_records(data["contrast_stability"], ranges(contrasts, group_keys, ROUTING_METRICS), group_keys,
                    "routing contrast stability")


def archive_records(root):
    records = []
    for pair in range(3):
        location = ARCHIVE / f"pair-{pair}"
        evidence = [location / p for p in ("config.json", "final.csv", "checkpoints.csv", "actual-rewards.npz")]
        rows = [r for r in read_csv(root / location / "final.csv") if r["update_interval"] == "16"]
        require(len(rows) == 2, "Office archive is missing a planned interval-16 comparison")
        records.append({"pair": pair, "archive_interval": 16,
                        "sources": {p.as_posix(): digest(root / p) for p in evidence}, "archived_rows": rows})
    return records


def archive_parity(root, historical, policy, fit, reward, holdout_paths, probability):
    init, path = fit["init_seed"], fit["path_seed"]
    pair, old = next((group["pair"], record) for group in historical for record in group["archived_rows"]
                     if (record["model"], int(record["initialization_seed"]), int(record["path_seed"]))
                     == (policy, init, path))
    with np.load(root / ARCHIVE / f"pair-{pair}" / "actual-rewards.npz", allow_pickle=False) as saved:
        past_reward = saved[f"{INPUT_MODES[policy]}-16"]
    same_shape = past_reward.shape == reward.ravel().shape
    require(same_shape, "The symmetric replay is not on the archival budget")
    different = sum(a != b for a, b in zip(past_reward.tolist(), reward.ravel().tolist(), strict=True))
    probabilities = probability[holdout_paths]
    stats = routing_stats(holdout_paths, probabilities.argmax(axis=-1), probabilities)
    fields = {k: stats[k] for k in ("greedy_hit", "macro_hit", "switch_hit", "stay_hit",
                                   "greedy_perfect_episode", "expected_sample_reward")}
    for field in ("steps", "ppo_updates", "adam_updates"):
        fields[field] = fit[field]
    fields["rollout_mean_reward"] = float(reward.mean())
    fields["last_1600_mean_reward"] = float(reward.ravel()[-1600:].mean())
    return {"archive_pair": pair, "archive_interval": 16, "policy": policy, "init_seed": init, "path_seed": path,
            "rollout_reward_mismatches": different,
            "metrics": {k: {"archived": float(old[k]), "current": v, "difference": v - float(old[k])}
                        for k, v in fields.items()}}


def run_audit(workflow, directory, stage, sources, mutation=None):
    train_episodes, pairs, heldout_episodes, holdout_seeds = seed_schedule(stage)
    plan = workflow.approved()
    expected_meta = {
        **workflow.context(), "stage": stage, "producer": PRODUCER, "plan_sha256": plan, "flows": list(FLOWS),
        "policies": [*INPUT_MODES, *FIXED], "tickets": list(CATEGORIES), "desks": list(DESKS),
        "correct_desk_index": CORRECT_DESK.tolist(), "episode_length": 16, "update_interval": 16,
        "minibatch": 8, "ppo_epochs": 3, "device": "cpu", "torch_threads": 1, "modes": INPUT_MODES,
        "continuous_action": False, "train_episodes": train_episodes,
        "train_pairs": [list(pair) for pair in pairs], "heldout_episodes": heldout_episodes,
        "heldout_seeds": list(holdout_seeds), "sources": {p: sources[p] for p in RUNNER_SOURCES},
        "rng": {"train": ["path_seed", train_episodes, 1], "action": ["init_seed", "path_seed", train_episodes, 2],
                "holdout": "bare holdout seed", "action_draw_dtype": "float32"},
        "ppo_parameters": {"lr": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "eps_clip": 0.2, "entropy_coef": 0.01,
                           "value_clip": True, "value_clip_eps": 0.2, "max_grad_norm": 0.5,
                           "conv_out_dim": 256, "fc_hidden_dim": 128},
    }
    metadata = read_json(directory / "metadata.json")
    compare({k: metadata[k] for k in expected_meta}, expected_meta, "run metadata")
    require(bool(metadata["argv"]) and set(metadata["versions"]) == {"python", "numpy", "torch", "matplotlib"},
            "Missing executable command or dependency versions")
    transitions = transition_evidence()
    compare(read_json(directory / "transitions.json"), transitions, "transition evidence")
    weights = finite_age_weights()
    analytic = {flow: analytical(flow, weights) for flow in FLOWS}
    gains = analytic["capped_age"]["by_position"]["log_loss_gain"]
    require(gains[0] == 0 and all(g > 0 for g in gains[1:]) and
            analytic["directed"]["mean"]["q0_log_loss"] < analytic["symmetric"]["mean"]["q0_log_loss"],
            "Analytical clock and directed-flow expectations failed")
    history_example = history_counterexample(weights)
    historical = archive_records(workflow.root)
    compare(read_json(directory / "historical.json"), historical, "historical evidence")
    signal, label = prototypes()
    stored = arrays(directory / "prototypes.npz", ("signal", "onehot"))
    same_array(stored["signal"], signal, "office signal prototypes")
    same_array(stored["onehot"], label, "office category one-hot prototypes")

    track_banks, track_rows = {}, []
    splits = [("holdout", s, s, heldout_episodes) for s in holdout_seeds]
    splits += [("train", p, [p, train_episodes, 1], train_episodes) for _, p in pairs]
    for split, seed, entropy, episodes in splits:
        for flow in FLOWS:
            name = f"{flow}--{split}-{seed}.npz"
            saved = arrays(directory / "tracks" / name, ("category", "age", "switched", "terminal"))
            reference = references(flow, entropy, episodes)
            for key, value in reference.items():
                same_array(saved[key], value, f"{name} {key}")
            if flow == "symmetric":
                archival = archived_tickets(np.random.default_rng(entropy), episodes)
                same_array(archival, reference["category"], f"{name} archived generator")
            if flow == "directed":
                symmetric = track_banks["symmetric", split, seed]
                same_array(reference["category"][:, 0], symmetric["category"][:, 0], f"{name} paired first class")
                same_array(reference["switched"], symmetric["switched"], f"{name} paired switch mask")
            track_banks[flow, split, seed] = reference
            track_rows.append({"flow": flow, "partition": split, "seed": seed, **observed_tracks(reference)})
    compare_records(read_json(directory / "track_statistics.json"), track_rows, ("flow", "partition", "seed"),
                    "trajectory summary")

    prediction_rows = []
    for flow in FLOWS:
        for s in holdout_seeds:
            selected = mutation if flow == "capped_age" and s == holdout_seeds[0] else None
            track = track_banks[flow, "holdout", s]
            filename = directory / "predictions" / f"{flow}--exact--{s}.npz"
            scores = predict_file(filename, flow, s, track, weights, mutation=selected)
            prediction_rows.append({"flow": flow, "method": "exact", "path_seed": None, "holdout_seed": s,
                                    "training_targets": None, **scores})
        for _, path_seed in pairs:
            counts = counts_for(track_banks[flow, "train", path_seed])
            name = directory / "predictions" / f"{flow}--counts--{path_seed}.npz"
            same_array(arrays(name, ("counts",))["counts"], counts, f"{flow} frequency counts {path_seed}")
            for s in holdout_seeds:
                filename = directory / "predictions" / f"{flow}--frequency--{path_seed}--{s}.npz"
                scores = predict_file(filename, flow, s, track_banks[flow, "holdout", s], weights, counts)
                prediction_rows.append({"flow": flow, "method": "frequency", "path_seed": path_seed,
                                        "holdout_seed": s, "training_targets": int(counts.sum()), **scores})
    predictive = read_json(directory / "predictive.json")
    compare(predictive["analytical"], analytic, "analytical prediction summary")
    compare_records(predictive["heldout"], prediction_rows, ("flow", "method", "path_seed", "holdout_seed"),
                    "held-out prediction summary")
    frequency = [r for r in prediction_rows if r["method"] == "frequency"]
    compare_records(predictive["frequency_stability"], ranges(frequency, ("flow", "holdout_seed"), PREDICTION_METRICS),
                    ("flow", "holdout_seed"), "frequency model stability")
    for s in holdout_seeds:
        exact = {r["flow"]: r for r in prediction_rows if r["method"] == "exact" and r["holdout_seed"] == s}
        compare(exact["directed"]["q0_accuracy"], exact["symmetric"]["q0_accuracy"], "paired exact top-1")
        for flow in FLOWS:
            compare(exact[flow]["q0_accuracy"], exact[flow]["qH_accuracy"], f"{flow} two exact top-1")
            if flow != "capped_age":
                compare(exact[flow]["log_loss_gain"], 0.0, f"{flow} two exact probability scores")

    torch.set_num_threads(1)
    training_rows, routing_rows, replayed = [], [], []
    for flow in FLOWS:
        holdouts = {s: track_banks[flow, "holdout", s] for s in holdout_seeds}
        for init, path in pairs:
            for policy in INPUT_MODES:
                slug = policy.lower().replace(" ", "-")
                folder = directory / "fits" / f"{flow}--{slug}--{path}"
                summary, initial, final, reward = fit_verification(
                    folder, flow, policy, init, path, track_banks[flow, "train", path], signal, label)
                training_rows.append(summary)
                for stage_name, probability in (("initial", initial), ("final", final)):
                    for s, track in holdouts.items():
                        source = directory / "routes" / f"{flow}--{slug}--{path}--{s}--{stage_name}.npz"
                        stats = route_file(source, policy, track, probability)
                        routing_rows.append({"flow": flow, "policy": policy, "path_seed": path, "init_seed": init,
                                             "holdout_seed": s, "phase": stage_name, **stats})
                if flow == "symmetric" and stage == "formal":
                    all_heldout = np.concatenate([track["category"] for track in holdouts.values()])
                    replayed.append(archive_parity(workflow.root, historical, policy, summary, reward, all_heldout, final))
        for policy in FIXED:
            slug = policy.lower().replace(" ", "-")
            for s, track in holdouts.items():
                source = directory / "routes" / f"{flow}--{slug}--None--{s}--fixed.npz"
                stats = route_file(source, policy, track, None)
                routing_rows.append({"flow": flow, "policy": policy, "path_seed": None, "init_seed": None,
                                     "holdout_seed": s, "phase": "fixed", **stats})
    if stage == "formal":
        compare_records(read_json(directory / "symmetric_archive_comparison.json"), replayed,
                        ("policy", "init_seed", "path_seed"), "interval-16 symmetric archive comparisons")
    compare_records(read_json(directory / "training.json"), training_rows, ("flow", "policy", "path_seed"),
                    "training summary")
    compare_records(read_json(directory / "routing.json"), routing_rows,
                    ("flow", "policy", "path_seed", "holdout_seed", "phase"), "routing summary")
    compare_paired_routes(read_json(directory / "routing_pairs.json"), routing_rows)
    timing = read_json(directory / "timing.json")
    fit_seconds = math.fsum(r["seconds"] for r in training_rows)
    compare(timing["fitting_seconds"], fit_seconds, "total fitting time")
    estimate = fit_seconds * (600 / 16) * 3 if stage == "smoke" else None
    compare(timing["estimated_formal_fit_seconds"], estimate, "formal timing estimate")
    require(timing["elapsed_seconds"] >= fit_seconds and timing["generation_and_review_reserve_seconds"] > 0,
            "Wall and review timing missing")
    plot_names = ("prediction-probability-scores.png", "prediction-accuracy.png", "routing-hit.png",
                  "training-reward.png")
    for name in plot_names:
        require((directory / "plots" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Missing plot {name}")
    return {"trajectory_banks": len(track_rows), "fit_count": len(training_rows),
            "training_interactions": sum(r["steps"] for r in training_rows),
            "prediction_records": len(prediction_rows), "routing_records": len(routing_rows),
            "total_exact_test_targets": sum(r["target_count"] for r in prediction_rows if r["method"] == "exact"),
            "two_histories": history_example,
            "capped_age_theoretical_log_loss_gain": analytic["capped_age"]["mean"]["log_loss_gain"],
            "estimated_formal_fit_seconds": estimate, "symmetric_archive_comparison": replayed}


def manifest_for(workflow, directory, stage):
    run_path = workflow.root / workflow.run_dir
    require(directory.is_relative_to(run_path) and directory != run_path, "Input must be in this run")
    source = directory / "manifest.json"
    manifest = read_json(source)
    expected = {**workflow.context(), "stage": stage, "producer": PRODUCER, "plan_sha256": workflow.approved()}
    compare({k: manifest[k] for k in expected}, expected, "manifest identity")
    actual_files = {p.relative_to(directory).as_posix(): digest(p)
                    for p in directory.rglob("*") if p.is_file() and p != source}
    compare(actual_files, manifest["files"], "manifest files")
    subjects = {(directory / f).relative_to(workflow.root).as_posix(): sha for f, sha in actual_files.items()}
    relative_source = source.relative_to(workflow.root).as_posix()
    manifest_ref = workflow.artifact(relative_source, in_run=True)
    subjects[relative_source] = manifest_ref["sha256"]
    return manifest_ref, subjects


def verify(workflow, directory, stage, reviewer, counterexample_name, counter_file):
    reviewer_role, reviewer_id = identity(reviewer)
    require(reviewer_role == "critic" and reviewer_id != identity(PRODUCER)[1],
            "Use the identity of a Critic distinct from the Executor")
    manifest, subjects = manifest_for(workflow, directory, stage)
    implementation = {name: digest(workflow.root / name) for name in (*RUNNER_SOURCES, VERIFIER_SOURCE)}
    record = {
        **workflow.context(), "plan_sha256": workflow.approved(), "stage": "smoke" if stage == "smoke" else "run",
        "experiment_stage": stage, "producer": PRODUCER, "reviewer": reviewer, "feedback_id": None,
        "checks": CHECKS, "subjects": subjects, "manifest": manifest, "implementation_sha256": implementation,
    }
    mutation = {} if counterexample_name else None
    try:
        computed = run_audit(workflow, directory, stage, implementation, mutation)
        if mutation is not None:
            raise Mismatch("counterexample", "Rejected stationary clock row", "The changed row was accepted")
        if stage == "smoke":
            reference, failure = workflow.review(counter_file.relative_to(workflow.root), "smoke", verdict="FAIL")
            require(failure["reviewer"] == reviewer and failure["producer"] == PRODUCER and
                    failure["subjects"] == subjects and failure["implementation_sha256"] == implementation and
                    failure["plan_sha256"] == record["plan_sha256"] and failure["counterexample"]["same_top1"] and
                    len(failure["errors"]) == 1 and failure["errors"][0]["key"] == ["capped_age", "holdout", 19101, 0, 1]
                    and failure["errors"][0]["field"] == "q0" and failure["errors"][0]["actual"] == 0.7
                    and math.isclose(failure["errors"][0]["expected"], 5 / 6),
                    "Run the independent stationary-clock counterexample on these exact smoke bytes first")
            record["counterexample_evidence"] = reference
        record.update(verdict="PASS", observed=computed, errors=[])
    except Mismatch as error:
        record.update(verdict="FAIL", errors=[error.details])
    except WorkflowError as error:
        record.update(verdict="FAIL", errors=[{"field": "audit condition", "message": str(error)}])
    if mutation is not None:
        record["counterexample"] = mutation
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--reviewer", required=True, help="Native Critic identity, in critic/<agent_id> form")
    parser.add_argument("--counterexample", choices=("stationary-clock",))
    parser.add_argument("--counterexample-evidence", type=Path,
                        help="Default for the clean smoke review is smoke-counterexample.json beside its report")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        workflow = Workflow(Path.cwd())
        source = args.input_dir.resolve()
        target = args.report.resolve()
        boundary = workflow.root / workflow.run_dir
        require(target.is_relative_to(boundary) and not target.is_relative_to(source),
                "Write the review beside the immutable run artifacts")
        require(args.counterexample is None or args.stage == "smoke", "The counterexample uses the smoke evidence")
        counter_file = (args.counterexample_evidence or target.with_name("smoke-counterexample.json")).resolve()
        require(counter_file.is_relative_to(boundary), "Counterexample review must belong to this run")
        verdict = verify(workflow, source, args.stage, args.reviewer, args.counterexample, counter_file)
        write_json(target, verdict)
        print(json.dumps({"report": target.relative_to(workflow.root).as_posix(), "verdict": verdict["verdict"],
                          "errors": verdict["errors"]}, indent=2, allow_nan=False))
        if verdict["verdict"] == "FAIL":
            parser.exit(1)
    except (WorkflowError, OSError, ValueError, KeyError, TypeError, Mismatch, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
