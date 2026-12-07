"""Run the approved paired office-ticket simulation."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
import torch

from results.decision_training.office_600ep import run_project_models as archive
from rl_framework.config import Config
from rl_framework.utils import RolloutBuffer
from scripts.agent_workflow import Workflow, WorkflowError, digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS, position_masks, tickets, write_csv


FLOWS = ("symmetric", "directed", "capped_age")
MODES = dict(archive.MODES)
POLICIES = (*MODES, "Current category", "One-ticket delay")
PRODUCER = "executor/markov_executor"
INTERVAL = 16
HAZARDS = np.array([1 / 6, 1 / 4, 5 / 12])
AGE_STATIONARY = np.array([3 / 10, 1 / 4, 9 / 20])
ARCHIVE_DIR = Path("results/decision_training/office_600ep")
RUNNER_INPUTS = (
    "scripts/office_markov_dynamics.py",
    "scripts/plot_office_markov_dynamics.py",
    "scripts/benchmark_ticket_routing.py",
    (ARCHIVE_DIR / "run_project_models.py").as_posix(),
    "rl_framework/config.py",
    "rl_framework/ppo_agent.py",
    "rl_framework/utils.py",
)
REVIEW_INPUTS = (*RUNNER_INPUTS, "scripts/verify_office_markov_dynamics.py")
SCHEDULE = {
    "smoke": (16, ((142, 11701),), 16, (19101,)),
    "formal": (600, ((42, 1701), (43, 1702), (44, 1703)), 64, (9101, 9102, 9103)),
}
RESERVE_SECONDS = 180


def flow_paths(flow, seed, episodes):
    rng = np.random.default_rng(seed)
    if flow == "symmetric":
        return tickets(rng, episodes)
    result = np.empty((episodes, LENGTH), dtype=np.int64)
    result[:, 0] = rng.integers(len(TICKETS), size=episodes)
    age = np.ones(episodes, dtype=np.int64)
    for t in range(1, LENGTH):
        u = rng.random(episodes)
        offset = rng.integers(1, len(TICKETS), size=episodes)
        if flow == "directed":
            move = u >= 0.7
            offset = np.where(u < 0.88, 1, offset)
        else:
            move = u >= 1 - HAZARDS[age - 1]
        result[:, t] = (result[:, t - 1] + np.where(move, offset, 0)) % len(TICKETS)
        age = np.where(move, 1, np.minimum(age + 1, 3))
    return result


def track_fields(paths):
    switched, _ = position_masks(paths)
    age = np.ones_like(paths)
    for t in range(1, LENGTH):
        age[:, t] = np.where(switched[:, t], 1, np.minimum(age[:, t - 1] + 1, 3))
    done = np.zeros_like(switched)
    done[:, -1] = True
    return {"category": paths, "age": age, "switched": switched, "terminal": done}


def track_statistics(track):
    paths, age, switched = (track[name] for name in ("category", "age", "switched"))
    counts = np.zeros((5, 5), dtype=int)
    np.add.at(counts, (paths[:, :-1], paths[:, 1:]), 1)
    at_risk = np.column_stack([(age[:, :-1] == a).sum(axis=0) for a in (1, 2, 3)])
    changes = np.column_stack([((age[:, :-1] == a) & switched[:, 1:]).sum(axis=0) for a in (1, 2, 3)])
    complete = np.zeros(LENGTH + 1, dtype=int)
    censored = np.zeros_like(complete)
    for row in switched:
        boundaries = np.r_[0, np.flatnonzero(row), LENGTH]
        lengths = np.diff(boundaries)
        np.add.at(complete, lengths[:-1], 1)
        censored[lengths[-1]] += 1
    return {
        "ticket_count": int(paths.size),
        "category_count": np.bincount(paths.ravel(), minlength=5).tolist(),
        "category_share": (np.bincount(paths.ravel(), minlength=5) / paths.size).tolist(),
        "initial_category_count": np.bincount(paths[:, 0], minlength=5).tolist(),
        "category_transition_count": counts.tolist(),
        "at_risk_by_position_and_age": at_risk.tolist(),
        "switch_by_position_and_age": changes.tolist(),
        "completed_run_length_count": complete[1:].tolist(),
        "right_censored_run_length_count": censored[1:].tolist(),
    }


def class_transition(current, hazard):
    hazard = np.asarray(hazard)
    probability = np.broadcast_to(hazard[..., None] / 4, (*current.shape, 5)).copy()
    np.put_along_axis(probability, current[..., None], (1 - hazard)[..., None], axis=-1)
    return probability


def transition_manifest():
    age_matrix = np.array([[HAZARDS[0], 1 - HAZARDS[0], 0],
                           [HAZARDS[1], 0, 1 - HAZARDS[1]],
                           [HAZARDS[2], 0, 1 - HAZARDS[2]]])
    age_weights = np.array([np.array([1, 0, 0]) @ np.linalg.matrix_power(age_matrix, t)
                            for t in range(LENGTH)])
    tables = {}
    for flow in FLOWS:
        symmetric = class_transition(np.arange(5), np.full(5, 0.3))
        if flow == "directed":
            matrix = np.full((5, 5), 0.03)
            matrix[np.arange(5), (np.arange(5) + 1) % 5] = 0.21
            np.fill_diagonal(matrix, 0.7)
        elif flow == "capped_age":
            matrix = np.zeros((15, 15))
            for c, a in np.ndindex(5, 3):
                matrix[3 * c + a, np.arange(5) * 3] = HAZARDS[a] / 4
                matrix[3 * c + a, 3 * c] = 0
                matrix[3 * c + a, 3 * c + min(a + 1, 2)] = 1 - HAZARDS[a]
        else:
            matrix = symmetric
        stationary = np.tile(AGE_STATIONARY / 5, 5) if flow == "capped_age" else np.full(5, 0.2)
        initial = np.tile([0.2, 0, 0], 5) if flow == "capped_age" else stationary
        tables[flow] = {
            "states": [[c, a] for c in range(5) for a in (1, 2, 3)] if flow == "capped_age" else list(range(5)),
            "matrix": matrix.tolist(),
            "initial": initial.tolist(),
            "stationary": stationary.tolist(),
            "stationary_residual_max": float(np.max(np.abs(stationary @ matrix - stationary))),
            "mean_run_length": 10 / 3,
        }
    return {
        "flows": tables, "age_matrix": age_matrix.tolist(),
        "age_hazard": HAZARDS.tolist(), "age_weights_by_position": age_weights.tolist(),
    }


def exact_predictions(flow, paths, age, transitions):
    current = paths[:, :-1]
    if flow != "capped_age":
        probability = np.asarray(transitions["flows"][flow]["matrix"])[current]
        return probability, probability.copy()
    clock_weights = np.asarray(transitions["age_weights_by_position"])[:-1]
    current_hazards = np.broadcast_to(clock_weights @ HAZARDS, current.shape)
    return class_transition(current, current_hazards), class_transition(current, HAZARDS[age[:, :-1] - 1])


def analytic_prediction(flow, transitions):
    model = transitions["flows"][flow]
    if flow != "capped_age":
        probabilities = np.asarray(model["matrix"])[0]
        nll = np.full(LENGTH - 1, -probabilities @ np.log(probabilities))
        brier = np.full(LENGTH - 1, 1 - probabilities @ probabilities)
        accuracy = np.full(LENGTH - 1, 0.7)
        history_nll, history_brier = nll, brier
        gain = np.zeros(LENGTH - 1)
    else:
        weights = np.asarray(transitions["age_weights_by_position"])[:-1]
        q_age = class_transition(np.zeros(3, dtype=int), HAZARDS)
        q_clock = class_transition(np.zeros(LENGTH - 1, dtype=int), weights @ HAZARDS)
        nll = -(q_clock * np.log(q_clock)).sum(axis=1)
        brier = 1 - (q_clock ** 2).sum(axis=1)
        history_nll = weights @ (-(q_age * np.log(q_age)).sum(axis=1))
        history_brier = weights @ (1 - (q_age ** 2).sum(axis=1))
        accuracy = q_clock[:, 0]
        gain = (weights * (q_age[None] * np.log(q_age[None] / q_clock[:, None])).sum(axis=2)).sum(axis=1)
    positions = {
        "q0_log_loss": nll, "qH_log_loss": history_nll, "q0_brier": brier,
        "qH_brier": history_brier, "q0_accuracy": accuracy, "qH_accuracy": accuracy,
        "log_loss_gain": gain,
    }
    return {"by_position": {k: x.tolist() for k, x in positions.items()},
            "mean": {k: float(x.mean()) for k, x in positions.items()}}


def frequency_counts(track):
    paths, age = track["category"], track["age"][:, :-1]
    offsets = (paths[:, 1:] - paths[:, :-1]) % 5
    positions = np.broadcast_to(np.arange(LENGTH - 1), offsets.shape)
    counts = np.zeros((LENGTH - 1, 3, 5), dtype=int)
    np.add.at(counts, (positions, age - 1, offsets), 1)
    return counts


def learned_predictions(paths, age, counts):
    current = paths[:, :-1]
    positions = np.broadcast_to(np.arange(LENGTH - 1), current.shape)
    pooled = counts.sum(axis=1)
    q0 = (pooled + 0.5) / (pooled.sum(axis=-1, keepdims=True) + 2.5)
    cells = counts[positions, age[:, :-1] - 1]
    totals = cells.sum(axis=-1, keepdims=True)
    qh = np.where(totals > 0, (cells + 0.5) / (totals + 2.5), q0[positions])
    offsets = (np.arange(5) - current[..., None]) % 5
    return np.take_along_axis(q0[positions], offsets, axis=-1), np.take_along_axis(qh, offsets, axis=-1)


def score_predictions(paths, q0, qh):
    outcome = paths[:, 1:]
    target = np.eye(5, dtype=bool)[outcome]
    data = {"next_category": outcome}
    for label, probability in (("q0", q0), ("qH", qh)):
        data[label] = probability
        data[f"{label}_log_loss"] = -np.log(probability[target].reshape(outcome.shape))
        data[f"{label}_brier"] = np.square(probability - target).sum(axis=-1)
        data[f"{label}_correct"] = probability.argmax(axis=-1) == outcome
    gain = data["q0_log_loss"] - data["qH_log_loss"]
    summary = {
        "target_count": int(outcome.size),
        **{key: float(data[key].mean()) for key in data if key.endswith(("_log_loss", "_brier"))},
        **{f"{key}_accuracy": float(data[f"{key}_correct"].mean()) for key in ("q0", "qH")},
        "log_loss_gain": float(gain.mean()),
    }
    return data, summary


@torch.no_grad()
def model_probabilities(agent, signals, onehot):
    agent.feature_extractor.eval()
    feature = agent.feature_extractor(torch.from_numpy(signals), torch.from_numpy(onehot))
    distribution, _, _ = agent.actor(feature)
    return distribution.probs.numpy()


def projection_digest(agent):
    digest_object = hashlib.sha256()
    for parameter in agent.feature_extractor.fc.parameters():
        digest_object.update(parameter.detach().numpy().tobytes())
    return digest_object.hexdigest()


def optimizer_steps(agent, parameter):
    return int(agent.optimizer.state[parameter]["step"].item())


def fit(flow, policy, init_seed, path_seed, track, signals, onehot, output):
    started = time.perf_counter()
    paths = track["category"]
    episodes = len(paths)
    states = paths.ravel()
    draws = np.random.default_rng([init_seed, path_seed, episodes, 2]).random(states.size, dtype=np.float32)
    roll_signals = torch.from_numpy(signals[states])
    roll_onehot = torch.from_numpy(onehot[states])
    roll_draws = torch.from_numpy(draws)
    action = np.empty(states.size, dtype=np.int64)
    reward = np.empty(states.size, dtype=np.int8)
    probability = np.empty((states.size, len(DESKS)), dtype=np.float32)
    log_probability = np.empty(states.size, dtype=np.float32)
    value_estimate = np.empty(states.size, dtype=np.float32)
    agent = archive.make_agent(MODES[policy], signals, onehot, init_seed)
    buffer = RolloutBuffer()
    initial_projection = projection_digest(agent) if policy == "CPPO" else None
    updates = []
    for j in range(episodes):
        start, end = j * LENGTH, (j + 1) * LENGTH
        with torch.no_grad():
            for chunk in range(start, end, archive.MINIBATCH):
                batch = slice(chunk, chunk + archive.MINIBATCH)
                features = agent.feature_extractor(roll_signals[batch], roll_onehot[batch])
                dist, _, _ = agent.actor(features)
                selected = (dist.probs.cumsum(-1) < roll_draws[batch, None]).sum(-1).clamp_(max=len(DESKS) - 1)
                action[batch] = selected.numpy()
                probability[batch] = dist.probs.numpy()
                log_probability[batch] = dist.log_prob(selected).numpy()
                value_estimate[batch] = agent.critic(features).squeeze(-1).numpy()
                reward[batch] = action[batch] == CORRECT_DESK[states[batch]]
                for i in range(batch.start, batch.stop):
                    buffer.store(signals[states[i]], onehot[states[i]], int(action[i]), archive.EMPTY_ACTION,
                                 float(log_probability[i]), float(reward[i]), i == end - 1, float(value_estimate[i]))
        require(len(buffer) == INTERVAL, "Expected one full office episode per update")
        agent.update(buffer)
        require(len(buffer) == 0, "PPO did not clear the completed rollout")
        count = optimizer_steps(agent, agent.actor.discrete_head.weight)
        require(count == (j + 1) * (INTERVAL // archive.MINIBATCH) * archive.EPOCHS,
                "Unexpected office Adam update count")
        updates.append({"episode": j + 1, "steps": end, "ppo_updates": j + 1, "adam_updates": count,
                        "reward_total": int(reward[start:end].sum()), "actor_loss": agent.actor_loss_val,
                        "critic_loss": agent.critic_loss_val})
    projection_steps = [optimizer_steps(agent, p) for p in agent.feature_extractor.fc.parameters()] \
        if policy == "CPPO" else []
    require(all(v == count for v in projection_steps), "CPPO projection skipped an optimizer step")
    elapsed = time.perf_counter() - started
    name = f"{flow}--{policy_slug(policy)}--{path_seed}"
    completed = output / "fits" / name
    pending = completed.with_name(f".{name}.in-progress")
    pending.mkdir()
    agent.save(str(pending / "agent.pt"))
    write_csv(pending / "updates.csv", updates)
    np.savez_compressed(pending / "rollout.npz",
                        action=action.reshape(paths.shape), reward=reward.reshape(paths.shape),
                        draw=draws.reshape(paths.shape), log_probability=log_probability.reshape(paths.shape),
                        value=value_estimate.reshape(paths.shape), probability=probability.reshape(*paths.shape, 5))
    result = {"flow": flow, "policy": policy, "init_seed": init_seed, "path_seed": path_seed,
              "steps": int(states.size), "episodes": episodes, "ppo_updates": len(updates), "adam_updates": count,
              "run_reward": float(reward.mean()), "last_1600_reward": float(reward[-1600:].mean()),
              "truncated_rollouts": 0, "seconds": elapsed, "projection_adam_steps": projection_steps,
              "projection_initial_sha256": initial_projection,
              "projection_final_sha256": projection_digest(agent) if policy == "CPPO" else None}
    write_json(pending / "summary.json", result)
    pending.rename(completed)
    return result


def policy_slug(policy):
    return policy.lower().replace(" ", "-")


def score_routes(paths, actions, probabilities):
    truth = CORRECT_DESK[paths]
    hit = actions == truth
    correct_prob = np.take_along_axis(probabilities, truth[..., None], axis=-1).squeeze(-1)
    switch, stay = position_masks(paths)
    first = np.zeros_like(hit)
    first[:, 0] = True
    counts = {name: [int(mask.sum()), int(hit[mask].sum())]
              for name, mask in (("first", first), ("stay", stay), ("switch", switch))}
    by_class = [[int(mask.sum()), int(hit[mask].sum())] for mask in (paths == c for c in range(5))]
    return {
        "tickets": int(hit.size), "hits": int(hit.sum()), "category_counts_and_hits": by_class,
        "strata_counts_and_hits": counts, "perfect_episodes": int(hit.all(axis=1).sum()),
        "episodes": len(paths), "greedy_hit": float(hit.mean()),
        "macro_hit": float(np.mean([k / n for n, k in by_class if n])),
        "first_hit": float(hit[first].mean()),
        "switch_hit": float(hit[switch].mean()) if switch.any() else None,
        "stay_hit": float(hit[stay].mean()) if stay.any() else None,
        "greedy_perfect_episode": float(hit.all(axis=1).mean()),
        "expected_sample_reward": float(correct_prob.mean(dtype=np.float64)),
    }


def route_evidence(output, flow, policy, path_seed, init_seed, holdouts, probabilities_by_stage):
    rows = []
    for label, model_probability in probabilities_by_stage.items():
        for seed, track in holdouts.items():
            paths = track["category"]
            truth = CORRECT_DESK[paths]
            if model_probability is None:
                actions = truth.copy()
                if policy == "One-ticket delay":
                    actions[:, 1:] = truth[:, :-1]
                probabilities = np.eye(len(DESKS), dtype=np.float32)[actions]
            else:
                probabilities = model_probability[paths]
                actions = probabilities.argmax(axis=-1)
            name = f"{flow}--{policy_slug(policy)}--{path_seed}--{seed}--{label}"
            np.savez_compressed(output / "routes" / f"{name}.npz",
                                probability=probabilities, action=actions, reward=(actions == truth))
            rows.append({"flow": flow, "policy": policy, "path_seed": path_seed, "init_seed": init_seed,
                         "holdout_seed": seed, "phase": label, **score_routes(paths, actions, probabilities)})
    return rows


ROUTE_RATES = ("greedy_hit", "macro_hit", "first_hit", "switch_hit", "stay_hit",
               "greedy_perfect_episode", "expected_sample_reward")
PREDICTION_RATES = ("q0_log_loss", "qH_log_loss", "q0_brier", "qH_brier",
                    "q0_accuracy", "qH_accuracy", "log_loss_gain")


def stability(rows, groups, metrics):
    buckets = {}
    for row in rows:
        key = tuple(row[k] for k in groups)
        buckets.setdefault(key, []).append(row)
    return [dict(zip(groups, key, strict=True)) | {
        metric: {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values)),
                 "count": len(values)}
        for metric in metrics
        if (values := [row[metric] for row in group if row[metric] is not None])
    } for key, group in buckets.items()]


def paired_routing(rows):
    final_rows = [r for r in rows if r["phase"] == "final"]
    lookup = {(r["flow"], r["policy"], r["path_seed"], r["holdout_seed"]): r for r in final_rows}
    contrasts = []
    for row in final_rows:
        flow, policy, seed, holdout = (row[k] for k in ("flow", "policy", "path_seed", "holdout_seed"))
        comparisons = []
        if flow != "symmetric":
            comparisons.append((f"{flow} minus symmetric", lookup["symmetric", policy, seed, holdout]))
        if policy == "CPPO":
            comparisons.append(("CPPO minus Standard PPO", lookup[flow, "Standard PPO", seed, holdout]))
        for label, reference in comparisons:
            contrasts.append({"flow": flow, "policy": policy, "path_seed": seed, "holdout_seed": holdout,
                              "contrast": label, **{k: row[k] - reference[k]
                                                   if row[k] is not None and reference[k] is not None else None
                                                   for k in ROUTE_RATES}})
    return {"levels": stability(final_rows, ("flow", "policy", "holdout_seed"), ROUTE_RATES),
            "contrasts": contrasts,
            "contrast_stability": stability(contrasts, ("flow", "policy", "holdout_seed", "contrast"), ROUTE_RATES)}


def historical_records(root):
    historical = []
    for pair in range(3):
        folder = ARCHIVE_DIR / f"pair-{pair}"
        paths = [folder / name for name in ("config.json", "final.csv", "checkpoints.csv", "actual-rewards.npz")]
        with (root / paths[1]).open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if int(row["update_interval"]) == INTERVAL]
        historical.append({"pair": pair, "archive_interval": INTERVAL,
                           "sources": {path.as_posix(): digest(root / path) for path in paths},
                           "archived_rows": rows})
    return historical


def compare_archive(root, historical, folder, policy, init_seed, path_seed, holdouts, probability):
    pair, archived = next((group["pair"], row) for group in historical for row in group["archived_rows"]
                          if (row["model"], int(row["initialization_seed"]), int(row["path_seed"]))
                          == (policy, init_seed, path_seed))
    with np.load(root / ARCHIVE_DIR / f"pair-{pair}" / "actual-rewards.npz", allow_pickle=False) as previous:
        with np.load(folder / "rollout.npz", allow_pickle=False) as current:
            mismatches = int(np.count_nonzero(previous[f"{MODES[policy]}-{INTERVAL}"] != current["reward"].ravel()))
    paths = np.concatenate([track["category"] for track in holdouts.values()])
    probs = probability[paths]
    stats = score_routes(paths, probs.argmax(axis=-1), probs)
    fitting = read_json(folder / "summary.json")
    fields = {key: stats[key] for key in ("greedy_hit", "macro_hit", "switch_hit", "stay_hit",
                                          "greedy_perfect_episode", "expected_sample_reward")}
    fields.update({k: fitting[k] for k in ("steps", "ppo_updates", "adam_updates")})
    fields.update(rollout_mean_reward=fitting["run_reward"], last_1600_mean_reward=fitting["last_1600_reward"])
    return {"archive_pair": pair, "archive_interval": INTERVAL, "policy": policy, "init_seed": init_seed,
            "path_seed": path_seed, "rollout_reward_mismatches": mismatches,
            "metrics": {key: {"archived": float(archived[key]), "current": value,
                              "difference": value - float(archived[key])}
                        for key, value in fields.items()}}


def save_track(output, flow, partition, seed, entropy, episodes, stats):
    track = track_fields(flow_paths(flow, entropy, episodes))
    np.savez_compressed(output / "tracks" / f"{flow}--{partition}-{seed}.npz", **track)
    stats.append({"flow": flow, "partition": partition, "seed": seed, **track_statistics(track)})
    return track


def run_experiment(workflow, stage, output):
    from scripts.plot_office_markov_dynamics import plot_evidence

    started = time.perf_counter()
    plan = workflow.approved()
    train_episodes, pairs, heldout_episodes, heldout_seeds = SCHEDULE[stage]
    torch.set_num_threads(1)
    require((LENGTH, INTERVAL, archive.MINIBATCH, archive.EPOCHS) == (16, 16, 8, 3),
            "The approved archival office configuration has changed")
    for folder in ("tracks", "fits", "routes", "predictions", "plots"):
        (output / folder).mkdir(parents=True)
    command = shlex.join([sys.executable, "-B", "-m", "scripts.office_markov_dynamics", *sys.argv[1:]])

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as handle:
            print(message, file=handle)

    log(command)
    log(f"{stage} office evidence. {len(FLOWS) * len(MODES) * len(pairs)} planned fits.")
    config = Config()
    config_fields = ("lr", "gamma", "gae_lambda", "eps_clip", "entropy_coef", "value_clip", "value_clip_eps",
                     "max_grad_norm", "conv_out_dim", "fc_hidden_dim")
    meta = {
        **workflow.context(), "stage": stage, "producer": PRODUCER, "plan_sha256": plan, "argv": command,
        "flows": FLOWS, "policies": POLICIES, "tickets": TICKETS, "desks": DESKS,
        "correct_desk_index": CORRECT_DESK.tolist(), "episode_length": LENGTH, "update_interval": INTERVAL,
        "minibatch": archive.MINIBATCH, "ppo_epochs": archive.EPOCHS,
        "device": "cpu", "torch_threads": torch.get_num_threads(), "modes": MODES, "continuous_action": False,
        "ppo_parameters": {k: getattr(config, k) for k in config_fields},
        "train_episodes": train_episodes, "train_pairs": pairs, "heldout_episodes": heldout_episodes,
        "heldout_seeds": heldout_seeds,
        "rng": {"train": ["path_seed", train_episodes, 1], "action": ["init_seed", "path_seed", train_episodes, 2],
                "holdout": "bare holdout seed", "action_draw_dtype": "float32"},
        "axes": {"tracks": ["episode", "position"], "rollout": ["episode", "position", "desk for probability"],
                 "routes": ["episode", "position", "desk for probability"],
                 "predictions": ["episode", "source position 1–15", "next category for q0/qH"],
                 "frequency_counts": ["source position 1–15", "age 1–3", "offset 0–4"]},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                     "matplotlib": version("matplotlib")},
        "sources": {path: digest(workflow.root / path) for path in RUNNER_INPUTS},
    }
    write_json(output / "metadata.json", meta)
    transitions = transition_manifest()
    write_json(output / "transitions.json", transitions)
    historical = historical_records(workflow.root)
    write_json(output / "historical.json", historical)
    signals, onehot = archive.observation_prototypes()
    np.savez_compressed(output / "prototypes.npz", signal=signals, onehot=onehot)

    track_stats, train_rows, route_rows, predict_rows = [], [], [], []
    holdout_banks, training_banks = {}, {}
    archive_comparison = []
    for flow in FLOWS:
        holdout_banks[flow] = {seed: save_track(output, flow, "holdout", seed, seed, heldout_episodes, track_stats)
                               for seed in heldout_seeds}
        for init_seed, path_seed in pairs:
            workflow.require_budget()
            track = save_track(output, flow, "train", path_seed, [path_seed, train_episodes, 1],
                               train_episodes, track_stats)
            training_banks[flow, path_seed] = track
            for policy in MODES:
                row = fit(flow, policy, init_seed, path_seed, track, signals, onehot, output)
                train_rows.append(row)
                log(f"{flow} / {policy} / {path_seed} completed {row['adam_updates']} Adam updates "
                    f"in {row['seconds']:.3f} seconds. Rollout reward {row['run_reward']:.4f}.")
    write_json(output / "track_statistics.json", track_stats)
    write_json(output / "training.json", train_rows)

    for flow in FLOWS:
        holdouts = holdout_banks[flow]
        for holdout_seed, holdout in holdouts.items():
            paths, age = holdout["category"], holdout["age"]
            q0, qh = exact_predictions(flow, paths, age, transitions)
            data, scores = score_predictions(paths, q0, qh)
            np.savez_compressed(output / "predictions" / f"{flow}--exact--{holdout_seed}.npz", **data)
            predict_rows.append({"flow": flow, "method": "exact", "path_seed": None,
                                 "holdout_seed": holdout_seed, "training_targets": None, **scores})
        for init_seed, path_seed in pairs:
            counts = frequency_counts(training_banks[flow, path_seed])
            np.savez_compressed(output / "predictions" / f"{flow}--counts--{path_seed}.npz", counts=counts)
            for holdout_seed, holdout in holdouts.items():
                paths, age = holdout["category"], holdout["age"]
                q0, qh = learned_predictions(paths, age, counts)
                data, scores = score_predictions(paths, q0, qh)
                np.savez_compressed(output / "predictions" / f"{flow}--frequency--{path_seed}--{holdout_seed}.npz", **data)
                predict_rows.append({"flow": flow, "method": "frequency", "path_seed": path_seed,
                                     "holdout_seed": holdout_seed, "training_targets": int(counts.sum()), **scores})
            for policy, mode in MODES.items():
                agent = archive.make_agent(mode, signals, onehot, init_seed)
                initial = model_probabilities(agent, signals, onehot)
                folder = output / "fits" / f"{flow}--{policy_slug(policy)}--{path_seed}"
                agent.load(str(folder / "agent.pt"))
                final = model_probabilities(agent, signals, onehot)
                route_rows.extend(route_evidence(output, flow, policy, path_seed, init_seed, holdouts,
                                                 {"initial": initial, "final": final}))
                if stage == "formal" and flow == "symmetric":
                    archive_comparison.append(compare_archive(workflow.root, historical, folder, policy,
                                                              init_seed, path_seed, holdouts, final))
        for policy in POLICIES[2:]:
            route_rows.extend(route_evidence(output, flow, policy, None, None, holdouts, {"fixed": None}))

    if stage == "formal":
        write_json(output / "symmetric_archive_comparison.json", archive_comparison)
    write_json(output / "routing.json", route_rows)
    write_json(output / "routing_pairs.json", paired_routing(route_rows))
    analytic = {flow: analytic_prediction(flow, transitions) for flow in FLOWS}
    write_json(output / "predictive.json", {
        "analytical": analytic, "heldout": predict_rows,
        "frequency_stability": stability([r for r in predict_rows if r["method"] == "frequency"],
                                         ("flow", "holdout_seed"), PREDICTION_RATES),
    })
    plot_evidence(output / "plots", stage, route_rows, predict_rows, analytic)
    training_time = sum(r["seconds"] for r in train_rows)
    extrapolated = training_time * (600 / 16) * 3 if stage == "smoke" else None
    elapsed = time.perf_counter() - started
    log(f"{stage} complete in {elapsed:.3f} seconds, with {training_time:.3f} seconds of fitting.")
    write_json(output / "timing.json", {
        "elapsed_seconds": elapsed, "fitting_seconds": training_time, "manifest_seconds_excluded": True,
        "estimated_formal_fit_seconds": extrapolated, "generation_and_review_reserve_seconds": RESERVE_SECONDS,
        "remaining_workflow_seconds": max(0, workflow.state["started_at"] + workflow.state["wall_budget_seconds"] -
                                          time.time()),
    })
    workflow.require_budget()
    files = {path.relative_to(output).as_posix(): digest(path) for path in sorted(output.rglob("*")) if path.is_file()}
    write_json(output / "manifest.json", {
        **workflow.context(), "plan_sha256": plan, "producer": PRODUCER, "stage": stage, "files": files,
    })


def require_smoke_review(workflow, review_path):
    run_base = workflow.root / workflow.run_dir
    review_path = (workflow.root / review_path).resolve()
    require(review_path.is_relative_to(run_base), "Smoke review must refer to this run")
    _, record = workflow.review(review_path.relative_to(workflow.root), "smoke")
    require(record["producer"] == PRODUCER and record["plan_sha256"] == workflow.approved(),
            "Smoke review used a different producer or approved plan")
    sources = {path: digest(workflow.root / path) for path in REVIEW_INPUTS}
    require(record.get("implementation_sha256") == sources, "Smoke review used a different implementation")
    manifest_ref = record["manifest"]
    manifest_path = workflow.root / manifest_ref["path"]
    require(record["subjects"].get(manifest_ref["path"]) == manifest_ref["sha256"], "Smoke review must bind the manifest")
    manifest = read_json(manifest_path)
    require(manifest["stage"] == "smoke" and manifest["producer"] == PRODUCER
            and manifest["plan_sha256"] == record["plan_sha256"], "Expected smoke artifacts for the approved plan")
    expected_subjects = {str((manifest_path.parent / file).relative_to(workflow.root)): sha
                         for file, sha in manifest["files"].items()}
    expected_subjects[manifest_ref["path"]] = manifest_ref["sha256"]
    require(record["subjects"] == expected_subjects, "Smoke review must bind every smoke artifact")
    counter_ref = record["counterexample_evidence"]
    counter_info, failed = workflow.review(counter_ref["path"], "smoke", verdict="FAIL")
    require(counter_info == counter_ref and failed["reviewer"] == record["reviewer"]
            and failed["producer"] == PRODUCER and failed["plan_sha256"] == record["plan_sha256"]
            and failed["implementation_sha256"] == sources and failed["subjects"] == record["subjects"]
            and failed.get("counterexample", {}).get("same_top1") is True
            and len(failed.get("errors", [])) == 1
            and failed["errors"][0].get("key") == ["capped_age", "holdout", 19101, 0, 1]
            and failed["errors"][0].get("field") == "q0"
            and failed["errors"][0].get("actual") == 0.7
            and np.isclose(failed["errors"][0].get("expected", 0), 5 / 6),
            "Formal training requires the distinct Critic's matching stationary-clock failure")
    timing = read_json(manifest_path.parent / "timing.json")
    estimated = timing["estimated_formal_fit_seconds"] + timing["generation_and_review_reserve_seconds"]
    remaining = workflow.state["started_at"] + workflow.state["wall_budget_seconds"] - time.time()
    require(0 < estimated < remaining, "Remaining wall budget is below the reviewed formal estimate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke").add_argument("--output-dir", type=Path, required=True)
    formal = sub.add_parser("run")
    formal.add_argument("--smoke-review", type=Path, required=True)
    formal.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        workflow = Workflow(Path.cwd())
        workflow.settled()
        workflow.require_budget()
        require(workflow.context()["task_id"] == "OFFICE-MARKOV-001", "The office task is not active")
        output = args.output_dir.resolve()
        boundary = workflow.root / workflow.run_dir
        require(output.is_relative_to(boundary) and output != boundary, "Output must be inside the office run directory")
        require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Choose an empty output directory")
        stage = "smoke" if args.command == "smoke" else "formal"
        if stage == "formal":
            require_smoke_review(workflow, args.smoke_review)
        run_experiment(workflow, stage, output)
    except (WorkflowError, OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
