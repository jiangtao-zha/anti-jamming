"""Rebuild the archived complete-observation CPPO on office tickets."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from results.decision_training.office_600ep import run_project_models as archive
from rl_framework.utils import RolloutBuffer


INTERVAL = 8
MODE = "signal_and_jammer"
ARCHIVE_DIR = Path(archive.__file__).parent


def original_paths(pair):
    seed = archive.TRAIN_PATH_SEEDS[pair]
    return archive.tickets(np.random.default_rng([seed, 600, 1]), archive.EPISODES)


def original_holdout():
    return np.concatenate([archive.tickets(np.random.default_rng(seed), archive.HOLDOUT_EPISODES)
                           for seed in archive.HOLDOUT_SEEDS])


def freeze(agent):
    for module in (agent.feature_extractor, agent.actor, agent.critic):
        module.requires_grad_(False)
        module.eval()
    return agent


def fingerprint(agent):
    digest = hashlib.sha256()
    for module in (agent.feature_extractor, agent.actor, agent.critic):
        for name, value in module.state_dict().items():
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def complete_prototypes(agent):
    signals, _ = archive.observation_prototypes()
    return agent.feature_extractor(torch.from_numpy(signals)).numpy()


@torch.no_grad()
def probabilities(agent, features, categories):
    onehot = torch.eye(archive.N_TICKETS, dtype=torch.float32)[categories.reshape(-1)]
    body = torch.from_numpy(features.reshape(len(onehot), -1))
    distribution, _, _ = agent.actor(torch.cat((body, onehot), dim=1))
    return distribution.probs.numpy().reshape(categories.shape + (len(archive.DESKS),))


def load_frozen(path, pair):
    signals, onehot = archive.observation_prototypes()
    agent = archive.make_agent(MODE, signals, onehot, archive.INIT_SEEDS[pair])
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for name in ("feature_extractor", "actor", "critic"):
        getattr(agent, name).load_state_dict(weights[name])
    return freeze(agent)


def rebuild(pair, episodes, destination):
    """Retain the original CPPO sampling and half-episode value bootstrap."""
    signals, onehot = archive.observation_prototypes()
    seed = archive.INIT_SEEDS[pair]
    path_seed = archive.TRAIN_PATH_SEEDS[pair]
    states = original_paths(pair)[:episodes].ravel()
    holdout = original_holdout()
    steps = states.size
    agent = archive.make_agent(MODE, signals, onehot, seed)
    draws = torch.from_numpy(np.random.default_rng([seed, path_seed, 600, 2])
                             .random(archive.STEPS, dtype=np.float32)[:steps])
    signal_data = torch.from_numpy(signals[states])
    label_data = torch.from_numpy(onehot[states])
    terminal = (np.arange(1, steps + 1) % archive.LENGTH) == 0
    actual = np.empty(steps, dtype=np.int8)
    selections = np.empty(steps, dtype=np.int8)
    buffer = RolloutBuffer()
    checkpoints = []
    for end in range(INTERVAL, steps + 1, INTERVAL):
        start = end - INTERVAL
        with torch.no_grad():
            feature = agent.feature_extractor(signal_data[start:end], label_data[start:end])
            dist, _, _ = agent.actor(feature)
            actions = (dist.probs.cumsum(-1) < draws[start:end, None]).sum(-1)
            actions.clamp_(max=len(archive.DESKS) - 1)
            selected = actions.numpy()
            log_probs = dist.log_prob(actions).numpy()
            values = agent.critic(feature).squeeze(-1).numpy()
            selections[start:end] = selected
            actual[start:end] = selected == archive.CORRECT_DESK[states[start:end]]
            for i, (action, logp, value) in enumerate(zip(selected, log_probs, values, strict=True), start):
                buffer.store(signals[states[i]], onehot[states[i]], int(action), archive.EMPTY_ACTION,
                             float(logp), float(actual[i]), bool(terminal[i]), float(value))
        if not terminal[end - 1]:
            buffer.rewards[-1] += agent.gamma * archive.critic_at_cut(
                agent, signal_data[end:end + 1], label_data[end:end + 1])
        agent.update(buffer)
        if end in archive.CHECKPOINTS or end == steps:
            metrics = archive.heldout_metrics(agent, torch.from_numpy(signals), torch.from_numpy(onehot), holdout)
            checkpoints.append({"steps": end, "updates": end // INTERVAL, **metrics})

    # The smoke replay checks the same-length prefix of the historical random choices.
    original = ARCHIVE_DIR / f"pair-{pair}"
    with np.load(original / "actual-rewards.npz", allow_pickle=False) as bank:
        rewards_match = np.array_equal(actual, bank[f"{MODE}-{INTERVAL}"][:steps])
    with (original / "final.csv").open(newline="", encoding="utf-8") as handle:
        reference = next(r for r in csv.DictReader(handle)
                         if r["model"] == "CPPO" and int(r["update_interval"]) == INTERVAL)
    final = checkpoints[-1]
    historical_error = max(abs(final[key] - float(reference[key])) for key in
                           ("greedy_hit", "switch_hit", "stay_hit", "expected_sample_reward"))
    if not rewards_match or (episodes == archive.EPISODES and historical_error > 1e-7):
        raise RuntimeError(f"CPPO reproduction mismatch for archived pair {pair}")

    agent = freeze(agent)
    file = destination / "complete_cppo.pt"
    torch.save({name: getattr(agent, name).state_dict() for name in
                ("feature_extractor", "actor", "critic")}, file)
    loaded = load_frozen(file, pair)
    checksum = fingerprint(agent)
    if fingerprint(loaded) != checksum:
        raise RuntimeError("Saved CPPO weights failed round-trip verification")
    np.testing.assert_array_equal(complete_prototypes(agent), complete_prototypes(loaded))
    np.savez_compressed(destination / "ppo_steps.npz", categories=states.reshape(episodes, -1),
                        choices=selections.reshape(episodes, -1), rewards=actual.reshape(episodes, -1))
    archive.write_csv(destination / "ppo_checkpoints.csv", checkpoints)
    return loaded, {"ppo_seed": seed, "ppo_path_seed": path_seed, "ppo_steps": int(steps),
                    "ppo_updates": int(steps // INTERVAL), "matches_archived_step_rewards": bool(rewards_match),
                    "historical_final_max_abs_error": historical_error if episodes == archive.EPISODES else None,
                    "archived_holdout_hit": final["greedy_hit"], "frozen_weights_sha256": checksum}
