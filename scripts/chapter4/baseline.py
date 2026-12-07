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
WEIGHT_MODULES = ("feature_extractor", "actor", "critic")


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


def category_codes(categories):
    """A redacted office-ticket category (-1) supplies an all-zero input."""
    indices = torch.as_tensor(categories.reshape(-1), dtype=torch.long)
    known = indices != -1
    codes = torch.nn.functional.one_hot(indices.masked_fill(~known, 0), num_classes=archive.N_TICKETS)
    return codes.to(torch.float32) * known[:, None]


@torch.no_grad()
def probabilities(agent, features, categories):
    onehot = category_codes(categories)
    body = torch.from_numpy(features.reshape(len(onehot), -1))
    distribution, _, _ = agent.actor(torch.cat((body, onehot), dim=1))
    return distribution.probs.numpy().reshape(categories.shape + (len(archive.DESKS),))


def load_frozen(path, pair):
    signals, onehot = archive.observation_prototypes()
    agent = archive.make_agent(MODE, signals, onehot, archive.INIT_SEEDS[pair])
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for name in WEIGHT_MODULES:
        getattr(agent, name).load_state_dict(weights[name])
    return freeze(agent)


def train_endpoints(pair, paths, interval, destinations, *, retain_updates=False):
    """Save fixed-budget checkpoints along one trajectory of project PPO updates."""
    if interval not in archive.INTERVALS or paths.shape != (max(destinations), archive.LENGTH):
        raise ValueError("Expected an archived update interval and one full path per episode")
    if any(episodes < 1 or episodes * archive.LENGTH % interval for episodes in destinations):
        raise ValueError("Each training endpoint must fall on a PPO update boundary")
    signals, onehot = archive.observation_prototypes()
    seed = archive.INIT_SEEDS[pair]
    path_seed = archive.TRAIN_PATH_SEEDS[pair]
    states = paths.ravel()
    holdout = original_holdout()
    steps = states.size
    agent = archive.make_agent(MODE, signals, onehot, seed)
    draws = torch.from_numpy(np.random.default_rng([seed, path_seed, 600, 2])
                             .random(steps, dtype=np.float32))
    signal_prototypes = torch.from_numpy(signals)
    label_prototypes = torch.from_numpy(onehot)
    signal_data = torch.from_numpy(signals[states])
    label_data = torch.from_numpy(onehot[states])
    terminal = (np.arange(1, steps + 1) % archive.LENGTH) == 0
    actual = np.empty(steps, dtype=np.int8)
    selections = np.empty(steps, dtype=np.int8)
    buffer = RolloutBuffer()
    checkpoints = []
    update_log = []
    endpoints = {episodes * archive.LENGTH: directory for episodes, directory in destinations.items()}
    audits = {}
    historical_steps = min(steps, archive.STEPS)
    checkpoints_at = (set(endpoints) | {historical_steps} | archive.CHECKPOINTS
                      | set(range(320, steps + 1, 320)))
    for end in range(interval, steps + 1, interval):
        start = end - interval
        with torch.no_grad():
            for offset in range(start, end, archive.MINIBATCH):
                chunk = slice(offset, offset + archive.MINIBATCH)
                feature = agent.feature_extractor(signal_data[chunk], label_data[chunk])
                dist, _, _ = agent.actor(feature)
                actions = (dist.probs.cumsum(-1) < draws[chunk, None]).sum(-1)
                actions.clamp_(max=len(archive.DESKS) - 1)
                selected = actions.numpy()
                log_probs = dist.log_prob(actions).numpy()
                values = agent.critic(feature).squeeze(-1).numpy()
                selections[chunk] = selected
                actual[chunk] = selected == archive.CORRECT_DESK[states[chunk]]
                for i, (action, logp, value) in enumerate(zip(selected, log_probs, values, strict=True), offset):
                    buffer.store(signals[states[i]], onehot[states[i]], int(action), archive.EMPTY_ACTION,
                                 float(logp), float(actual[i]), bool(terminal[i]), float(value))
        if not terminal[end - 1]:
            buffer.rewards[-1] += agent.gamma * archive.critic_at_cut(
                agent, signal_data[end:end + 1], label_data[end:end + 1])
        agent.update(buffer)
        if retain_updates:
            update_log.append({"steps": end, "updates": end // interval, "rollout_reward": float(actual[start:end].mean()),
                               "actor_loss": agent.actor_loss_val, "critic_loss": agent.critic_loss_val})
        if end in checkpoints_at:
            metrics = archive.heldout_metrics(agent, signal_prototypes, label_prototypes, holdout)
            checkpoints.append({"steps": end, "updates": end // interval, **metrics})
        if end in endpoints:
            episodes = end // archive.LENGTH
            directory = endpoints[end]
            file = directory / "complete_cppo.pt"
            torch.save({name: getattr(agent, name).state_dict() for name in WEIGHT_MODULES}, file)
            adam = int(agent.optimizer.state[agent.actor.discrete_head.weight]["step"].item())
            assert adam == end // archive.MINIBATCH * archive.EPOCHS
            checksum = fingerprint(agent)
            np.savez_compressed(directory / "ppo_steps.npz", categories=paths[:episodes],
                                choices=selections[:end].reshape(episodes, -1),
                                rewards=actual[:end].reshape(episodes, -1))
            archive.write_csv(directory / "ppo_checkpoints.csv", checkpoints)
            if retain_updates:
                archive.write_csv(directory / "ppo_updates.csv", update_log)
            audits[episodes] = {"ppo_seed": seed, "ppo_path_seed": path_seed, "ppo_steps": end,
                                "ppo_updates": end // interval, "ppo_adam_updates": adam,
                                "archived_holdout_hit": metrics["greedy_hit"], "frozen_weights_sha256": checksum}

    original = ARCHIVE_DIR / f"pair-{pair}"
    with np.load(original / "actual-rewards.npz", allow_pickle=False) as bank:
        rewards_match = np.array_equal(actual[:historical_steps], bank[f"{MODE}-{interval}"][:historical_steps])
    with (original / "final.csv").open(newline="", encoding="utf-8") as handle:
        reference = next(r for r in csv.DictReader(handle)
                         if r["model"] == "CPPO" and int(r["update_interval"]) == interval)
    historical_error = None
    if steps >= archive.STEPS:
        historical = next(row for row in checkpoints if row["steps"] == archive.STEPS)
        historical_error = max(abs(historical[key] - float(reference[key])) for key in
                               ("greedy_hit", "switch_hit", "stay_hit", "expected_sample_reward"))
    if not rewards_match or (historical_error is not None and historical_error > 1e-7):
        raise RuntimeError(f"CPPO reproduction mismatch for archived pair {pair}")
    for episodes, item in audits.items():
        item.update({"matches_archived_step_rewards": bool(rewards_match),
                     "historical_final_max_abs_error": historical_error if episodes >= archive.EPISODES else None})
    return audits


def rebuild(pair, episodes, destination):
    """Rebuild the original single-cadence checkpoint for the Chapter 4 study."""
    audit = train_endpoints(pair, original_paths(pair)[:episodes], INTERVAL, {episodes: destination})[episodes]
    file = destination / "complete_cppo.pt"
    loaded = load_frozen(file, pair)
    if fingerprint(loaded) != audit["frozen_weights_sha256"]:
        raise RuntimeError("Saved CPPO weights failed round-trip verification")
    return loaded, audit
