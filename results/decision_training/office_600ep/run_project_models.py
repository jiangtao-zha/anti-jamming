"""Use the repository's PPO agents on the independent office-ticket routing task."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rl_framework.config import Config
from rl_framework.ppo_agent import PPOAgent
from rl_framework.utils import RolloutBuffer
from scripts.benchmark_ticket_routing import (
    CORRECT_DESK, DESKS, HOLDOUT_EPISODES, HOLDOUT_SEEDS, INIT_SEEDS, LENGTH, N_TICKETS,
    STAY_PROBABILITY, TRAIN_PATH_SEEDS, position_masks, score_choices, tickets, write_csv,
)


EPISODES = 600
STEPS = EPISODES * LENGTH
INTERVALS = (8, 16, 32)
MINIBATCH = 8
EPOCHS = 3
SIGNAL_LENGTH = 64
CHECKPOINTS = set(range(0, STEPS + 1, 320)) | {32, 96, 192, 576}
MODES = (("CPPO", "signal_and_jammer"), ("Standard PPO", "jammer_only"))
EMPTY_ACTION = np.empty(0, dtype=np.float32)


def observation_prototypes():
    onehot = np.eye(N_TICKETS, dtype=np.float32)
    signals = np.zeros((N_TICKETS, 2, SIGNAL_LENGTH), dtype=np.float32)
    for category in range(N_TICKETS):
        start = 8 * category
        signals[category, 0, start:start + 8] = 1
        signals[category, 1, -4 * (category + 1):] = 1
    return signals, onehot


def make_agent(mode, signals, onehot, seed):
    torch.manual_seed(seed)
    cfg = Config()
    cfg.antijam_list = list(DESKS)
    cfg.device = "cpu"
    cfg.K_epochs = EPOCHS
    cfg.minibatch_size = MINIBATCH
    agent = PPOAgent(signals.shape[1:], len(onehot), cfg, input_mode=mode, continuous_action=False)
    agent.feature_extractor.eval()
    with torch.no_grad():
        agent.feature_extractor(torch.from_numpy(signals[:1]), torch.from_numpy(onehot[:1]))
    known_params = {id(p) for group in agent.optimizer.param_groups for p in group["params"]}
    projection = [p for p in agent.feature_extractor.parameters() if id(p) not in known_params]
    if projection:
        agent.optimizer.add_param_group({"params": projection})
    agent.feature_extractor.train()
    return agent


@torch.no_grad()
def critic_at_cut(agent, next_signal, next_label):
    was_training = agent.feature_extractor.training
    agent.feature_extractor.eval()
    try:
        feature = agent.feature_extractor(next_signal, next_label)
        return agent.critic(feature).item()
    finally:
        agent.feature_extractor.train(was_training)


@torch.no_grad()
def heldout_metrics(agent, signals, labels, holdout):
    was_training = agent.feature_extractor.training
    agent.feature_extractor.eval()
    try:
        feature = agent.feature_extractor(signals, labels)
        dist, _, _ = agent.actor(feature)
        probability = dist.probs.numpy()
        by_category = probability.argmax(axis=1)
        sample_reward = probability[holdout, CORRECT_DESK[holdout]]
        return {
            **score_choices(holdout, by_category[holdout]),
            "expected_sample_reward": float(sample_reward.mean(dtype=np.float64)),
        }
    finally:
        agent.feature_extractor.train(was_training)


def fit(model, mode, interval, seed, path_seed, states, holdout, signals, onehot):
    agent = make_agent(mode, signals, onehot, seed)
    # Use the same uniforms at every time position across the paired policies and cadences.
    rng = np.random.default_rng([seed, path_seed, 600, 2])
    draws = torch.from_numpy(rng.random(STEPS, dtype=np.float32))
    signal_data = torch.from_numpy(signals[states])
    label_data = torch.from_numpy(onehot[states])
    signal_prototypes = torch.from_numpy(signals)
    label_prototypes = torch.from_numpy(onehot)
    terminal = (np.arange(1, STEPS + 1) % LENGTH) == 0
    actual = np.empty(STEPS, dtype=np.int8)
    buffer = RolloutBuffer()
    adam_param = agent.actor.discrete_head.weight
    mid_episode_batches = 0
    run = {"model": model, "update_interval": interval, "initialization_seed": seed, "path_seed": path_seed}
    checks = [{**run, "steps": 0, "ppo_updates": 0, "adam_updates": 0,
               **heldout_metrics(agent, signal_prototypes, label_prototypes, holdout)}]
    started = perf_counter()
    for end in range(interval, STEPS + 1, interval):
        start = end - interval
        with torch.no_grad():
            for chunk_start in range(start, end, MINIBATCH):
                chunk_end = chunk_start + MINIBATCH
                features = agent.feature_extractor(signal_data[chunk_start:chunk_end],
                                                   label_data[chunk_start:chunk_end])
                dist, _, _ = agent.actor(features)
                actions = (dist.probs.cumsum(-1) < draws[chunk_start:chunk_end, None]).sum(-1)
                actions.clamp_(max=len(DESKS) - 1)
                logprobs = dist.log_prob(actions).numpy()
                values = agent.critic(features).squeeze(-1).numpy()
                picks = actions.numpy()
                actual[chunk_start:chunk_end] = picks == CORRECT_DESK[states[chunk_start:chunk_end]]
                for i, (action, logprob, value) in enumerate(zip(picks, logprobs, values, strict=True), chunk_start):
                    buffer.store(signals[states[i]], onehot[states[i]], int(action), EMPTY_ACTION,
                                 float(logprob), float(actual[i]), bool(terminal[i]), float(value))
        if not terminal[end - 1]:
            # Account for the truncated value only inside PPO's targets; actual reward stays binary.
            continuation = critic_at_cut(agent, signal_data[end:end + 1], label_data[end:end + 1])
            buffer.rewards[-1] += agent.gamma * continuation
            mid_episode_batches += 1
        assert len(buffer) == interval
        agent.update(buffer)
        assert len(buffer) == 0
        if end in CHECKPOINTS:
            adam = int(agent.optimizer.state[adam_param]["step"].item())
            assert adam == (end // MINIBATCH) * EPOCHS
            checks.append({**run, "steps": end, "ppo_updates": end // interval, "adam_updates": adam,
                           **heldout_metrics(agent, signal_prototypes, label_prototypes, holdout)})
        if end % 2400 == 0:
            print(f"{model} interval {interval} seed {seed}: {end}/{STEPS} steps", flush=True)

    assert checks[-1]["steps"] == STEPS and set(actual).issubset({0, 1})
    assert mid_episode_batches == (EPISODES if interval == 8 else 0)
    assert len(checks) == len(CHECKPOINTS)
    if mode == "signal_and_jammer":
        for parameter in agent.feature_extractor.fc.parameters():
            assert int(agent.optimizer.state[parameter]["step"].item()) == checks[-1]["adam_updates"]
    summary = {**checks[-1], "rollout_mean_reward": float(actual.mean()),
               "last_1600_mean_reward": float(actual[-1600:].mean()), "truncated_rollouts": mid_episode_batches,
               "seconds": perf_counter() - started, "episodes": EPISODES}
    return (actual, checks, summary)


def main(pair):
    torch.set_num_threads(1)
    seed, path_seed = INIT_SEEDS[pair], TRAIN_PATH_SEEDS[pair]
    root = Path(__file__).parent
    out = root / f"pair-{pair}"
    out.mkdir()
    signals, onehot = observation_prototypes()
    states = tickets(np.random.default_rng([path_seed, 600, 1]), EPISODES).ravel()
    holdout = np.concatenate([tickets(np.random.default_rng(s), HOLDOUT_EPISODES) for s in HOLDOUT_SEEDS])
    config = {"task": "office ticket routing", "implementation": "rl_framework.ppo_agent.PPOAgent",
              "episodes": EPISODES, "steps_per_episode": LENGTH, "steps": STEPS, "stay_probability": STAY_PROBABILITY,
              "update_intervals": INTERVALS, "minibatch": MINIBATCH, "ppo_epochs": EPOCHS,
              "signal_shape": list(signals.shape[1:]), "holdout_steps": holdout.size,
              "holdout_switch_steps": int(position_masks(holdout)[0].sum()), "path_seed": path_seed,
              "initialization_seed": seed}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    checkpoint_rows, final = [], []
    logs = {}
    for interval in INTERVALS:
        for model, mode in MODES:
            actual, held, trial = fit(model, mode, interval, seed, path_seed, states, holdout, signals, onehot)
            logs[f"{mode}-{interval}"] = actual
            checkpoint_rows.extend(held)
            final.append(trial)
            print(f"finished {model} interval {interval} seed {seed}: "
                  f"switch {trial['switch_hit']:.4f}, sampled reward {trial['rollout_mean_reward']:.4f}, "
                  f"{trial['seconds']:.2f}s", flush=True)
    write_csv(out / "checkpoints.csv", checkpoint_rows)
    write_csv(out / "final.csv", final)
    np.savez_compressed(out / "actual-rewards.npz", **logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, choices=range(len(INIT_SEEDS)), required=True)
    main(parser.parse_args().pair)
