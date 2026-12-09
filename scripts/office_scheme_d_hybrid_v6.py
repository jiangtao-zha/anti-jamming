"""Extend the locked Scheme D CPPO and Standard PPO runs with read-only diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v5 as v5
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import DESKS, LENGTH
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_markov_dynamics import optimizer_steps, track_fields
from scripts.train_synthetic_office_ppo import clipped_policy_loss, gae


v2 = v5.v2
CPPO, STANDARD = "cppo", v5.STANDARD
METHODS = (CPPO, STANDARD)
BASE_COMMIT = "d3e315261e798a77cbf8da036585d1642285ea12"
V5_RUN = Path("results/workflow/office-scheme-d-hybrid-v5")
EPISODES = 6000
EVAL_EVERY = 50
MONITOR_SEED, FRESH_TEST_SEED, ORIGINAL_TEST_SEED = 90659, 90671, 90619
MONITOR_EPISODES, FRESH_TEST_EPISODES = 256, 512
ADDED_PAIRS = ((45, 1704), (46, 1705))
KEY_EPISODES = (900, 1500, 3000)
SOURCES = (*v5.SOURCES, "scripts/office_scheme_d_hybrid_v6.py", "tests/test_office_scheme_d_hybrid_v6.py")


def bank(seed, episodes):
    model = dynamics.kernel("D")
    states = dynamics.sample_states(model, [seed, 41027, 6], episodes, LENGTH)
    track = track_fields(model.category[states])
    return track | {"required": env.service_times(track["category"], seed, heldout=True)}


def training_track(path, episodes=EPISODES):
    phase = v2.cadence.PHASE
    model = dynamics.kernel("D")
    rng = np.random.default_rng([path, phase, 1])
    blocks = [model.category[dynamics.sample_states(model, rng, phase, LENGTH)]
              for _ in range((episodes + phase - 1) // phase)]
    track = track_fields(np.concatenate(blocks)[:episodes])
    return track | {"required": env.service_times(track["category"], path)}


def rollout_inputs(pair, count):
    phase = v2.cadence.PHASE
    draws = np.random.default_rng([*pair, phase, 2]).random(count, dtype=np.float32)
    noise = np.random.default_rng([*pair, 41027, 2]).standard_normal(count, dtype=np.float32)
    return torch.from_numpy(draws), torch.from_numpy(noise)


def make_agent(method, signals, labels, seed):
    if method == CPPO:
        return v5.make_agent(v5.COMBO_PLAN, signals, labels, seed)
    return v2.make_agent(STANDARD, signals, labels, seed)


class PolicyTable(NamedTuple):
    probabilities: np.ndarray
    mean: np.ndarray
    std: np.ndarray


@torch.no_grad()
def policy_table(agent, signals, labels):
    training = agent.feature_extractor.training
    agent.feature_extractor.eval()
    try:
        route, normal, _ = v2.distributions(agent, torch.from_numpy(signals), torch.from_numpy(labels))
        empty = np.empty((len(signals), 0), dtype=np.float32)
        return PolicyTable(route.probs.numpy(), normal.loc.numpy() if normal is not None else empty,
                           normal.scale.numpy() if normal is not None else empty)
    finally:
        agent.feature_extractor.train(training)


def greedy(policy):
    desk = policy.probabilities.argmax(axis=-1)
    fraction = (squash_unit(torch.from_numpy(policy.mean)).numpy() if policy.mean.size
                else env.DEFAULT_FRACTIONS[desk])
    return desk, fraction


def deterministic_score(policy, track):
    desk, fraction = greedy(policy)
    category, demand = track["category"], track["required"]
    return env.process(category, demand, desk[category], fraction[category])


class StandardActions(NamedTuple):
    desk: torch.Tensor
    value: torch.Tensor
    route_score: torch.Tensor
    logits: torch.Tensor


@torch.no_grad()
def sample_standard(agent, x, y, draws):
    route, _, value = v2.distributions(agent, x, y)
    desk = (route.probs.cumsum(-1) < draws[:, None]).sum(-1).clamp_(max=len(DESKS) - 1)
    return StandardActions(desk, value, route.log_prob(desk), route.logits)


def optimize_standard(agent, x, y, act, reward, terminal, bootstrap):
    """V2 Standard PPO update with the same diagnostics as the locked V5 loop."""
    advantages = gae(torch.as_tensor(reward, dtype=act.value.dtype), act.value, torch.as_tensor(terminal),
                     act.value.new_tensor(bootstrap), agent.gamma, agent.gae_lambda)
    returns = advantages + act.value
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    monitored = agent.actor.discrete_head.weight
    parameters = [p for group in agent.optimizer.param_groups for p in group["params"]]
    norms, kl_values, peak_grad = [], [], 0.0
    for epoch in range(agent.K_epochs):
        ix = torch.randperm(len(x))
        route, _, prediction = v2.distributions(agent, x[ix], y[ix])
        log_ratio = route.log_prob(act.desk[ix]) - act.route_score[ix]
        if epoch == 0:
            error = float(log_ratio.detach().expm1().abs().max())
            require(error < 1e-4, "Standard PPO likelihood replay failed")
        with torch.no_grad():
            old = act.logits[ix]
            kl_values.append(float((old.exp() * (old - route.logits)).sum(-1).mean().clamp_min(0)))
        actor_loss = clipped_policy_loss(log_ratio, normalized[ix], agent.eps_clip)
        actor_loss = actor_loss - agent.entropy_coef * route.entropy().mean()
        clipped = act.value[ix] + (prediction - act.value[ix]).clamp(-agent.value_clip_eps, agent.value_clip_eps)
        value_loss = (prediction - returns[ix]).square().mean()
        if agent.value_clip:
            value_loss = torch.maximum(value_loss, (clipped - returns[ix]).square().mean())
        loss = actor_loss + .5 * value_loss
        require(torch.isfinite(loss), "Nonfinite Standard PPO loss")
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norms.append(float(nn.utils.clip_grad_norm_(parameters, agent.max_grad_norm, error_if_nonfinite=True)))
        peak_grad = max(peak_grad, float(monitored.grad.norm()))
        agent.optimizer.step()
    lr = agent.optimizer.param_groups[0]["lr"]
    return (error, peak_grad, 0., 0., optimizer_steps(agent, monitored), bootstrap,
            float(np.mean(kl_values)), max(kl_values), float(np.mean(norms)),
            sum(n > agent.max_grad_norm for n in norms) / len(norms), lr, lr)


def save_checkpoint(agent, pending, episode, full, expected=None):
    path = pending / f"checkpoint-{episode:04d}.pt"
    fingerprint = baseline.fingerprint(agent)
    if expected is not None:
        require(fingerprint == expected, f"Archived weight fingerprint did not match at episode {episode}")
    if full:
        agent.save(str(path))
    else:
        torch.save({name: getattr(agent, name).state_dict() for name in baseline.WEIGHT_MODULES}, path)
    return {"episode": episode, "file": path.name, "model_sha256": fingerprint,
            "file_sha256": digest(path), "includes_optimizer": full}


def fit(method, pair, signals, labels, track, monitor, folder, expected_prefix=None):
    started = perf_counter()
    seed, path = pair
    pending = folder.with_name(f".{folder.name}.pending")
    pending.mkdir(parents=True)
    category, demand, terminal = (track[key].ravel() for key in ("category", "required", "terminal"))
    count, size = len(category), v2.INTERVAL
    require(count and count % LENGTH == 0 and LENGTH % size == 0, "Incomplete episode or PPO batch")
    episodes = count // LENGTH
    joint = method == CPPO
    agent = make_agent(method, signals, labels, seed)
    initial = baseline.fingerprint(agent)
    x, y = torch.from_numpy(signals[category]), torch.from_numpy(labels[category])
    draws, noise = rollout_inputs(pair, count)
    dtypes = {"desk": np.int8, "greedy_desk": np.int8, "fraction": np.float64, "reward": np.float64,
              "routed": bool, "complete": bool, "budget": np.float64, "used": np.float64,
              "old_score": np.float32, "value": np.float32, "latent": np.float32}
    if joint:
        dtypes.update(normal_mean=np.float32, normal_std=np.float32)
    raw = {name: np.empty(count, dtype=dtype) for name, dtype in dtypes.items()}
    updates = np.empty((count // size, len(v5.UPDATE_COLUMNS)), dtype=np.float64)
    observations, receipts = [], []

    def observe(episode):
        table = policy_table(agent, signals, labels)
        observed = deterministic_score(table, monitor)
        observations.append((episode, float(observed.reward.mean()), *table))

    observe(0)
    for index, stop in enumerate(range(size, count + 1, size)):
        part = slice(stop - size, stop)
        if joint:
            act = v5.sample(agent, x[part], y[part], draws[part], noise[part])
            fraction = squash_unit(act.latent).numpy()
            action_values = {"latent": act.latent.numpy(), "normal_mean": act.mean.numpy(),
                             "normal_std": act.std.numpy(), "old_score": (act.route_score + act.normal_score).numpy()}
        else:
            act = sample_standard(agent, x[part], y[part], draws[part])
            fraction = env.DEFAULT_FRACTIONS[act.desk.numpy()]
            action_values = {"old_score": act.route_score.numpy(), "latent": np.zeros(size, dtype=np.float32)}
        outcome = env.process(category[part], demand[part], act.desk.numpy(), fraction)
        bootstrap = (0.0 if terminal[stop - 1] else
                     v2.ARCHIVE_FACTORY.critic_at_cut(agent, x[stop:stop + 1], y[stop:stop + 1]))
        args = (x[part], y[part], act, outcome.reward, terminal[part], bootstrap)
        updates[index] = (v5.optimize(agent, v5.COMBO_PLAN, *args) if joint else optimize_standard(agent, *args))
        values = outcome._asdict() | action_values | {
            "desk": act.desk.numpy(), "greedy_desk": act.logits.argmax(dim=-1).numpy(),
            "fraction": fraction, "value": act.value.numpy(),
        }
        for name, array in values.items():
            raw[name][part] = array
        if stop % LENGTH == 0:
            episode = stop // LENGTH
            if episode % EVAL_EVERY == 0 or episode == episodes:
                observe(episode)
            if episode in KEY_EPISODES or episode == episodes:
                receipts.append(save_checkpoint(agent, pending, episode, episode in (3000, episodes),
                                                expected_prefix if episode == 3000 else None))
            if episode % 1000 == 0:
                sampled = raw["reward"][stop - 100 * LENGTH:stop].mean()
                print(f"{method} {seed}/{path} | {episode:4d} episodes | "
                      f"last 100 {sampled:.5f} | monitor {observations[-1][1]:.5f}", flush=True)
    adam = optimizer_steps(agent, agent.actor.discrete_head.weight)
    require(adam == updates[-1, 4] == count // size * agent.K_epochs, "Incorrect optimizer cadence")
    np.savez_compressed(pending / "rollout.npz", **raw)
    np.savez_compressed(pending / "updates.npz", records=updates, columns=v5.UPDATE_COLUMNS)
    episode, reward, probabilities, mean, std = zip(*observations, strict=True)
    np.savez_compressed(pending / "monitor_snapshots.npz", episode=episode, reward=reward,
                        probabilities=probabilities, mean=mean, std=std)
    record = {"method": method, "seed": seed, "path": path, "episodes": episodes, "steps": count,
              "initial_weight_sha256": initial, "archived_3000_sha256": expected_prefix,
              "ppo_updates": len(updates), "adam_updates": adam, "checkpoints": receipts,
              "seconds": perf_counter() - started}
    write_json(pending / "trial.json", record)
    pending.rename(folder)
    return record


def fit_dir(run, method, path):
    return run / "fits" / f"{method}--{path}"


def archived_prefix(method, path):
    if method == CPPO:
        return V5_RUN / "fits" / f"combo--{path}"
    return v5.v4.folder_for(v5.V4_RUN, STANDARD, path)


def archived_receipt(method, path):
    folder = archived_prefix(method, path)
    return read_json(folder / ("trial.json" if method == CPPO else "summary.json"))


def train_job(args):
    v5.v4.setup_torch()
    record = fit(*args)
    print(f"{record['method']} {record['seed']}/{record['path']} completed | {record['seconds']:.1f}s", flush=True)
    return record


def train(run, data, workers):
    config, originals, signals, labels, archived_tracks, _ = data
    protocol, selection = (read_json(V5_RUN / name) for name in ("protocol.json", "selection.json"))
    require(protocol["source_hashes"] == {name: digest(Path(name)) for name in v5.SOURCES}
            and protocol["environment"] == config["environment"] and protocol["resources"] == env.specification(),
            "V5 inputs changed")
    require(selection["selected_arm"] == v5.COMBO and protocol["combo"] == asdict(v5.COMBO_PLAN),
            "V5 CPPO reference differs")
    pairs = (*originals, *ADDED_PAIRS)
    tracks = {path: training_track(path) for _, path in pairs}
    for seed, path in originals:
        for key, array in archived_tracks[path].items():
            np.testing.assert_array_equal(tracks[path][key][:v2.EPISODES], array)
        draws, _ = rollout_inputs((seed, path), EPISODES * LENGTH)
        np.testing.assert_array_equal(draws[:v2.EPISODES * LENGTH].numpy(),
                                      v2.cadence.uniforms((seed, path), v2.cadence.PHASE))
    monitor = bank(MONITOR_SEED, MONITOR_EPISODES)
    bank_dir = run / "tracks"
    bank_dir.mkdir()
    np.savez_compressed(bank_dir / "monitor.npz", **monitor)
    for path, track in tracks.items():
        np.savez_compressed(bank_dir / f"train-{path}.npz", **track)
    write_json(run / "protocol.json", {
        "base_commit": BASE_COMMIT, "source_hashes": {name: digest(Path(name)) for name in SOURCES},
        "environment": config["environment"], "resources": env.specification(),
        "training": protocol["training"] | {"training_episodes": EPISODES, "seed_pairs": pairs},
        "locked_cppo": asdict(v5.COMBO_PLAN), "v5_selection_sha256": digest(V5_RUN / "selection.json"),
        "monitor": {"seed": MONITOR_SEED, "episodes": MONITOR_EPISODES, "checkpoint_interval": EVAL_EVERY},
        "final_tests": {"episodes_compared": [3000, EPISODES], "original_seed": ORIGINAL_TEST_SEED,
                        "fresh_seed": FRESH_TEST_SEED, "fresh_episodes": FRESH_TEST_EPISODES},
        "research_window": [900, 1500], "track_hashes": {p.name: digest(p) for p in sorted(bank_dir.glob("*.npz"))},
    })
    jobs = []
    for method in METHODS:
        for seed, path in pairs:
            expected = archived_receipt(method, path)["final_weight_sha256"] if (seed, path) in originals else None
            jobs.append((method, (seed, path), signals, labels, tracks[path], monitor, fit_dir(run, method, path), expected))
    print(f"{len(jobs)} paired fits. Monitoring seed {MONITOR_SEED}; final tests held back.", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(train_job, jobs))
    write_json(run / "training_receipt.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    v5.v4.setup_torch()
    args.run.mkdir(parents=True, exist_ok=True)
    require(not any(args.run.iterdir()), "Select an empty run directory")
    train(args.run, v2.input_data(), args.workers)
