"""Run one-variable CPPO ablations on the sealed Scheme D V2 training loop."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v2 as v2
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import LENGTH, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_hybrid_optimum import optimum
from scripts.office_markov_dynamics import optimizer_steps, track_fields
from scripts.train_synthetic_office_ppo import clipped_policy_loss, gae


BASELINE, STANDARD = "v2-joint", "standard-ppo"
ARMS = ("head-lr", "decay-std", "freeze-bn", "split-clip")
V2_RUN = Path("results/workflow/office-scheme-d-hybrid-v2/formal")
BASE_COMMIT = "54a16115d49c7dafa6bc3ddf7aa2c55266856fe1"
VALIDATION_SEED, VALIDATION_EPISODES = 90631, 191
HEAD_LR, ANNEAL_EPISODES, FINAL_SCALE_FACTOR = 0.0003, 2400, 0.25
SOURCES = (*v2.SOURCES, "scripts/office_scheme_d_hybrid_v4.py", "scripts/office_hybrid_optimum.py",
           "tests/test_office_scheme_d_hybrid_v4.py")


def setup_torch():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def validation_track():
    model = dynamics.kernel("D")
    states = dynamics.sample_states(model, [VALIDATION_SEED, 41027, 4], VALIDATION_EPISODES, LENGTH)
    path = track_fields(model.category[states])
    return path | {"required": env.service_times(path["category"], VALIDATION_SEED, heldout=True)}


def scale_factor(steps):
    portion = min(1.0, steps / (ANNEAL_EPISODES * LENGTH))
    return FINAL_SCALE_FACTOR**portion


def make_variant(arm, make_agent, policy, signals, labels, seed):
    agent = make_agent(policy, signals, labels, seed)
    if arm == "head-lr":
        a = agent.actor
        ids = {id(p) for head in (a.continuous_mean_head, a.continuous_log_std_head) for p in head.parameters()}
        group, = [g for g in agent.optimizer.param_groups if {id(p) for p in g["params"]} == ids]
        group["lr"] = HEAD_LR
    if arm == "freeze-bn":
        # V2 feature extractor has no other train/eval-dependent layer.
        agent.feature_extractor.eval()
    return agent


def scale_distribution(result, factor):
    routes, normal, value = result
    if factor == 1.0:
        return result
    return routes, Normal(normal.loc, normal.scale * factor), value


def split_actor_loss(route_log_ratio, budget_log_ratio, advantage, clip):
    return (clipped_policy_loss(route_log_ratio, advantage, clip)
            + clipped_policy_loss(budget_log_ratio, advantage, clip))


def split_optimize(agent, x, y, desk, latent, old_parts, reward, terminal, value, bootstrap):
    """Change V2's joint clipping to two clipping terms, with the same PPO/Adam cadence."""
    advantages = gae(torch.as_tensor(reward, dtype=value.dtype), value, torch.as_tensor(terminal),
                     value.new_tensor(bootstrap), agent.gamma, agent.gae_lambda)
    returns = advantages + value
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    actor = agent.actor
    monitored = (actor.discrete_head.weight, actor.continuous_mean_head.weight, actor.continuous_log_std_head.weight)
    norms = [0.0, 0.0, 0.0]
    parameters = [p for group in agent.optimizer.param_groups for p in group["params"]]
    old_route, old_normal = old_parts
    for epoch in range(agent.K_epochs):
        ix = torch.randperm(len(x))
        route, normal, prediction = v2.distributions(agent, x[ix], y[ix])
        route_ratio = route.log_prob(desk[ix]) - old_route[ix]
        budget_ratio = normal.log_prob(latent[ix]) - old_normal[ix]
        if epoch == 0:
            ratio_error = float(torch.stack((route_ratio, budget_ratio)).detach().expm1().abs().max())
            require(ratio_error < 1e-4, f"Component replay error before any update: {ratio_error:.3g}")
        actor_loss = split_actor_loss(route_ratio, budget_ratio, normalized[ix], agent.eps_clip)
        actor_loss = actor_loss - agent.entropy_coef * route.entropy().mean()
        clipped = value[ix] + (prediction - value[ix]).clamp(-agent.value_clip_eps, agent.value_clip_eps)
        value_loss = (prediction - returns[ix]).square().mean()
        if agent.value_clip:
            value_loss = torch.maximum(value_loss, (clipped - returns[ix]).square().mean())
        loss = actor_loss + .5 * value_loss
        require(torch.isfinite(loss), "Nonfinite split PPO loss")
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, agent.max_grad_norm, error_if_nonfinite=True)
        for i, parameter in enumerate(monitored):
            norms[i] = max(norms[i], float(parameter.grad.norm()))
        agent.optimizer.step()
    return ratio_error, *norms, optimizer_steps(agent, monitored[0])


def fit_variant(arm, pair, signals, labels, track, validation, folder, log=print):
    original_agent, dist, score, optimize = v2.make_agent, v2.distributions, v2.score, v2.optimize
    steps, old_parts = 0, None
    scales = []

    def factory(policy, x, y, seed):
        return make_variant(arm, original_agent, policy, x, y, seed)

    def distributions(agent, x, y):
        result = dist(agent, x, y)
        return scale_distribution(result, scale_factor(steps)) if arm == "decay-std" else result

    def rollout_score(routes, normal, desk, latent):
        nonlocal old_parts
        if not torch.is_grad_enabled():
            scales.append(normal.scale.detach().numpy().copy())
            if arm == "split-clip":
                old_parts = routes.log_prob(desk), normal.log_prob(latent)
                return old_parts[0] + old_parts[1]
        return score(routes, normal, desk, latent)

    def update(agent, x, y, desk, latent, old_score, reward, terminal, value, bootstrap):
        nonlocal steps
        if arm == "split-clip":
            result = split_optimize(agent, x, y, desk, latent, old_parts, reward, terminal, value, bootstrap)
        else:
            result = optimize(agent, x, y, desk, latent, old_score, reward, terminal, value, bootstrap)
        steps += len(desk)
        return result

    # Each fit runs in one process and restores the V2 module when done.
    with patch.multiple(v2, make_agent=factory, distributions=distributions, score=rollout_score, optimize=update):
        row = v2.fit("joint-cppo", pair, signals, labels, track, validation, folder, log)
    require(len(scales) * v2.INTERVAL == row["steps"], "Exploration trace missing a rollout")
    np.savez_compressed(folder / "exploration.npz", sampled_std=np.concatenate(scales))
    current = {"arm": arm, "seed": pair[0], "path": pair[1],
               "checkpoint_sha256": digest(folder / "checkpoint.pt"), "validation": row["heldout"],
               "seconds": row["seconds"]}
    write_json(folder / "trial.json", current)
    return current


def checkpoint(folder, arm, signals, labels, seed):
    policy = "standard-ppo" if arm == STANDARD else "joint-cppo"
    agent = make_variant(arm, v2.make_agent, policy, signals, labels, seed)
    initial_sha = baseline.fingerprint(agent)
    stored = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    for name in baseline.WEIGHT_MODULES:
        getattr(agent, name).load_state_dict(stored[name])
    agent.optimizer.load_state_dict(stored["optimizer"])
    archived = read_json(folder / "summary.json")
    require(initial_sha == archived["initial_weight_sha256"] and
            baseline.fingerprint(agent) == archived["final_weight_sha256"], "Checkpoint weights differ")
    return agent


def evaluate_checkpoint(agent, arm, signals, labels, path):
    if arm != "decay-std":
        return v2.evaluate(agent, signals, labels, path)
    dist = v2.distributions

    def scaled(model, x, y):
        return scale_distribution(dist(model, x, y), FINAL_SCALE_FACTOR)

    with patch.object(v2, "distributions", scaled):
        return v2.evaluate(agent, signals, labels, path)


def folder_for(run, arm, path):
    if arm in (BASELINE, STANDARD):
        policy = "joint-cppo" if arm == BASELINE else "standard-ppo"
        return V2_RUN / "fits" / f"{policy}--{path}"
    return run / "fits" / f"{arm}--{path}"


def selection(rows):
    paired = {r["seed"]: r["validation"]["reward"] for r in rows if r["arm"] == BASELINE}
    summaries = {}
    for arm in ARMS:
        gains = {str(r["seed"]): r["validation"]["reward"] - paired[r["seed"]] for r in rows if r["arm"] == arm}
        require(len(gains) == len(paired) == 3, f"Missing paired seeds for {arm}")
        summaries[arm] = {"by_seed": gains, "mean_gain": float(np.mean(list(gains.values()))),
                          "worst_gain": min(gains.values())}
    locked = max(ARMS, key=lambda a: (summaries[a]["worst_gain"], summaries[a]["mean_gain"]))
    return locked, summaries


def train_job(args):
    run, arm, pair, signals, labels, track, validation = args
    setup_torch()
    folder = folder_for(run, arm, pair[1])

    def log(message):
        print(f"{arm} | {message}", flush=True)

    result = fit_variant(arm, pair, signals, labels, track, validation, folder, log)
    log(f"{pair[0]}/{pair[1]} done in {result['seconds']:.1f}s | validation {result['validation']['reward']:.5f}")
    return result


def train(output, data, workers):
    config, pairs, signals, labels, tracks, _ = data
    old = read_json(V2_RUN / "config.json")
    require(old["source_hashes"] == {name: digest(Path(name)) for name in v2.SOURCES}, "V2 source archive changed")
    require(old["scheme"] == config["environment"] and old["resources"] == env.specification(),
            "V2 environment or reward differs")
    validation = validation_track()
    np.savez_compressed(output / "validation_track.npz", **validation)
    write_csv(output / "theoretical_optima.csv", optimum())
    write_json(output / "protocol.json", {
        "base_commit": BASE_COMMIT, "source_hashes": {name: digest(Path(name)) for name in SOURCES},
        "v2_config_sha256": digest(V2_RUN / "config.json"), "trajectory_archive": v2.ARCHIVE_SHA,
        "environment": config["environment"], "resources": env.specification(),
        "training": {key: old[key] for key in ("training_episodes", "episode_steps", "interval", "seed_pairs", "ppo",
                                             "minibatch", "epochs")},
        "training_device": "CPU, 1 PyTorch thread per fit, deterministic algorithms",
        "single_changes": {
            "head-lr": {"continuous_head_lr": HEAD_LR},
            "decay-std": {"std_multiplier": [1.0, FINAL_SCALE_FACTOR], "anneal_episodes": ANNEAL_EPISODES},
            "freeze-bn": {"cnn_running_statistics": "keep V2 initial running buffers"},
            "split-clip": {"policy_surrogate": "sum two separately clipped PPO objectives using identical V2 advantages"},
        },
        "validation_rng": [VALIDATION_SEED, 41027, 4], "validation_episodes": VALIDATION_EPISODES,
        "validation_sha256": digest(output / "validation_track.npz"),
        "selection": "maximum worst-seed paired validation gain vs V2 joint CPPO, then maximum mean gain",
        "assessment": "test scoring for one locked arm and the two fixed V2 controls",
    })
    records = []
    for arm in (BASELINE, STANDARD):
        for seed, path in pairs:
            folder = folder_for(output, arm, path)
            agent = checkpoint(folder, arm, signals, labels, seed)
            score, _ = evaluate_checkpoint(agent, arm, signals, labels, validation)
            records.append({"arm": arm, "seed": seed, "path": path,
                            "checkpoint_sha256": digest(folder / "checkpoint.pt"), "validation": score})
    write_json(output / "control_validation.json", records)
    jobs = [(output, arm, pair, signals, labels, tracks[pair[1]], validation) for arm in ARMS for pair in pairs]
    print(f"V2 controls loaded. Starting {len(jobs)} one-variable fits.", flush=True)
    if workers == 1:
        records.extend(map(train_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            records.extend(pool.map(train_job, jobs))
    locked, contrasts = selection(records)
    write_json(output / "selection.json", {"selected_arm": locked, "contrasts": contrasts, "validation_rows": records})
    print(f"Locked from validation: {locked}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    setup_torch()
    args.run.mkdir(parents=True, exist_ok=True)
    require(not any(args.run.iterdir()), "Select an empty run directory")
    train(args.run, v2.input_data(), args.workers)
