"""Validate and train three PPO policies on archived Scheme D office trajectories."""

import argparse
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from scripts import office_hybrid_resources as resources
from scripts import office_scheme_d_3000ep as cadence
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import DESKS, LENGTH, TICKETS, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_markov_dynamics import optimizer_steps, track_fields
from scripts.train_synthetic_office_ppo import clipped_policy_loss, gae


ARCHIVE = Path("results/workflow/office-d-lr-001/formal")
ARCHIVE_SHA = "16b538e4d98e7c7b6c63f91442bb8ad1d5d05e80a94c7466c48d0703dee2f42e"
POLICIES = {
    "joint-cppo": "signal_and_jammer", "discrete-cppo": "signal_and_jammer", "standard-ppo": "jammer_only",
}
EPISODES, INTERVAL, LR = 3000, 8, .0001
SOURCES = (
    "scripts/office_hybrid_resources.py", "scripts/office_scheme_d_hybrid_v2.py",
    "scripts/audit_chapter3_synthetic_actions.py", "scripts/train_synthetic_office_ppo.py",
    "scripts/chapter4/office_dynamics_de.py", "results/decision_training/office_600ep/run_project_models.py",
    "scripts/benchmark_ticket_routing.py", "scripts/office_scheme_d_3000ep.py",
    "rl_framework/ppo_agent.py", "rl_framework/config.py", "tests/test_office_scheme_d_hybrid_v2.py",
)
ARCHIVE_FACTORY = cadence.reference.archive


def input_data():
    require(digest(ARCHIVE / "manifest.json") == ARCHIVE_SHA, "Wrong archive manifest")
    inventory = read_json(ARCHIVE / "manifest.json")["files"]

    def verified(name):
        path = ARCHIVE / name
        require(digest(path) == inventory[name], f"Archive hash changed: {name}")
        return path

    config = read_json(verified("metadata.json"))
    model = dynamics.kernel("D")
    archived = config["environment"]
    for name in ("states", "matrix", "initial"):
        np.testing.assert_array_equal(getattr(model, name), archived[name])
    pairs = [tuple(pair) for pair in config["train_pairs"]]
    require(pairs == list(zip(ARCHIVE_FACTORY.INIT_SEEDS, ARCHIVE_FACTORY.TRAIN_PATH_SEEDS, strict=True)),
            "Unexpected paired seeds")
    require((config["train_episodes"], config["learning_rate"]) == (EPISODES, LR),
            "Unexpected archived training budget")
    with np.load(verified("prototypes.npz"), allow_pickle=False) as data:
        signals, labels = data["signal"], data["onehot"]
    for actual, expected in zip((signals, labels), ARCHIVE_FACTORY.observation_prototypes(), strict=True):
        np.testing.assert_array_equal(actual, expected)

    def load_track(name, seed, count, heldout=False):
        with np.load(verified(name), allow_pickle=False) as data:
            track = {k: data[k] for k in cadence.reference.TRACK_FIELDS}
        require(track["category"].shape == (count, LENGTH), f"Unexpected track shape: {name}")
        for key, values in track_fields(track["category"]).items():
            np.testing.assert_array_equal(track[key], values)
        track["required"] = resources.service_times(track["category"], seed, heldout=heldout)
        return track

    train = {seed: load_track(f"tracks/scheme-d--train-{seed}.npz", seed, EPISODES) for _, seed in pairs}
    test_seed = config["holdout"]["seed"]
    test = load_track(config["holdout"]["path"], test_seed, 191, heldout=True)
    return config, pairs, signals, labels, train, test


def make_agent(policy, signals, labels, seed):
    agent = ARCHIVE_FACTORY.make_agent(POLICIES[policy], signals, labels, seed)
    agent.cfg.lr = LR
    agent.optimizer.defaults["lr"] = LR
    for group in agent.optimizer.param_groups:
        group["lr"] = LR
    if policy == "joint-cppo":
        actor = agent.actor
        # Add the two dormant heads after initializing the original shared parameters.
        # Isolating this draw preserves the paired initialization and update RNG.
        with torch.random.fork_rng(devices=[]):
            width = actor.discrete_head.in_features
            actor.continuous_mean_head = nn.Linear(width, 1)
            actor.continuous_log_std_head = nn.Linear(width, 1)
        actor.num_continuous = 1
        actor.log_std_min, actor.log_std_max = -3.0, 0.5
        agent.continuous_action = True
        agent.max_continuous_dim = agent.cfg.max_continuous_dim = 1
        heads = (actor.continuous_mean_head, actor.continuous_log_std_head)
        agent.optimizer.add_param_group({"params": [p for head in heads for p in head.parameters()]})
    return agent


def distributions(agent, x, y):
    features = agent.feature_extractor(x, y)
    routes, location, scale = agent.actor(features)
    normal = None if location is None else Normal(location.squeeze(-1), scale.squeeze(-1))
    return routes, normal, agent.critic(features).squeeze(-1)


def score(routes, normal, desk, latent):
    log_prob = routes.log_prob(desk)
    return log_prob if normal is None else log_prob + normal.log_prob(latent)


def policy_moments(agent, signals, labels):
    training = agent.feature_extractor.training
    agent.feature_extractor.eval()
    try:
        with torch.no_grad():
            dist, normal, _ = distributions(agent, torch.from_numpy(signals), torch.from_numpy(labels))
            desk = dist.probs.argmax(dim=-1).numpy()
            fraction = resources.DEFAULT_FRACTIONS[desk] if normal is None else squash_unit(normal.loc).numpy()
            scale = None if normal is None else normal.scale.numpy()
            return desk, fraction, scale
    finally:
        agent.feature_extractor.train(training)


def optimize(agent, x, y, desk, latent, old_score, reward, terminal, value, bootstrap):
    advantages = gae(torch.as_tensor(reward, dtype=value.dtype), value, torch.as_tensor(terminal),
                     value.new_tensor(bootstrap), agent.gamma, agent.gae_lambda)
    returns = advantages + value
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    actor = agent.actor
    monitored = {"route": actor.discrete_head.weight}
    if agent.continuous_action:
        monitored["mean"] = actor.continuous_mean_head.weight
        monitored["scale"] = actor.continuous_log_std_head.weight
    grad = {name: 0.0 for name in monitored}
    parameters = [p for group in agent.optimizer.param_groups for p in group["params"]]
    for epoch in range(agent.K_epochs):
        # One minibatch per archived eight-step rollout.
        ix = torch.randperm(len(x))
        routes, normal, prediction = distributions(agent, x[ix], y[ix])
        log_ratio = score(routes, normal, desk[ix], latent[ix]) - old_score[ix]
        if epoch == 0:
            ratio_error = float(log_ratio.detach().expm1().abs().max())
            require(ratio_error < 1e-4, f"Action replay error before any update: {ratio_error:.3g}")
        actor_loss = clipped_policy_loss(log_ratio, normalized[ix], agent.eps_clip)
        # Apply the inherited categorical entropy bonus to every arm.
        actor_loss = actor_loss - agent.entropy_coef * routes.entropy().mean()
        clipped_value = value[ix] + (prediction - value[ix]).clamp(-agent.value_clip_eps, agent.value_clip_eps)
        value_loss = (prediction - returns[ix]).square().mean()
        if agent.value_clip:
            value_loss = torch.maximum(value_loss, (clipped_value - returns[ix]).square().mean())
        loss = actor_loss + .5 * value_loss
        require(torch.isfinite(loss), "Nonfinite PPO loss")
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, agent.max_grad_norm, error_if_nonfinite=True)
        for name, parameter in monitored.items():
            grad[name] = max(grad[name], float(parameter.grad.norm()))
        agent.optimizer.step()
    return (ratio_error, grad["route"], grad.get("mean", 0.0), grad.get("scale", 0.0),
            optimizer_steps(agent, monitored["route"]))


def evaluate(agent, signals, labels, track):
    desk, fraction, scale = policy_moments(agent, signals, labels)
    category, required = track["category"], track["required"]
    choices = desk[category]
    outcome = resources.process(category, required, choices, fraction[category])
    fixed = resources.process(category, required, choices, resources.DEFAULT_FRACTIONS[choices])
    stayed = ~track["switched"] & (np.arange(LENGTH) > 0)
    summary = resources.summarize(outcome, required) | {
        "budget_only_gain": float((outcome.reward - fixed.reward).mean()),
        "same_route_fixed_reward": float(fixed.reward.mean()),
        "by_ticket": {name: resources.summarize(outcome, required, category == i)
                      for i, name in enumerate(TICKETS)},
        "switch": resources.summarize(outcome, required, track["switched"]),
        "stay": resources.summarize(outcome, required, stayed),
        "by_category_policy": {"desk": desk.tolist(), "fraction": fraction.tolist(),
                               "latent_scale": None if scale is None else scale.tolist()},
    }
    return summary, {"desk": choices, "fraction": fraction[category], **outcome._asdict(),
                     "same_route_fixed_reward": fixed.reward}


def fit(policy, pair, signals, labels, track, holdout, folder=None, log=print):
    started = perf_counter()
    seed, path_seed = pair
    category, required, terminal = (track[k].ravel() for k in ("category", "required", "terminal"))
    count = len(category)
    require(count and count % LENGTH == 0 and LENGTH % INTERVAL == 0, "Rollout must align to Scheme D episodes")
    x, y = torch.from_numpy(signals[category]), torch.from_numpy(labels[category])
    draws = torch.from_numpy(cadence.uniforms(pair, cadence.PHASE)[:count])
    noise = torch.from_numpy(np.random.default_rng([*pair, 41027, 2]).standard_normal(count, dtype=np.float32))
    agent = make_agent(policy, signals, labels, seed)
    joint = agent.continuous_action
    initial = baseline.fingerprint(agent)
    head_names = ("continuous_mean_head", "continuous_log_std_head") if joint else ()
    original_heads = {name: getattr(agent.actor, name).weight.detach().clone() for name in head_names}
    initial_policy = policy_moments(agent, signals, labels)
    raw = {k: np.empty(count, dtype=dtype) for k, dtype in {
        "desk": np.int8, "latent": np.float32, "fraction": np.float64, "reward": np.float64,
        "routed": bool, "complete": bool, "budget": np.float64, "used": np.float64,
        "old_score": np.float32, "value": np.float32,
    }.items()}
    updates = np.empty((count // INTERVAL, 6), dtype=np.float64)
    for update, stop in enumerate(range(INTERVAL, count + 1, INTERVAL)):
        part = slice(stop - INTERVAL, stop)
        with torch.no_grad():
            routes, normal, value = distributions(agent, x[part], y[part])
            desk = (routes.probs.cumsum(-1) < draws[part, None]).sum(-1).clamp_(max=len(DESKS) - 1)
            latent = torch.zeros_like(value) if normal is None else normal.loc + normal.scale * noise[part]
            fraction = (resources.DEFAULT_FRACTIONS[desk.numpy()] if normal is None
                        else squash_unit(latent).numpy())
            old_score = score(routes, normal, desk, latent)
        observed = resources.process(category[part], required[part], desk.numpy(), fraction)
        done = bool(terminal[stop - 1])
        bootstrap = 0.0 if done else ARCHIVE_FACTORY.critic_at_cut(agent, x[stop:stop + 1], y[stop:stop + 1])
        diagnostics = optimize(agent, x[part], y[part], desk, latent, old_score, observed.reward,
                               terminal[part], value, bootstrap)
        updates[update] = (*diagnostics, bootstrap)
        for name, values in (observed._asdict() | {"desk": desk.numpy(), "latent": latent.numpy(),
                             "fraction": fraction, "old_score": old_score.numpy(), "value": value.numpy()}).items():
            raw[name][part] = values
        if stop % (500 * LENGTH) == 0:
            log(f"{policy} {seed}/{path_seed}: {stop // LENGTH} episodes, "
                f"recent reward {raw['reward'][stop - 100 * LENGTH:stop].mean():.5f}")
    adam = count // INTERVAL * agent.K_epochs
    require(updates[-1, 4] == adam, "Unexpected Adam count")
    movement = {}
    for name, old in original_heads.items():
        head = getattr(agent.actor, name)
        delta = float((head.weight.detach() - old).norm())
        require(delta > 0 and all(optimizer_steps(agent, p) == adam for p in head.parameters()),
                f"Head update failed: {name}")
        movement[name] = delta
    heldout, decisions = evaluate(agent, signals, labels, holdout)
    row = {
        "policy": policy, "init_seed": seed, "path_seed": path_seed, "steps": count,
        "episodes": count // LENGTH, "ppo_updates": len(updates), "adam_updates": adam,
        "nonterminal_rollouts": int((~terminal[INTERVAL - 1::INTERVAL]).sum()),
        "max_initial_ratio_error": float(updates[:, 0].max()),
        "max_head_gradients": dict(zip(("route", "mean", "scale"), updates[:, 1:4].max(axis=0).tolist(), strict=True)),
        "continuous_weight_change_norm": movement, "initial_weight_sha256": initial,
        "initial_fraction_by_category": initial_policy[1].tolist(),
        "initial_scale_by_category": None if initial_policy[2] is None else initial_policy[2].tolist(),
        "final_weight_sha256": baseline.fingerprint(agent), "seconds": perf_counter() - started,
        "training_first_100_reward": float(raw["reward"][:100 * LENGTH].mean()),
        "training_last_100_reward": float(raw["reward"][-100 * LENGTH:].mean()),
        "heldout": heldout,
    }
    if folder is not None:
        pending = folder.with_name(f".{folder.name}.pending")
        pending.mkdir(parents=True)
        agent.save(str(pending / "checkpoint.pt"))
        np.savez_compressed(pending / "rollout.npz", **raw)
        np.savez_compressed(pending / "updates.npz", records=updates,
                            columns=["ratio_error", "route_grad", "mean_grad", "scale_grad", "adam", "bootstrap"])
        np.savez_compressed(pending / "heldout.npz", **decisions)
        write_json(pending / "summary.json", row)
        pending.rename(folder)
    return row


def preflight(output, data):
    config, pairs, signals, labels, train, _ = data
    scan = resources.scan()
    write_csv(output / "parameter_scan.csv", scan)
    init_checks = []
    for seed, _ in pairs:
        joint = make_agent("joint-cppo", signals, labels, seed)
        discrete = make_agent("discrete-cppo", signals, labels, seed)
        for name in ("feature_extractor", "actor", "critic"):
            joint_state, control_state = (getattr(agent, name).state_dict() for agent in (joint, discrete))
            for key, value in control_state.items():
                torch.testing.assert_close(joint_state[key], value, rtol=0, atol=0)
        init_checks.append(seed)
    pair = pairs[0]
    training = {name: values[:24] for name, values in train[pair[1]].items()}
    validation = {name: values[24:48] for name, values in train[pair[1]].items()}
    fits = [fit(policy, pair, signals, labels, training, validation) for policy in POLICIES]
    require(fits[0]["max_head_gradients"]["mean"] > 0 and fits[0]["max_head_gradients"]["scale"] > 0,
            "Continuous gradients missing in preflight")
    write_json(output / "preflight.json", {
        "status": "PASS", "source_hashes": {name: digest(Path(name)) for name in SOURCES},
        "parameter_scan_rows": len(scan), "scheme_d": dynamics.check_kernel(dynamics.kernel("D")),
        "archive_sha256": ARCHIVE_SHA, "matching_cppos_by_seed": init_checks,
        "training_configuration": {"episodes": EPISODES, "interval": INTERVAL, "lr": LR,
                                   "pair_count": len(config["train_pairs"])},
        "resources": resources.specification(), "smoke_fits": fits,
    })
    print(f"PASS: {len(scan)} scan points and {len(fits)} short Scheme D fits.", flush=True)


def formal(output, data, gate):
    config, pairs, signals, labels, train, holdout = data
    receipt = read_json(gate)
    expected_hashes = {name: digest(Path(name)) for name in SOURCES}
    require(receipt["status"] == "PASS" and receipt["source_hashes"] == expected_hashes
            and receipt["archive_sha256"] == ARCHIVE_SHA, "Run preflight on the current trainer and input archive")
    probe = make_agent("standard-ppo", signals, labels, pairs[0][0])
    for name in cadence.reference.PPO_FIELDS:
        if name != "lr":
            expected = config["locked_ppo_settings"]["ppo_parameters"][name]
            require(getattr(probe.cfg, name) == expected, f"Archived PPO setting changed: {name}")
    require(cadence.MINIBATCH == probe.minibatch_size == INTERVAL == 8
            and cadence.EPOCHS == probe.K_epochs == 3, "Original cadence changed")
    write_json(output / "config.json", {
        "scheme": config["environment"], "archive_sha256": ARCHIVE_SHA,
        "holdout": config["holdout"], "source_hashes": expected_hashes, "preflight_sha256": digest(gate),
        "training_episodes": EPISODES, "episode_steps": LENGTH, "interval": INTERVAL, "seed_pairs": pairs,
        "modes": POLICIES, "ppo": config["locked_ppo_settings"]["ppo_parameters"] | {"lr": LR},
        "minibatch": INTERVAL, "epochs": cadence.EPOCHS, "resources": resources.specification(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "evaluation": "greedy department and transformed latent mean, at final weights",
    })
    np.savez_compressed(output / "service_times.npz", holdout=holdout["required"],
                        **{f"train_{seed}": track["required"] for seed, track in train.items()})

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)

    log(f"PASS preflight; starting {len(pairs) * len(POLICIES)} fits on archived Scheme D.")
    results = []
    for pair in pairs:
        for policy in POLICIES:
            folder = output / "fits" / f"{policy}--{pair[1]}"
            result = fit(policy, pair, signals, labels, train[pair[1]], holdout, folder, log=log)
            results.append(result)
            metrics = result["heldout"]
            log(f"{folder.name} done ({result['seconds']:.1f}s), heldout reward {metrics['reward']:.5f}, "
                f"route {metrics['route_accuracy']:.2%}, completion {metrics['completion']:.2%}")
    write_json(output / "fit_results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = input_data()
    args.output.mkdir(parents=True, exist_ok=True)
    require(not any(args.output.iterdir()), "Select an empty output directory")
    if args.stage == "preflight":
        preflight(args.output, data)
    else:
        require(args.preflight is not None, "Supply the passing preflight.json")
        formal(args.output, data, args.preflight)


if __name__ == "__main__":
    main()
