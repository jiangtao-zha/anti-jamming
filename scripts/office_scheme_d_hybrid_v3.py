"""Select a joint CPPO configuration on an independent Scheme D validation bank."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v2 as v2
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import DESKS, LENGTH, TICKETS, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_hybrid_optimum import optimum
from scripts.office_markov_dynamics import optimizer_steps, track_fields
from scripts.train_synthetic_office_ppo import clipped_policy_loss, gae


CANDIDATES = ("annealed-joint", "paired-advantage")
VALIDATION_SEED = 90623
VALIDATION_EPISODES = 191
BUDGET_LR = 0.0003
INITIAL_SCALE, FINAL_SCALE, ANNEAL_EPISODES = 0.22, 0.035, 2400
V2_RESULTS = Path("results/workflow/office-scheme-d-hybrid-v2/formal/fits")
SOURCES = (Path(__file__).resolve(), Path("scripts/office_hybrid_optimum.py"),
           Path("scripts/office_scheme_d_hybrid_v2.py"), Path("scripts/office_hybrid_resources.py"),
           Path("tests/test_office_scheme_d_hybrid_v3.py"))


def exploration(steps):
    progress = min(1.0, steps / (ANNEAL_EPISODES * LENGTH))
    return INITIAL_SCALE * (FINAL_SCALE / INITIAL_SCALE)**progress


def validation_track():
    model = dynamics.kernel("D")
    states = dynamics.sample_states(model, [VALIDATION_SEED, 41027, 3], VALIDATION_EPISODES, LENGTH)
    track = track_fields(model.category[states])
    return track | {"required": env.service_times(track["category"], VALIDATION_SEED, heldout=True)}


class JointPolicy:
    def __init__(self, candidate, signals, labels, seed):
        self.paired = candidate == "paired-advantage"
        self.base = v2.make_agent("discrete-cppo", signals, labels, seed)
        # Short Markov rollouts can have very different class mixtures; use the same BN mode in every stage.
        self.base.feature_extractor.eval()
        with torch.random.fork_rng(devices=[]):
            self.budget_head = nn.Linear(self.base.actor.discrete_head.in_features, len(DESKS))
            nn.init.zeros_(self.budget_head.weight)
            nn.init.zeros_(self.budget_head.bias)
        self.base.optimizer.add_param_group({"params": list(self.budget_head.parameters()), "lr": BUDGET_LR})
        self.anchor = torch.atanh(2.0 * torch.tensor(env.DEFAULT_FRACTIONS, dtype=torch.float32) - 1.0)

    def forward(self, signals, labels):
        a = self.base
        features = a.feature_extractor(signals, labels)
        shared = a.actor.shared(features)
        route = Categorical(logits=a.actor.discrete_head(shared))
        means = self.anchor + self.budget_head(shared.detach() if self.paired else shared).tanh()
        return route, means, a.critic(features).squeeze(-1)

    def save(self, path):
        a = self.base
        torch.save({**{name: getattr(a, name).state_dict() for name in baseline.WEIGHT_MODULES},
                    "budget_head": self.budget_head.state_dict(), "optimizer": a.optimizer.state_dict()}, path)

    def load(self, path):
        stored = torch.load(path, map_location="cpu", weights_only=True)
        for name in baseline.WEIGHT_MODULES:
            getattr(self.base, name).load_state_dict(stored[name])
        self.budget_head.load_state_dict(stored["budget_head"])
        self.base.optimizer.load_state_dict(stored["optimizer"])


def normal_for(means, desk, scale):
    location = means.gather(-1, desk.unsqueeze(-1)).squeeze(-1)
    return Normal(location, torch.full_like(location, scale))


@torch.no_grad()
def pick(policy, signals, labels):
    route, means, _ = policy.forward(torch.from_numpy(signals), torch.from_numpy(labels))
    desk = route.probs.argmax(dim=-1)
    return desk.numpy(), squash_unit(normal_for(means, desk, FINAL_SCALE).loc).numpy()


def measure(track, desks, fractions):
    category, required = track["category"], track["required"]
    chosen = desks[category]
    score = env.process(category, required, chosen, fractions[category])
    fixed = env.process(category, required, chosen, env.DEFAULT_FRACTIONS[chosen])
    results = env.summarize(score, required) | {
        "budget_only_gain": float((score.reward - fixed.reward).mean()),
        "same_route_fixed_reward": float(fixed.reward.mean()),
        "by_state": {name: env.summarize(score, required, category == i) for i, name in enumerate(TICKETS)},
        "by_state_policy": {"desk": desks.tolist(), "fraction": fractions.tolist()},
    }
    return results, {"desk": chosen, "fraction": fractions[category], **score._asdict()}


def archived_agent(method, signals, labels, seed, path):
    folder = V2_RESULTS / f"{method}--{path}"
    state = folder / "checkpoint.pt"
    agent = v2.make_agent(method, signals, labels, seed)
    stored = torch.load(state, map_location="cpu", weights_only=True)
    for name in baseline.WEIGHT_MODULES:
        getattr(agent, name).load_state_dict(stored[name])
    expected = read_json(folder / "summary.json")["final_weight_sha256"]
    require(baseline.fingerprint(agent) == expected, f"Archived {method} checkpoint changed")
    return agent, state


def archived_diagnostics(pairs, signals, labels, tracks):
    rows = []
    for seed, path in pairs:
        agent, checkpoint = archived_agent("joint-cppo", signals, labels, seed, path)
        desks, fractions, scale = v2.policy_moments(agent, signals, labels)
        lo, hi = env.BUDGET_WINDOWS[desks].T
        with np.load(checkpoint.with_name("rollout.npz"), allow_pickle=False) as arrays:
            last = arrays["latent"][-100 * LENGTH:]
            last_case = tracks[path]["category"][-100:].ravel()
            spread = [float(last[last_case == i].std()) for i in range(len(TICKETS))]
        for i, name in enumerate(TICKETS):
            rows.append({"seed": seed, "category": name, "budget_minutes": float(lo[i] + fractions[i] * (hi[i]-lo[i])),
                         "final_latent_std": float(scale[i]), "sampled_latent_sd_last_100": spread[i],
                         "std_clamp": "lower" if np.isclose(scale[i], np.exp(-3.0)) else
                         "upper" if np.isclose(scale[i], np.exp(.5)) else "interior"})
    return rows


def update(policy, obs, desk, latent, old_route, old_gauss, value, reward, terminals, bootstrap, scale, paired_reward):
    a = policy.base
    advantages = gae(torch.as_tensor(reward, dtype=value.dtype), value, torch.as_tensor(terminals),
                     value.new_tensor(bootstrap), a.gamma, a.gae_lambda)
    target = advantages + value
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    if policy.paired:
        residual = torch.as_tensor(reward - paired_reward, dtype=value.dtype)
        budget_adv = residual / residual.square().mean().sqrt().clamp_min(.05)
    parameters = [p for group in a.optimizer.param_groups for p in group["params"]]
    grad, first_error = 0.0, 0.0
    for epoch in range(a.K_epochs):
        ix = torch.randperm(len(desk))
        route, means, prediction = policy.forward(*(item[ix] for item in obs))
        dr = route.log_prob(desk[ix]) - old_route[ix]
        dz = normal_for(means, desk[ix], scale).log_prob(latent[ix]) - old_gauss[ix]
        if epoch == 0:
            first_error = float((dr + dz).detach().expm1().abs().max())
            require(first_error < 1e-4, f"First-update likelihood ratio drift: {first_error:.3g}")
        if policy.paired:
            action_loss = (clipped_policy_loss(dr, advantages[ix], a.eps_clip)
                           + clipped_policy_loss(dz, budget_adv[ix], a.eps_clip))
        else:
            action_loss = clipped_policy_loss(dr + dz, advantages[ix], a.eps_clip)
        clipped_value = value[ix] + (prediction - value[ix]).clamp(-a.value_clip_eps, a.value_clip_eps)
        value_loss = torch.maximum((prediction - target[ix]).square().mean(),
                                   (clipped_value - target[ix]).square().mean())
        loss = action_loss - a.entropy_coef * route.entropy().mean() + .5 * value_loss
        require(torch.isfinite(loss), "Nonfinite loss")
        a.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, a.max_grad_norm, error_if_nonfinite=True)
        grad = max(grad, float(policy.budget_head.weight.grad.norm()))
        a.optimizer.step()
    return first_error, grad


def fit(candidate, pair, signals, labels, track, validation, folder, log):
    started = perf_counter()
    seed, path = pair
    category, required, terminals = (track[key].ravel() for key in ("category", "required", "terminal"))
    count = len(category)
    policy = JointPolicy(candidate, signals, labels, seed)
    x, y = torch.from_numpy(signals[category]), torch.from_numpy(labels[category])
    draws = torch.from_numpy(v2.cadence.uniforms(pair, v2.cadence.PHASE)[:count])
    noise = torch.from_numpy(np.random.default_rng([*pair, 41027, 2]).standard_normal(count, dtype=np.float32))
    raw = {k: np.empty(count, dtype=dtype) for k, dtype in {
        "desk": np.int8, "latent": np.float32, "fraction": np.float32, "mean": np.float32,
        "reward": np.float64, "budget": np.float64, "routed": bool, "complete": bool,
    }.items()}
    updates = np.empty((count // v2.INTERVAL, 4), dtype=np.float64)
    for i, start in enumerate(range(0, count, v2.INTERVAL)):
        stop = start + v2.INTERVAL
        part = slice(start, stop)
        scale = exploration(start)
        with torch.no_grad():
            route, means, value = policy.forward(x[part], y[part])
            desk = (route.probs.cumsum(-1) < draws[part, None]).sum(-1).clamp_max(len(DESKS) - 1)
            normal = normal_for(means, desk, scale)
            latent = normal.loc + normal.scale * noise[part]
            fraction = squash_unit(latent)
            old_route, old_gauss = route.log_prob(desk), normal.log_prob(latent)
            bootstrap = 0.0
            if not terminals[stop - 1]:
                bootstrap = policy.forward(x[stop:stop + 1], y[stop:stop + 1])[2].item()
        cases, work, routes = category[part], required[part], desk.numpy()
        output = env.process(cases, work, routes, fraction.numpy())
        fixed = (env.process(cases, work, routes, env.DEFAULT_FRACTIONS[routes]).reward if policy.paired else None)
        err, grad = update(policy, (x[part], y[part]), desk, latent, old_route, old_gauss, value,
                           output.reward, terminals[part], bootstrap, scale, fixed)
        updates[i] = (scale, err, grad, bootstrap)
        values = output._asdict() | {"desk": routes, "latent": latent.numpy(), "fraction": fraction.numpy(),
                                     "mean": normal.loc.numpy()}
        for key in raw:
            raw[key][part] = values[key]
        if stop % (750 * LENGTH) == 0:
            log(f"{candidate} {seed}/{path}: {stop // LENGTH} episodes | last 100 reward "
                f"{raw['reward'][stop - 100 * LENGTH:stop].mean():.5f}")
    adam = optimizer_steps(policy.base, policy.budget_head.weight)
    require(adam == len(updates) * policy.base.K_epochs and updates[:, 2].max() > 0, "Budget head did not update")
    score, _ = measure(validation, *pick(policy, signals, labels))
    temp = folder.with_name(f".{folder.name}.pending")
    temp.mkdir(parents=True)
    policy.save(temp / "checkpoint.pt")
    np.savez_compressed(temp / "training.npz", **raw, updates=updates,
                        update_columns=["sampling_std", "preupdate_ratio_error", "budget_gradient", "bootstrap"])
    row = {"candidate": candidate, "seed": seed, "path": path, "steps": count, "ppo_updates": len(updates),
           "adam_updates": adam, "max_ratio_error": float(updates[:, 1].max()),
           "budget_head_change_norm": float(policy.budget_head.weight.detach().norm()),
           "checkpoint_sha256": digest(temp / "checkpoint.pt"), "validation": score,
           "seconds": perf_counter() - started}
    write_json(temp / "summary.json", row)
    temp.rename(folder)
    return row


def rank_selection(rows, controls):
    estimates = {}
    for candidate in CANDIDATES:
        on_validation = {r["seed"]: r["validation"]["reward"] - controls[r["seed"]] for r in rows
                         if r["candidate"] == candidate}
        require(set(controls) == set(on_validation), f"Incomplete validation trials: {candidate}")
        estimates[candidate] = {"paired_gain": on_validation, "worst_gain": min(on_validation.values()),
                                "mean_gain": float(np.mean(list(on_validation.values())))}
    chosen = max(CANDIDATES, key=lambda key: (estimates[key]["worst_gain"], estimates[key]["mean_gain"]))
    return chosen, estimates


def train(output, data):
    config, pairs, signals, labels, tracks, _ = data
    validation = validation_track()
    np.savez_compressed(output / "validation_track.npz", **validation)
    theory = optimum()
    write_csv(output / "theoretical_optima.csv", theory)
    write_csv(output / "previous_exploration.csv", archived_diagnostics(pairs, signals, labels, tracks))
    write_json(output / "protocol.json", {
        "environment": config["environment"], "resources": env.specification(),
        "track_archive_sha256": v2.ARCHIVE_SHA,
        "source_sha256": {path.name: digest(path) for path in SOURCES},
        "seed_pairs": pairs, "train_episodes": v2.EPISODES, "interval": v2.INTERVAL,
        "episode_steps": LENGTH, "epochs": v2.cadence.EPOCHS, "shared_lr": v2.LR, "budget_lr": BUDGET_LR,
        "candidates": CANDIDATES, "validation_rng": [VALIDATION_SEED, 41027, 3],
        "validation_episodes": VALIDATION_EPISODES, "validation_sha256": digest(output / "validation_track.npz"),
        "exploration_std": [INITIAL_SCALE, FINAL_SCALE], "anneal_episodes": ANNEAL_EPISODES,
        "selection": "highest worst paired validation reward gain, then highest mean paired gain",
        "final_evaluation": "only selected candidate and archived fixed Standard PPO",
    })

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)
    control_rows = []
    for seed, path in pairs:
        agent, state = archived_agent("standard-ppo", signals, labels, seed, path)
        desk, fraction, _ = v2.policy_moments(agent, signals, labels)
        actual, _ = measure(validation, desk, fraction)
        control_rows.append({"seed": seed, "path": path, "validation": actual,
                             "checkpoint": state.as_posix(), "sha256": digest(state)})
    rows = []
    for candidate in CANDIDATES:
        for pair in pairs:
            result = fit(candidate, pair, signals, labels, tracks[pair[1]], validation,
                         output / "validation_fits" / f"{candidate}--{pair[1]}", log)
            rows.append(result)
            log(f"{candidate} {pair[0]}/{pair[1]} complete | validation {result['validation']['reward']:.5f} "
                f"| {result['seconds']:.1f}s")
    controls = {row["seed"]: row["validation"]["reward"] for row in control_rows}
    candidate, estimates = rank_selection(rows, controls)
    write_json(output / "selection.json", {"selected": candidate, "validation_gains": estimates,
                                           "candidates": rows, "standard": control_rows})
    log(f"Validation locked: {candidate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = v2.input_data()
    args.output.mkdir(parents=True, exist_ok=True)
    require(not any(args.output.iterdir()), "Choose an empty output directory")
    train(args.output, data)


if __name__ == "__main__":
    main()
