"""Train mixed-action and fixed-budget PPO on isolated synthetic office tickets."""

import argparse
import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import platform
import statistics
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.nn.functional import one_hot

from scripts.audit_chapter3_synthetic_actions import (
    CASES, DEFAULT_FRACTION, WORK, office_example, squash_unit, write_json,
)


SEEDS = (11, 23, 37)
TEST_SEED = 20261209
TEST_EPISODES = 32
BUDGET_UNIT_COST = 0.05


@dataclass(frozen=True)
class Settings:
    horizon: int = 12
    rollout_steps: int = 128
    updates: int = 64
    epochs: int = 4
    minibatch: int = 64
    learning_rate: float = 0.003
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip: float = 0.2
    hidden: int = 24


class Outcome(NamedTuple):
    budget: float
    consumed: float
    completed: bool
    reward: float


def execute(case, route, fraction):
    if route not in range(len(CASES)) or not 0.0 <= fraction <= 1.0:
        raise ValueError("Expected a valid route and a budget fraction in [0, 1]")
    budget, consumed, complete, _ = office_example(case, route, fraction)
    # Reserved capacity, including unused capacity, has the same cost for every policy.
    return Outcome(float(budget), float(consumed), bool(complete), float(complete - BUDGET_UNIT_COST * budget))


class OfficeEpisodes:
    def __init__(self, seed, horizon):
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        self.position = 0
        self.case = int(self.rng.integers(len(CASES)))

    def step(self, route, fraction):
        outcome = execute(self.case, route, fraction)
        self.position = (self.position + 1) % self.horizon
        self.case = int(self.rng.integers(len(CASES)))
        return outcome, self.position == 0


class Pick(NamedTuple):
    route: torch.Tensor
    latent: torch.Tensor
    fraction: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor


class OfficePolicy(nn.Module):
    def __init__(self, joint, hidden):
        super().__init__()
        self.joint = joint
        self.encoder = nn.Sequential(nn.Linear(len(CASES), hidden), nn.Tanh())
        self.routes = nn.Linear(hidden, len(CASES))
        self.value = nn.Linear(hidden, 1)
        if joint:
            self.means = nn.Linear(hidden, len(CASES))
            nn.init.zeros_(self.means.weight)
            nn.init.zeros_(self.means.bias)
            self.raw_log_scale = nn.Parameter(torch.full((len(CASES),), 0.38))

    def forward(self, cases):
        features = self.encoder(one_hot(cases, len(CASES)).to(self.routes.weight.dtype))
        categorical = Categorical(logits=self.routes(features))
        means = self.means(features) if self.joint else None
        return categorical, means, self.value(features).squeeze(-1)

    def conditional_normal(self, means, route):
        mean = means.gather(-1, route.unsqueeze(-1)).squeeze(-1)
        log_scale = -1.0 + 2.0 * self.raw_log_scale.tanh()
        return Normal(mean, log_scale[route].exp())

    def pick(self, cases, greedy=False):
        categorical, means, value = self(cases)
        route = categorical.logits.argmax(dim=-1) if greedy else categorical.sample()
        log_prob = categorical.log_prob(route)
        if self.joint:
            normal = self.conditional_normal(means, route)
            latent = normal.loc if greedy else normal.sample()
            return Pick(route, latent, squash_unit(latent), log_prob + normal.log_prob(latent), value)
        return Pick(route, torch.zeros_like(value), torch.full_like(value, DEFAULT_FRACTION), log_prob, value)

    def replay(self, cases, route, latent):
        categorical, means, value = self(cases)
        log_prob = categorical.log_prob(route)
        if self.joint:
            # The fixed squashing Jacobian cancels in the ratio for the same sampled latent.
            log_prob = log_prob + self.conditional_normal(means, route).log_prob(latent)
        return log_prob, value

    def monitored_parameters(self):
        checked = {"route": self.routes.weight}
        if self.joint:
            checked.update(mean=self.means.weight, log_scale=self.raw_log_scale)
        return checked


def gae(rewards, values, done, bootstrap, gamma, decay):
    next_values = torch.cat((values[1:], bootstrap.reshape(1)))
    alive = (~done).to(values.dtype)
    deltas = rewards + gamma * alive * next_values - values
    advantages = torch.zeros_like(deltas)
    running = torch.zeros_like(bootstrap)
    for t in range(len(rewards) - 1, -1, -1):
        running = deltas[t] + gamma * decay * alive[t] * running
        advantages[t] = running
    return advantages


def clipped_policy_loss(log_ratio, advantages, clip):
    # Taking the limiting branch before exp is equivalent to the clipped PPO minimum.
    effective = torch.where(advantages >= 0, log_ratio.clamp_max(math.log1p(clip)),
                            log_ratio.clamp_min(math.log1p(-clip)))
    return -(advantages * effective.exp()).mean()


@torch.no_grad()
def collect(policy, env, settings):
    picks, cases, rewards, completed, ended = [], [], [], [], []
    for _ in range(settings.rollout_steps):
        case = env.case
        pick = policy.pick(torch.tensor(case))
        outcome, done = env.step(pick.route.item(), pick.fraction.item())
        picks.append(pick)
        cases.append(case)
        rewards.append(outcome.reward)
        completed.append(outcome.completed)
        ended.append(done)
    batch = Pick(*(torch.stack(items) for items in zip(*picks)))
    cases = torch.tensor(cases)
    rewards = torch.tensor(rewards)
    ended = torch.tensor(ended)
    bootstrap = policy(torch.tensor(env.case))[2]
    advantages = gae(rewards, batch.value, ended, bootstrap, settings.gamma, settings.gae_lambda)
    return cases, batch, advantages, {
        "reward": float(rewards.mean()), "completion": float(np.mean(completed)),
        "budget": float((1.0 + 8.0 * batch.fraction).mean()),
        "correct_route": float((batch.route == cases).float().mean()),
        "completed_episodes": int(ended.sum()), "terminal_end": bool(ended[-1]),
    }


def optimize(policy, optimizer, cases, batch, advantages, settings):
    with torch.no_grad():
        old_replayed, _ = policy.replay(cases, batch.route, batch.latent)
        ratio_error = float(((old_replayed - batch.log_prob).exp() - 1).abs().max())
        if not ratio_error <= 1e-5:
            raise ValueError(f"Likelihood mismatch before PPO update: {ratio_error:.3g}")
    returns = advantages + batch.value
    normalized = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    params = policy.monitored_parameters()
    norms = {name: 0.0 for name in params}
    for _ in range(settings.epochs):
        for ix in torch.randperm(len(cases)).split(settings.minibatch):
            log_prob, value = policy.replay(cases[ix], batch.route[ix], batch.latent[ix])
            actor_loss = clipped_policy_loss(log_prob - batch.log_prob[ix], normalized[ix], settings.clip)
            loss = actor_loss + 0.5 * (value - returns[ix]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            for name, param in params.items():
                norms[name] = max(norms[name], float(param.grad.norm()))
            optimizer.step()
    return {
        "initial_ratio_error": ratio_error,
        "route_grad": norms["route"], "mean_grad": norms.get("mean"), "log_scale_grad": norms.get("log_scale"),
        "adam_updates": int(optimizer.state[params["route"]]["step"].item()),
    }


def train(joint, seed, settings, log):
    torch.manual_seed(seed)
    policy = OfficePolicy(joint, settings.hidden)
    initial = {name: p.detach().clone() for name, p in policy.monitored_parameters().items()}
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings.learning_rate)
    env = OfficeEpisodes(seed, settings.horizon)
    method = "joint_ppo" if joint else "fixed_budget_ppo"
    for update in range(1, settings.updates + 1):
        cases, batch, advantages, metrics = collect(policy, env, settings)
        diagnostics = optimize(policy, optimizer, cases, batch, advantages, settings)
        log({
            "method": method, "seed": seed, "update": update,
            "steps": update * settings.rollout_steps, **metrics, **diagnostics,
        })
    checks = {}
    expected_steps = settings.updates * settings.epochs * math.ceil(settings.rollout_steps / settings.minibatch)
    for name, param in policy.monitored_parameters().items():
        movement = float((param.detach() - initial[name]).norm())
        count = int(optimizer.state[param]["step"].item())
        if not 0 < movement < math.inf or count != expected_steps:
            raise ValueError(f"Parameter update check failed for {method} {seed} {name}")
        checks[name] = {"weight_change_norm": movement, "adam_updates": count}
    return policy, checks


@torch.no_grad()
def evaluate(policy, method, seed, tickets, horizon):
    if policy is None:
        routes = tickets
        fractions = (WORK[tickets.numpy()] - 1.0) / 8.0
    else:
        pick = policy.pick(tickets, greedy=True)
        routes, fractions = pick.route, pick.fraction
    rows = []
    for index, (case, route, fraction) in enumerate(zip(tickets, routes, fractions, strict=True)):
        outcome = execute(int(case), int(route), float(fraction))
        rows.append({
            "method": method, "seed": seed, "episode": index // horizon, "step": index % horizon,
            "case": CASES[int(case)], "route": CASES[int(route)], "fraction": float(fraction),
            **outcome._asdict(), "correct_route": bool(case == route),
        })
    return rows


def summarize(rows):
    return {name: statistics.mean(row[name] for row in rows)
            for name in ("reward", "completed", "correct_route", "budget")}


def csv_writer(stream, first):
    writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    return writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty run directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = Settings()
    tickets = torch.tensor(np.random.default_rng(TEST_SEED).integers(len(CASES), size=TEST_EPISODES * settings.horizon))
    write_json(output / "config.json", {
        "scope": "independent two-category synthetic office simulation",
        "settings": asdict(settings), "seeds": SEEDS, "test_seed": TEST_SEED, "test_episodes": TEST_EPISODES,
        "cases": dict(zip(CASES, WORK.tolist(), strict=True)), "budget_range": [1.0, 9.0],
        "default_fraction": DEFAULT_FRACTION, "reserved_budget_unit_cost": BUDGET_UNIT_COST,
        "device": "cpu", "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
    })
    (output / "weights").mkdir()
    reference = evaluate(None, "known_work_rule", "", tickets, settings.horizon)
    summaries = {}
    with (output / "learning.csv").open("w", newline="", encoding="utf-8") as learning, \
            (output / "heldout.csv").open("w", newline="", encoding="utf-8") as heldout:
        writer = None

        def log(row):
            nonlocal writer
            if writer is None:
                writer = csv_writer(learning, row)
            writer.writerow(row)
            learning.flush()

        heldout_writer = csv_writer(heldout, reference[0])
        heldout_writer.writerows(reference)
        for joint, method in ((True, "joint_ppo"), (False, "fixed_budget_ppo")):
            summaries[method] = []
            for seed in SEEDS:
                policy, checks = train(joint, seed, settings, log)
                rows = evaluate(policy, method, seed, tickets, settings.horizon)
                metrics = summarize(rows)
                summaries[method].append({"seed": seed, **metrics, "heads": checks})
                heldout_writer.writerows(rows)
                heldout.flush()
                torch.save(policy.state_dict(), output / "weights" / f"{method}_{seed}.pt")
                print(f"{method} seed={seed} steps={settings.updates * settings.rollout_steps} "
                      f"reward={metrics['reward']:.5f} completion={metrics['completed']:.2%}", flush=True)
    paired = [a["reward"] - b["reward"] for a, b in zip(summaries["joint_ppo"], summaries["fixed_budget_ppo"], strict=True)]
    write_json(output / "summary.json", {
        "by_seed": summaries, "known_work_rule": summarize(reference),
        "paired_reward_difference": {"by_seed": dict(zip(SEEDS, paired, strict=True)),
                                     "mean": statistics.mean(paired), "sample_sd": statistics.stdev(paired)},
    })


if __name__ == "__main__":
    main()
