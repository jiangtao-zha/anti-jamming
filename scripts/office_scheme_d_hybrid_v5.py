"""Run a gated combination and four Scheme D training-stability interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v4 as v4
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import DESKS, LENGTH, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_hybrid_optimum import optimum
from scripts.office_markov_dynamics import optimizer_steps, track_fields
from scripts.train_synthetic_office_ppo import clipped_policy_loss, gae


v2 = v4.v2
HEAD, SPLIT, STANDARD, COMBO = "v4-head-lr", "v4-split-clip", v4.STANDARD, "combo"
V4_RUN = Path("results/workflow/office-scheme-d-hybrid-v4")
BASE_COMMIT = "b79aa230904c2e71f465047cd6cdc59865b4939d"
VALIDATION_SEED, VALIDATION_EPISODES = 90647, 191
CHANGES = {"rollout-16": {"rollout_steps": 16}, "kl-penalty": {"kl_weight": .5},
           "lr-decay": {"lr_end_factor": .2}, "grad-clip": {"max_grad_norm": .25}}
SOURCES = (*v4.SOURCES, "scripts/office_scheme_d_hybrid_v5.py", "tests/test_office_scheme_d_hybrid_v5.py")
UPDATE_COLUMNS = (
    "ratio_error", "route_grad", "mean_grad", "scale_grad", "adam", "bootstrap",
    "mean_kl", "max_kl", "mean_unclipped_grad", "grad_clip_rate", "body_lr", "head_lr",
)


@dataclass(frozen=True)
class Plan:
    head_lr: float = v4.HEAD_LR
    split: bool = False
    rollout_steps: int = v2.INTERVAL
    kl_weight: float = 0.0
    lr_end_factor: float = 1.0
    max_grad_norm: float = .5


HEAD_PLAN = Plan()
COMBO_PLAN = replace(HEAD_PLAN, split=True)


def validation_track():
    model = dynamics.kernel("D")
    states = dynamics.sample_states(model, [VALIDATION_SEED, 41027, 5], VALIDATION_EPISODES, LENGTH)
    track = track_fields(model.category[states])
    return track | {"required": env.service_times(track["category"], VALIDATION_SEED, heldout=True)}


def make_agent(plan, signals, labels, seed):
    agent = v4.make_variant("head-lr", v2.make_agent, "joint-cppo", signals, labels, seed)
    agent.optimizer.param_groups[-1]["lr"] = plan.head_lr
    agent.max_grad_norm = plan.max_grad_norm
    return agent


def lr_factor(update, total_updates, end_factor):
    if total_updates == 1:
        return 1.0
    return 1.0 + (end_factor - 1.0) * (update / (total_updates - 1))


class Actions(NamedTuple):
    desk: torch.Tensor
    latent: torch.Tensor
    value: torch.Tensor
    route_score: torch.Tensor
    normal_score: torch.Tensor
    logits: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


@torch.no_grad()
def sample(agent, x, y, draws, noise):
    # Keep the same eight-item BN cohorts when the trajectory buffer contains more than one.
    parts = []
    for start in range(0, len(x), agent.minibatch_size):
        ix = slice(start, start + agent.minibatch_size)
        route, normal, value = v2.distributions(agent, x[ix], y[ix])
        desk = (route.probs.cumsum(-1) < draws[ix, None]).sum(-1).clamp_(max=len(DESKS) - 1)
        latent = normal.loc + normal.scale * noise[ix]
        parts.append(Actions(desk, latent, value, route.log_prob(desk), normal.log_prob(latent),
                             route.logits, normal.loc, normal.scale))
    return Actions(*(torch.cat(items) for items in zip(*parts, strict=True)))


def policy_kl(logits, mean, std, route, normal):
    categorical = (logits.exp() * (logits - route.logits)).sum(-1)
    scale_ratio = std / normal.scale
    shift = (mean - normal.loc) / normal.scale
    gaussian = -scale_ratio.log() + .5 * (scale_ratio.square() + shift.square() - 1)
    return (categorical + gaussian).mean().clamp_min(0)


def optimize(agent, plan, x, y, act, reward, terminal, bootstrap):
    advantages = gae(torch.as_tensor(reward, dtype=act.value.dtype), act.value, torch.as_tensor(terminal),
                     act.value.new_tensor(bootstrap), agent.gamma, agent.gae_lambda)
    returns = advantages + act.value
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    actor = agent.actor
    monitored = (actor.discrete_head.weight, actor.continuous_mean_head.weight, actor.continuous_log_std_head.weight)
    parameters = [p for group in agent.optimizer.param_groups for p in group["params"]]
    norms = [0.0, 0.0, 0.0]
    observed_kl, observed_norm = [], []
    size = agent.minibatch_size
    n_cohorts = len(x) // size
    old_score = act.route_score + act.normal_score
    for epoch in range(agent.K_epochs):
        cohorts = (0,) if n_cohorts == 1 else torch.randperm(n_cohorts).tolist()
        for batch, cohort in enumerate(cohorts):
            ix = torch.randperm(size) + cohort * size
            routes, normal, prediction = v2.distributions(agent, x[ix], y[ix])
            route_score = routes.log_prob(act.desk[ix])
            normal_score = normal.log_prob(act.latent[ix])
            if plan.split:
                rd = route_score - act.route_score[ix]
                rc = normal_score - act.normal_score[ix]
                ratios = torch.stack((rd, rc))
                actor_loss = v4.split_actor_loss(rd, rc, normalized[ix], agent.eps_clip)
            else:
                ratios = route_score + normal_score - old_score[ix]
                actor_loss = clipped_policy_loss(ratios, normalized[ix], agent.eps_clip)
            if epoch == 0 and batch == 0:
                ratio_error = float(ratios.detach().expm1().abs().max())
                require(ratio_error < 1e-4, f"Action replay failed before first update: {ratio_error:.3g}")
            actor_loss = actor_loss - agent.entropy_coef * routes.entropy().mean()
            with torch.set_grad_enabled(plan.kl_weight > 0):
                kl = policy_kl(act.logits[ix], act.mean[ix], act.std[ix], routes, normal)
            observed_kl.append(float(kl.detach()))
            if plan.kl_weight:
                actor_loss = actor_loss + plan.kl_weight * kl
            clipped = act.value[ix] + (prediction - act.value[ix]).clamp(-agent.value_clip_eps, agent.value_clip_eps)
            value_loss = (prediction - returns[ix]).square().mean()
            if agent.value_clip:
                value_loss = torch.maximum(value_loss, (clipped - returns[ix]).square().mean())
            loss = actor_loss + .5 * value_loss
            require(torch.isfinite(loss), "Nonfinite PPO loss")
            agent.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            preclip = nn.utils.clip_grad_norm_(parameters, agent.max_grad_norm, error_if_nonfinite=True)
            observed_norm.append(float(preclip))
            for i, parameter in enumerate(monitored):
                norms[i] = max(norms[i], float(parameter.grad.norm()))
            agent.optimizer.step()
    group = agent.optimizer.param_groups
    return (ratio_error, *norms, optimizer_steps(agent, monitored[0]), bootstrap,
            float(np.mean(observed_kl)), max(observed_kl), float(np.mean(observed_norm)),
            sum(n > agent.max_grad_norm for n in observed_norm) / len(observed_norm), group[0]["lr"], group[-1]["lr"])


def fit(arm, plan, pair, signals, labels, track, validation, folder, log=print):
    started = perf_counter()
    seed, path = pair
    category, required, terminal = (track[k].ravel() for k in ("category", "required", "terminal"))
    count, size = len(category), plan.rollout_steps
    require(count > 0 and count % size == 0 and size % v2.INTERVAL == 0, "Incomplete PPO batch")
    agent = make_agent(plan, signals, labels, seed)
    initial = baseline.fingerprint(agent)
    lrs = [group["lr"] for group in agent.optimizer.param_groups]
    x, y = torch.from_numpy(signals[category]), torch.from_numpy(labels[category])
    draws = torch.from_numpy(v2.cadence.uniforms(pair, v2.cadence.PHASE)[:count])
    noise = torch.from_numpy(np.random.default_rng([*pair, 41027, 2]).standard_normal(count, dtype=np.float32))
    raw = {name: np.empty(count, dtype=dtype) for name, dtype in {
        "desk": np.int8, "latent": np.float32, "fraction": np.float64, "reward": np.float64,
        "routed": bool, "complete": bool, "budget": np.float64, "used": np.float64,
        "old_score": np.float32, "value": np.float32, "normal_mean": np.float32, "normal_std": np.float32,
    }.items()}
    updates = np.empty((count // size, len(UPDATE_COLUMNS)), dtype=np.float64)
    for index, stop in enumerate(range(size, count + 1, size)):
        part = slice(stop - size, stop)
        act = sample(agent, x[part], y[part], draws[part], noise[part])
        fraction = squash_unit(act.latent).numpy()
        outcome = env.process(category[part], required[part], act.desk.numpy(), fraction)
        bootstrap = (0.0 if terminal[stop - 1] else
                     v2.ARCHIVE_FACTORY.critic_at_cut(agent, x[stop:stop + 1], y[stop:stop + 1]))
        multiplier = lr_factor(index, len(updates), plan.lr_end_factor)
        for group, lr in zip(agent.optimizer.param_groups, lrs, strict=True):
            group["lr"] = lr * multiplier
        updates[index] = optimize(agent, plan, x[part], y[part], act, outcome.reward, terminal[part], bootstrap)
        values = outcome._asdict() | {
            "desk": act.desk.numpy(), "latent": act.latent.numpy(), "fraction": fraction,
            "old_score": (act.route_score + act.normal_score).numpy(), "value": act.value.numpy(),
            "normal_mean": act.mean.numpy(), "normal_std": act.std.numpy(),
        }
        for name in raw:
            raw[name][part] = values[name]
        if stop % (750 * LENGTH) == 0:
            log(f"{arm} {seed}/{path}: {stop // LENGTH} episodes | "
                f"last 100 reward {raw['reward'][stop - 100 * LENGTH:stop].mean():.5f}")
    adam = optimizer_steps(agent, agent.actor.continuous_mean_head.weight)
    require(adam == updates[-1, 4] == count // v2.INTERVAL * agent.K_epochs, "Adam count differs")
    heldout, actions = v2.evaluate(agent, signals, labels, validation)
    pending = folder.with_name(f".{folder.name}.pending")
    pending.mkdir(parents=True)
    agent.save(str(pending / "checkpoint.pt"))
    np.savez_compressed(pending / "rollout.npz", **raw)
    np.savez_compressed(pending / "updates.npz", records=updates, columns=UPDATE_COLUMNS)
    np.savez_compressed(pending / "validation_actions.npz", **actions)
    record = {"arm": arm, "seed": seed, "path": path, "plan": asdict(plan), "validation": heldout,
              "initial_weight_sha256": initial, "final_weight_sha256": baseline.fingerprint(agent),
              "checkpoint_sha256": digest(pending / "checkpoint.pt"), "ppo_updates": len(updates),
              "adam_updates": adam, "seconds": perf_counter() - started}
    write_json(pending / "trial.json", record)
    pending.rename(folder)
    return record


def folder_for(run, arm, path):
    if arm == STANDARD:
        return v4.folder_for(V4_RUN, STANDARD, path)
    if arm in (HEAD, SPLIT):
        return v4.folder_for(V4_RUN, arm.removeprefix("v4-"), path)
    return run / "fits" / f"{arm}--{path}"


def validate_control(run, arm, pair, signals, labels, validation, past):
    seed, path = pair
    target = STANDARD if arm == STANDARD else arm.removeprefix("v4-")
    folder = folder_for(run, arm, path)
    check = digest(folder / "checkpoint.pt")
    require(check == past[(target, seed)]["checkpoint_sha256"], "Archived V4 control weights differ")
    agent = v4.checkpoint(folder, target, signals, labels, seed)
    summary, _ = v2.evaluate(agent, signals, labels, validation)
    return {"arm": arm, "seed": seed, "path": path, "checkpoint_sha256": check, "validation": summary}


def reward_statistics(rows):
    results = {}
    for arm in dict.fromkeys(row["arm"] for row in rows):
        scores = {str(r["seed"]): r["validation"]["reward"] for r in rows if r["arm"] == arm}
        require(set(scores) == {"42", "43", "44"}, f"Incomplete validation for {arm}")
        values = list(scores.values())
        results[arm] = {"by_seed": scores, "mean": float(np.mean(values)),
                        "minimum": min(values), "sd": float(np.std(values, ddof=1))}
    return results


def combination_gate(rows):
    summary = reward_statistics(rows)
    mean_floor = max(summary[arm]["mean"] for arm in (HEAD, SPLIT))
    worst_floor = max(summary[arm]["minimum"] for arm in (HEAD, SPLIT))
    both_hold = summary[COMBO]["mean"] >= mean_floor and summary[COMBO]["minimum"] >= worst_floor
    improves = summary[COMBO]["mean"] > mean_floor or summary[COMBO]["minimum"] > worst_floor
    reference = COMBO if both_hold and improves else HEAD
    return {"reference": reference, "passed": reference == COMBO, "mean_floor": mean_floor,
            "worst_floor": worst_floor, "metrics": summary}


def lock_final(reference, rows):
    metrics = reward_statistics(rows)
    pool = [arm for arm in (reference, *CHANGES) if metrics[arm]["mean"] >= metrics[reference]["mean"]]
    chosen = max(pool, key=lambda arm: (metrics[arm]["minimum"], metrics[arm]["mean"], -metrics[arm]["sd"]))
    return chosen, metrics


def train_job(args):
    run, arm, plan, pair, signals, labels, track, validation = args
    v4.setup_torch()
    result = fit(arm, plan, pair, signals, labels, track, validation, folder_for(run, arm, pair[1]))
    print(f"{arm} {pair[0]}/{pair[1]} | validation {result['validation']['reward']:.5f}"
          f" | {result['seconds']:.1f}s", flush=True)
    return result


def train(run, data, workers):
    config, pairs, signals, labels, tracks, _ = data
    protocol = read_json(V4_RUN / "protocol.json")
    require(protocol["source_hashes"] == {name: digest(Path(name)) for name in v4.SOURCES}
            and protocol["environment"] == config["environment"] and protocol["resources"] == env.specification(),
            "V4 analysis inputs changed")
    earlier = {(r["arm"], r["seed"]): r for r in read_json(V4_RUN / "selection.json")["validation_rows"]}
    validation = validation_track()
    np.savez_compressed(run / "validation_track.npz", **validation)
    write_csv(run / "theoretical_optima.csv", optimum())
    write_json(run / "protocol.json", {
        "base_commit": BASE_COMMIT, "source_hashes": {name: digest(Path(name)) for name in SOURCES},
        "environment": config["environment"], "resources": env.specification(), "training": protocol["training"],
        "v4_selection_sha256": digest(V4_RUN / "selection.json"),
        "validation_rng": [VALIDATION_SEED, 41027, 5], "validation_sha256": digest(run / "validation_track.npz"),
        "combo": asdict(COMBO_PLAN), "fallback": asdict(HEAD_PLAN), "one_change_each": CHANGES,
        "gate": "combo matches or beats both single-arm validation mean and minimum, improving at least one",
        "final_lock": "keep reference eligible; among plans with mean >= reference, maximize worst seed, then mean, then lower SD",
        "final_test": "original test evaluated only for the locked CPPO and archived Standard PPO",
    })
    records = [validate_control(run, arm, pair, signals, labels, validation, earlier)
               for arm in (HEAD, SPLIT, STANDARD) for pair in pairs]
    write_json(run / "archived_controls.json", records)

    def jobs(plans):
        return [(run, name, plan, pair, signals, labels, tracks[pair[1]], validation)
                for name, plan in plans.items() for pair in pairs]

    print("Starting three combination trials before the stability study.", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        records.extend(pool.map(train_job, jobs({COMBO: COMBO_PLAN})))
        gate = combination_gate(records)
        write_json(run / "combination_gate.json", gate)
        reference = gate["reference"]
        base = COMBO_PLAN if reference == COMBO else HEAD_PLAN
        print(f"Combination gate: {reference} is the reference.", flush=True)
        records.extend(pool.map(train_job, jobs({name: replace(base, **delta) for name, delta in CHANGES.items()})))
    chosen, metrics = lock_final(reference, records)
    write_json(run / "selection.json", {"selected_arm": chosen, "reference_arm": reference,
                                        "validation_rows": records, "metrics": metrics})
    print(f"Validation locked {chosen}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    v4.setup_torch()
    args.run.mkdir(parents=True, exist_ok=True)
    require(not any(args.run.iterdir()), "Select an empty run directory")
    train(args.run, v2.input_data(), args.workers)
