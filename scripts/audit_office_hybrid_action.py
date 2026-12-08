"""Audit whether the sealed Scheme D office benchmark can execute joint actions."""

import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import AffineTransform, MultivariateNormal, TanhTransform, TransformedDistribution

from rl_framework.config import Config
from rl_framework.ppo_agent import Actor, PPOAgent
from rl_framework.utils import RolloutBuffer
from scripts import office_scheme_d_lr as study
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, TICKETS, score_choices, write_csv


SOURCE = Path("results/workflow/office-d-lr-001/formal")
MANIFEST_SHA = "16b538e4d98e7c7b6c63f91442bb8ad1d5d05e80a94c7466c48d0703dee2f42e"
cadence, reference, replay, prior = study.cadence, study.reference, study.replay, study.prior
FRACTIONS = np.linspace(0, 1, 21)
PROBE_BATCH = 8192
SEED = 20261208


def sealed_sources():
    manifest = read_json(prior.checked_file(SOURCE / "manifest.json", MANIFEST_SHA))["files"]

    def sealed(relative):
        name = Path(relative).as_posix()
        return prior.checked_file(SOURCE / name, manifest[name])

    meta = read_json(sealed("metadata.json"))
    replay.compare(meta["sources"], reference.file_hashes(Path.cwd(), study.SOURCES), "Sealed office trainer sources")
    return meta, sealed


def archived_architecture(meta, sealed, signals, labels):
    records, dimensions = [], {}
    for policy, mode in reference.MODES.items():
        actor_agent = reference.archive.make_agent(mode, signals, labels, meta["train_pairs"][0][0])
        with torch.no_grad():
            actor_agent.feature_extractor.eval()
            features = actor_agent.feature_extractor(torch.from_numpy(signals), torch.from_numpy(labels))
        dimensions[policy] = {
            "category_dimensions": labels.shape[-1],
            "prototype_shape": list(signals.shape[1:]) if policy == "CPPO" else None,
            "encoded_dimensions": features.shape[-1],
            "embedding_dimensions": actor_agent.feature_extractor.fc[0].out_features if policy == "CPPO" else features.shape[-1],
            "shared_actor_hidden": [layer.out_features for layer in actor_agent.actor.shared if isinstance(layer, torch.nn.Linear)],
            "discrete_logits": actor_agent.actor.num_discrete,
            "continuous_dimensions": actor_agent.actor.num_continuous,
            "critic_output_dimensions": int(actor_agent.critic(features).shape[-1]),
        }
        for init, path_seed in meta["train_pairs"]:
            fit = cadence.fit_dir(SOURCE, 8, policy, path_seed).relative_to(SOURCE)
            checkpoint = torch.load(sealed(fit / reference.CHECKPOINTS[policy]), weights_only=True, map_location="cpu")
            present = [name for name in checkpoint["actor"] if name.startswith("continuous_")]
            records.append({"policy": policy, "init_seed": init, "path_seed": path_seed,
                            "continuous_action": checkpoint["continuous_action"], "continuous_head_parameters": present})
    return dimensions, records


def scan_parameters(test):
    """Sweep unused candidate values while scoring the actual office choices."""
    category = test["category"]
    records = []
    rewards_by_context = {}
    for fraction in FRACTIONS:
        correct = CORRECT_DESK[category]
        for name, chosen in (("correct_department", correct), ("wrong_department", (correct + 1) % len(DESKS))):
            records.append({"metric_group": "whole_holdout", "ticket": "all", "department": name,
                            "proposed_normalized_parameter": float(fraction),
                            "mean_reward": score_choices(category, chosen)["greedy_hit"]})
        for ticket, name in enumerate(TICKETS):
            selected = category == ticket
            for department, label in enumerate(DESKS):
                value = float((CORRECT_DESK[category[selected]] == department).mean())
                records.append({"metric_group": "ticket_department", "ticket": name, "department": label,
                                "proposed_normalized_parameter": float(fraction), "mean_reward": value})
                rewards_by_context.setdefault((name, label), []).append(value)
    return records, max(max(values) - min(values) for values in rewards_by_context.values())


class CapturedRollout(Exception):
    """Stop the live office rollout before its first optimizer update."""


def capture_office_rollout(policy, initial, path_seed, track, signals, labels, offered, output):
    captured = {}
    original_factory = reference.archive.make_agent

    def agent_with_probe(*args, **kwargs):
        agent = original_factory(*args, **kwargs)
        forward = agent.actor.forward

        def with_additional_output(features):
            distribution, _, _ = forward(features)
            unused = features.new_full((features.shape[0], 1), offered)
            return distribution, unused, torch.ones_like(unused)

        agent.actor.forward = with_additional_output
        return agent

    class CaptureBuffer(RolloutBuffer):
        def store(self, *args, **kwargs):
            super().store(*args, **kwargs)
            if len(self) == cadence.MINIBATCH:
                data = self.get_tensors("cpu")
                captured.update({
                    "actor_extra_output": offered,
                    "continuous_buffer_shape": list(data["continuous_actions"].shape),
                    "actions": data["discrete_actions"].tolist(),
                    "rewards": data["rewards"].tolist(),
                    "log_probabilities": data["logprobs"].tolist(),
                })
                raise CapturedRollout

    batch = {k: v[:3] for k, v in track.items()}
    with patch.object(reference.archive, "make_agent", side_effect=agent_with_probe), patch.object(
            reference.archive, "Config", study.low_config), patch.object(cadence, "RolloutBuffer", CaptureBuffer):
        try:
            cadence.fit(output, 8, policy, (initial, path_seed), batch, signals, labels, {}, 1)
        except CapturedRollout:
            return captured
    raise RuntimeError("Expected to capture the buffer before its first update")


@torch.no_grad()
def probability_probe():
    torch.manual_seed(SEED)
    actor = Actor(4, len(DESKS), 1, hidden_dim=8)
    inputs = torch.zeros((PROBE_BATCH, 4))
    actor.continuous_mean_head.weight.zero_()
    actor.continuous_mean_head.bias.zero_()
    actor.continuous_log_std_head.weight.zero_()
    actor.continuous_log_std_head.bias.fill_(np.log(4.0))
    discrete, u, sampled = actor.sample_action(inputs)
    recomputed, entropy = actor.evaluate_action(inputs, discrete, u)
    category, mean, named_std = actor(inputs)
    # Match the current implementation's Gaussian and check the complete [0, 1] transformation.
    base = MultivariateNormal(mean, covariance_matrix=torch.diag_embed(named_std))
    interior = (u[:, 0] >= 0.02) & (u[:, 0] <= 0.98)
    good = u[interior]
    local_base = MultivariateNormal(mean[interior], covariance_matrix=torch.diag_embed(named_std[interior]))
    local = TransformedDistribution(local_base, [TanhTransform(), AffineTransform(loc=0.5, scale=0.5)])
    expected = local.log_prob(good) + category.log_prob(discrete)[interior]
    error = (expected - sampled[interior]).numpy()
    nonendpoint = (u[:, 0] > 0) & (u[:, 0] < 1)
    latent = torch.atanh(2 * u[nonendpoint, 0] - 1).numpy()
    roundtrip = float((sampled[interior] - recomputed[interior]).abs().max())
    actor.continuous_log_std_head.bias.fill_(actor.log_std_max)
    torch.manual_seed(SEED + 1)
    action, stress_u, old = actor.sample_action(inputs)
    restored, _ = actor.evaluate_action(inputs, action, stress_u)
    log_ratio = restored - old
    endpoints = (stress_u[:, 0] == 0) | (stress_u[:, 0] == 1)
    return {
        "dimensions": actor.num_continuous,
        "discrete_categories": actor.num_discrete,
        "sampling_rule": "Categorical × independent diagonal Gaussian, then tanh and affine to [0,1]",
        "conditioned_on_selected_department": False,
        "samples_per_setting": PROBE_BATCH,
        "named_std": float(named_std[0, 0]),
        "actual_gaussian_std": float(base.stddev[0, 0]),
        "empirical_latent_variance_without_exact_endpoints": float(latent.var()),
        "interior_samples": int(interior.sum()),
        "interior_roundtrip_max_log_probability_error": roundtrip,
        "omitted_log_density_offset_mean": float(error.mean()),
        "omitted_log_density_offset_expected": float(np.log(2)),
        "base_joint_entropy_reported": float(entropy[0]),
        "continuous_entropy_regularizer": "Gaussian entropy before the affine and tanh transform",
        "stress_log_std": actor.log_std_max,
        "stress_exact_endpoint_samples": int(endpoints.sum()),
        "stress_unchanged_policy_log_ratio_max_abs": float(log_ratio.abs().max()),
        "stress_ratio_outside_ppo_clip": int(((log_ratio < np.log(0.8)) | (log_ratio > np.log(1.2))).sum()),
        "stress_sample_min": float(stress_u.min()),
        "stress_sample_max": float(stress_u.max()),
    }


def smoke_update(meta, signals, labels, track):
    """One disposable PPO update tests score flow, not continuous task utility."""
    init = meta["train_pairs"][0][0]
    locked = meta["locked_ppo_settings"]
    defaults = Config()
    cfg = SimpleNamespace(**(locked["ppo_parameters"] | {"lr": meta["learning_rate"]}),
                          max_continuous_dim=1, log_std_min=defaults.log_std_min, log_std_max=defaults.log_std_max)

    def build(*args, **kwargs):
        return PPOAgent(*args, **(kwargs | {"continuous_action": True}))

    with patch.object(reference.archive, "Config", return_value=cfg), patch.object(
            reference.archive, "PPOAgent", side_effect=build):
        agent = reference.archive.make_agent(reference.MODES["CPPO"], signals, labels, init)

    states = track["category"][0, :9]
    x, y = torch.from_numpy(signals[states]), torch.from_numpy(labels[states])
    buffer = RolloutBuffer()
    with torch.no_grad():
        features = agent.feature_extractor(x[:8], y[:8])
        action, parameters, logp = agent.actor.sample_action(features)
        values = agent.critic(features).squeeze(-1)
        boot = reference.archive.critic_at_cut(agent, x[8:9], y[8:9])
        for i, state in enumerate(states[:8]):
            buffer.store(signals[state], labels[state], int(action[i]), parameters[i].numpy(), float(logp[i]),
                         int(action[i]) == int(CORRECT_DESK[state]), False, float(values[i]))
        buffer.rewards[-1] += agent.gamma * boot
    heads = {"discrete": agent.actor.discrete_head, "mean": agent.actor.continuous_mean_head,
             "log_std": agent.actor.continuous_log_std_head}
    before = {k: layer.weight.detach().clone() for k, layer in heads.items()}
    agent.update(buffer)
    stats = {}
    for name, layer in heads.items():
        grad = layer.weight.grad
        require(grad is not None and torch.isfinite(grad).all(), f"Invalid {name} gradient")
        stats[name] = {"weight_gradient_l2": float(torch.linalg.norm(grad)),
                       "weight_change_l2": float(torch.linalg.norm(layer.weight.detach() - before[name])),
                       "actual_adam_steps": int(agent.optimizer.state[layer.weight]["step"].item())}
    return {"environment_reward": "existing binary desk correctness",
            "ppo_updates_in_disposable_probe": 1, "batch": 8, "synthetic_continuous_dimensions": 1,
            "buffer_cleared": len(buffer) == 0, "heads": stats}


def execute(output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Choose an empty audit directory")
    meta, sealed = sealed_sources()
    holdout_path = sealed(meta["holdout"]["path"])
    test = replay.arrays(holdout_path, reference.TRACK_FIELDS)
    signals, labels = replay.prototypes()
    stored_prototypes = replay.arrays(sealed("prototypes.npz"), ("signal", "onehot"))
    replay.same_array(signals, stored_prototypes["signal"], "Archived office prototypes")
    replay.same_array(labels, stored_prototypes["onehot"], "Archived category codes")
    original_init, path_seed = meta["train_pairs"][0]
    train = replay.arrays(sealed(f"tracks/scheme-d--train-{path_seed}.npz"), reference.TRACK_FIELDS)
    dimensions, baseline = archived_architecture(meta, sealed, signals, labels)
    scan, variation = scan_parameters(test)
    captured = {}
    for policy in reference.MODES:
        left, right = [capture_office_rollout(policy, original_init, path_seed, train, signals, labels, v, output)
                       for v in (0.0, 1.0)]
        replay.compare({k: v for k, v in left.items() if k != "actor_extra_output"},
                       {k: v for k, v in right.items() if k != "actor_extra_output"}, "Offered value cannot enter office rollout")
        captured[policy] = [left, right]
    probability = probability_probe()
    gradients = smoke_update(meta, signals, labels, train)
    task_score_parameters = list(inspect.signature(score_choices).parameters)
    paths = test["category"]
    per_category = [len(np.unique(signals[paths[paths == c]].reshape(-1, int(np.prod(signals.shape[1:]))), axis=0))
                    for c in range(len(TICKETS))]
    gates = {
        "continuous_parameters_reach_existing_buffer": all(r[0]["continuous_buffer_shape"][1] > 0 for r in captured.values()),
        "measurable_continuous_effect_on_existing_reward": variation > 1e-12,
        "interior_joint_log_density_matches_affine_transform": abs(probability["omitted_log_density_offset_mean"]) < 1e-4,
        "unchanged_policy_ratio_in_clip_under_boundary_probe": probability["stress_ratio_outside_ppo_clip"] == 0,
    }
    write_csv(output / "parameter_scan.csv", scan)
    write_json(output / "audit.json", {
        "scope": "synthetic office tickets only", "source_manifest_sha256": MANIFEST_SHA,
        "holdout_sha256": digest(holdout_path), "holdout_episodes": len(paths), "holdout_steps": paths.size,
        "formal_training_runs": 0, "formal_stage": "PASS" if all(gates.values()) else "BLOCKED",
        "baseline_checkpoints": baseline, "architecture": dimensions,
        "office_reward_arguments": task_score_parameters, "office_reward": "one iff department matches ticket category",
        "office_transition_depends_on_action": False, "office_has_continuous_default_or_range": False,
        "unique_prototypes_per_category": dict(zip(TICKETS, per_category, strict=True)),
        "normalized_values_scanned": len(FRACTIONS), "ticket_department_cases": len(TICKETS) * len(DESKS),
        "largest_reward_change_with_offered_parameter": variation, "paired_live_rollout_capture": captured,
        "probability_probe_seed": SEED, "joint_probability_probe": probability,
        "disposable_gradient_probe": gradients, "gates": gates,
    })
    print(f"Scanned {len(FRACTIONS)} offered values across {len(TICKETS) * len(DESKS)} ticket/department pairs. "
          f"Largest reward change: {variation:.6g}. Formal stage: {'PASS' if all(gates.values()) else 'BLOCKED'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    execute(args.output)


if __name__ == "__main__":
    main()
