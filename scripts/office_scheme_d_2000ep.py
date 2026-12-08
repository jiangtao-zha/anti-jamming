"""Train Scheme D from scratch with the archived 1,000-episode RNG prefix."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from shutil import copyfile
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from rl_framework.utils import RolloutBuffer
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_markov_dynamics import model_probabilities, optimizer_steps, policy_slug, projection_digest
from scripts import office_scheme_d_1000ep as prior


reference, replay = prior.reference, prior.replay
ARCHIVE = Path("results/workflow/office-d-1000-001/formal")
ARCHIVE_SHA = "fdf305dc3ce87487756218923f252144c7d0b27010cbfd06a976ff47a3e2c2c5"
PREFIX = 1000
STAGES = {"smoke": (16, 1), "formal": (PREFIX, 3)}
SOURCES = (*prior.SOURCES, "scripts/office_scheme_d_2000ep.py")
WINDOWS = ((1, 100), (901, 1000), (1801, 1900), (1901, 2000))


def archived(name, inventory):
    relative = Path(name).as_posix()
    return prior.checked_file(ARCHIVE / relative, inventory[relative])


def source():
    manifest = read_json(prior.checked_file(ARCHIVE / "manifest.json", ARCHIVE_SHA))["files"]
    config = read_json(archived("metadata.json", manifest))
    for name, sha in config["sources"].items():
        prior.checked_file(Path(name), sha)
    settings = prior.run_settings("formal")
    replay.compare({key: config[key] for key in settings}, settings, "Archived D hyperparameters and seed pairs")
    model = dynamics.kernel("D")
    dynamics.check_kernel(model)
    replay.compare(config["environment"]["matrix"], model.matrix.tolist(), "Locked D kernel")
    seed, _, track = prior.holdout(model, "formal")
    path = archived(config["holdout"]["path"], manifest)
    prior.check_track(replay.arrays(path, reference.TRACK_FIELDS), track)
    return manifest, config, model, seed, track, path


def schedule(stage):
    prefix, count = STAGES[stage]
    return prefix, [tuple(p) for p in prior.run_settings("formal")["train_pairs"][:count]]


def paths_for(model, path_seed, prefix, inventory):
    rng = np.random.default_rng([path_seed, PREFIX, 1])
    first = dynamics.sample_states(model, rng, PREFIX, LENGTH)
    saved = archived(f"tracks/scheme-d--train-{path_seed}.npz", inventory)
    prior.check_track(prior.make_track(model, first), replay.arrays(saved, reference.TRACK_FIELDS))
    second = dynamics.sample_states(model, rng, PREFIX, LENGTH)
    return prior.make_track(model, np.concatenate([first[:prefix], second[:prefix]]))


def action_uniforms(pair, prefix):
    rng = np.random.default_rng([*pair, PREFIX, 2])
    return rng.random(2 * PREFIX * LENGTH, dtype=np.float32).reshape(2, PREFIX, LENGTH)[:, :prefix].ravel()


def progress_checkpoints(prefix):
    return (prefix, 2 * prefix) if prefix != PREFIX else tuple(range(PREFIX, 2 * PREFIX + 1, 250))


def inspect_policy(agent, signals, labels):
    training = agent.feature_extractor.training
    rng_state = torch.get_rng_state()
    try:
        table = model_probabilities(agent, signals, labels)
    finally:
        agent.feature_extractor.train(training)
    require(torch.equal(rng_state, torch.get_rng_state()), "Read-only evaluation changed training RNG")
    return table


def fit(output, policy, pair, track, signals, labels, holdouts, prefix):
    """Use the original PPO updates with an uninterrupted action and trajectory stream."""
    started = perf_counter()
    init_seed, path_seed = pair
    category = track["category"]
    states, ends = category.ravel(), track["terminal"].ravel()
    uniform = action_uniforms(pair, prefix)
    draws = torch.from_numpy(uniform)
    x = torch.from_numpy(signals[states])
    y = torch.from_numpy(labels[states])
    log = {"action": np.empty(states.size, dtype=np.int64), "reward": np.empty(states.size, dtype=np.int8),
           "target_reward": np.empty(states.size, dtype=np.float32), "draw": uniform,
           "probability": np.empty((states.size, len(DESKS)), dtype=np.float32),
           "log_probability": np.empty(states.size, dtype=np.float32), "value": np.empty(states.size, dtype=np.float32)}
    agent = reference.archive.make_agent(reference.MODES[policy], signals, labels, init_seed)
    initial_projection = projection_digest(agent) if policy == "CPPO" else None
    buffer = RolloutBuffer()
    updates, milestones = [], {}
    checkpoints = progress_checkpoints(prefix)
    for stop in range(reference.INTERVAL, len(states) + 1, reference.INTERVAL):
        start = stop - reference.INTERVAL
        block = slice(start, stop)
        with torch.no_grad():
            features = agent.feature_extractor(x[block], y[block])
            distribution, _, _ = agent.actor(features)
            action = (distribution.probs.cumsum(-1) < draws[block, None]).sum(-1).clamp_(max=len(DESKS) - 1)
            log["action"][block] = action.numpy()
            log["probability"][block] = distribution.probs.numpy()
            log["log_probability"][block] = distribution.log_prob(action).numpy()
            log["value"][block] = agent.critic(features).squeeze(-1).numpy()
        reward = log["action"][block] == CORRECT_DESK[states[block]]
        log["reward"][block] = reward
        for i in range(start, stop):
            code = states[i]
            buffer.store(signals[code], labels[code], int(log["action"][i]), reference.archive.EMPTY_ACTION,
                         float(log["log_probability"][i]), float(log["reward"][i]), bool(ends[i]), float(log["value"][i]))
        episode, boundary = divmod(stop - 1, LENGTH)
        position, done = boundary + 1, bool(ends[stop - 1])
        require(len(buffer) == reference.INTERVAL and done == (position == LENGTH), "Invalid rollout boundary")
        continuation = 0.0 if done else reference.archive.critic_at_cut(agent, x[stop:stop + 1], y[stop:stop + 1])
        buffer.rewards[-1] += agent.gamma * continuation
        log["target_reward"][block] = buffer.rewards
        cut_reward = buffer.rewards[-1]
        agent.update(buffer)
        step = stop // reference.INTERVAL
        adam = optimizer_steps(agent, agent.actor.discrete_head.weight)
        require(len(buffer) == 0 and adam == step * reference.archive.EPOCHS, "PPO or Adam cadence changed")
        updates.append({"episode": episode + 1, "cut_position": position, "steps": stop, "ppo_updates": step,
                        "adam_updates": adam, "terminal": int(done), "next_position": None if done else position + 1,
                        "next_category": None if done else int(states[stop]), "bootstrap_value": continuation,
                        "cut_target_reward": cut_reward, "reward_total": int(reward.sum()),
                        "actor_loss": agent.actor_loss_val, "critic_loss": agent.critic_loss_val})
        if done and episode + 1 in checkpoints:
            milestones[str(episode + 1)] = inspect_policy(agent, signals, labels)
            if episode + 1 == prefix:
                prefix_sha = baseline.fingerprint(agent)

    elapsed = perf_counter() - started
    steps = [optimizer_steps(agent, p) for p in agent.feature_extractor.fc.parameters()] if policy == "CPPO" else []
    require(all(n == adam for n in steps), "CPPO projection skipped updates")
    dest = output / "fits" / f"{policy_slug(policy)}--{path_seed}"
    pending = dest.with_name(f".{dest.name}.in-progress")
    pending.mkdir()
    filename = reference.CHECKPOINTS[policy]
    agent.save(str(pending / filename))
    checkpoint = {"file": filename, "frozen_weights_sha256": baseline.fingerprint(agent)}
    if policy == "CPPO":
        checkpoint["chapter4_load_frozen_pair"] = reference.archive.INIT_SEEDS.index(init_seed)
    table = milestones[str(len(category))]
    np.save(pending / "policy_probabilities.npy", table, allow_pickle=False)
    np.savez_compressed(pending / "milestone_probabilities.npz", **milestones)
    np.savez_compressed(pending / "rollout.npz", **{k: v.reshape(*category.shape, *v.shape[1:]) for k, v in log.items()})
    write_csv(pending / "updates.csv", updates)
    write_json(pending / "prefix.json", {"episodes": prefix, "policy_sha256": prefix_sha})
    row = {"policy": policy, "init_seed": init_seed, "path_seed": path_seed, "episodes": len(category),
           "steps": int(states.size), "ppo_updates": len(updates), "adam_updates": adam, "truncated_rollouts": len(category),
           "seconds": elapsed, "reward_total": int(log["reward"].sum()), "training_reward_rate": float(log["reward"].mean()),
           "projection_adam_steps": steps, "projection_initial_sha256": initial_projection,
           "projection_final_sha256": projection_digest(agent) if policy == "CPPO" else None,
           "checkpoint": checkpoint, "heldout": reference.evaluate(pending / "routes", holdouts, table)}
    write_json(pending / "summary.json", row)
    pending.rename(dest)
    return row


def prefix_check(folder, inventory, raw, updates, milestones, prefix):
    rel = Path("fits") / folder.name
    old = replay.arrays(archived(rel / "rollout.npz", inventory), replay.ROLLOUT_FIELDS)
    for field in replay.ROLLOUT_FIELDS:
        replay.same_array(raw[field][:prefix], old[field][:prefix], f"{folder.name}: archived prefix {field}")
    stored = replay.read_csv(archived(rel / "updates.csv", inventory))
    replay.compare(updates[:prefix * 2], stored[:prefix * 2], "Replayed PPO updates through the prefix")
    receipt = read_json(folder / "prefix.json")
    replay.compare(receipt["episodes"], prefix, "Prefix checkpoint position")
    if prefix == PREFIX:
        first = read_json(archived(rel / "summary.json", inventory))
        replay.compare(receipt["policy_sha256"], first["checkpoint"]["frozen_weights_sha256"],
                       "Model fingerprint at episode 1000")
        table = np.load(archived(rel / "policy_probabilities.npy", inventory), allow_pickle=False)
        replay.same_array(milestones[str(PREFIX)], table, "Policy table at episode 1000")
    return receipt["policy_sha256"]


def result_comparison(output, inventory, fits, summary):
    first_run = read_json(archived("summary.json", inventory))
    changes = {p: [] for p in reference.MODES}
    classes, windows = [], []
    for row in fits:
        policy, seed = row["policy"], row["path_seed"]
        rel = Path("fits") / f"{policy_slug(policy)}--{seed}"
        old = read_json(archived(rel / "summary.json", inventory))
        a, b = reference.fit_rates(old), reference.fit_rates(row)
        changes[policy].append({"init_seed": row["init_seed"], "path_seed": seed,
                                **{m: b[m] - a[m] for m in reference.METRICS}})
        with np.load(output / rel / "milestone_probabilities.npz", allow_pickle=False) as table:
            for endpoint in progress_checkpoints(PREFIX):
                action = table[str(endpoint)].argmax(axis=1)
                hits = action == CORRECT_DESK
                classes.append({"policy": policy, "path_seed": seed, "init_seed": row["init_seed"], "episode": endpoint,
                                "selected_desk_index": action.tolist(), "correct": hits.tolist(), "classes_correct": int(hits.sum())})
        with np.load(output / rel / "rollout.npz", allow_pickle=False) as data:
            rates = {f"{a}-{b}": float(data["reward"][a - 1:b].mean()) for a, b in WINDOWS}
        windows.append({"policy": policy, "init_seed": row["init_seed"], "path_seed": seed, **rates})
    return {"at_1000": first_run, "at_2000": summary, "paired_2000_minus_1000": {
                policy: {"by_pair": rows, "across_pairs": reference.summarize_samples(rows)} for policy, rows in changes.items()
            }, "five_category_checks": classes, "training_reward_windows": windows}


def execute(stage, output):
    started = perf_counter()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Choose an empty experiment directory")
    inventory, config, model, seed, test, saved_path = source()
    prefix, pairs = schedule(stage)
    for name in ("tracks", "fits", "fixed"):
        (output / name).mkdir()
    holdout_path = prior.track_file(output, "holdout", seed)
    copyfile(saved_path, holdout_path)
    replay.compare(digest(holdout_path), digest(saved_path), "Byte-identical fixed test set")
    signals, labels = reference.archive.observation_prototypes()
    np.savez_compressed(output / "prototypes.npz", signal=signals, onehot=labels)
    write_json(output / "metadata.json", {
        "stage": stage, "scope": "synthetic office tickets", "train_episodes": prefix * 2,
        "train_pairs": [list(p) for p in pairs], "prefix_episodes": prefix, "prior_archive_sha256": ARCHIVE_SHA,
        "holdout": {"path": holdout_path.relative_to(output).as_posix(), "sha256": digest(holdout_path), "seed": seed},
        "environment": config["environment"], "inherited_ppo_settings": prior.run_settings("formal"),
        "trajectory_rng": ["path_seed", PREFIX, 1], "trajectory_draw_batches": [PREFIX, PREFIX],
        "action_rng": ["init_seed", "path_seed", PREFIX, 2], "torch_threads": 1,
        "milestones": list(progress_checkpoints(prefix)), "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "argv": shlex.join([sys.executable, "-B", "-m", "scripts.office_scheme_d_2000ep", *sys.argv[1:]]),
        "versions": {"python": platform.python_version(), **{k: version(k) for k in ("torch", "numpy", "matplotlib")}},
        "sources": reference.file_hashes(Path.cwd(), SOURCES),
    })

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)

    holdouts = {seed: test["category"]}
    fits = []
    log(f"Scheme D {stage}: {len(pairs)} paired seeds, {2 * prefix} episodes per fit, {test['category'].size} fixed test steps")
    for pair in pairs:
        track = paths_for(model, pair[1], prefix, inventory)
        np.savez_compressed(prior.track_file(output, "train", pair[1]), **track)
        for policy in reference.MODES:
            row = fit(output, policy, pair, track, signals, labels, holdouts, prefix)
            fits.append(row)
            folder = output / "fits" / f"{policy_slug(policy)}--{pair[1]}"
            raw = replay.arrays(folder / "rollout.npz", replay.ROLLOUT_FIELDS)
            with np.load(folder / "milestone_probabilities.npz", allow_pickle=False) as file:
                prefix_check(folder, inventory, raw, replay.read_csv(folder / "updates.csv"), file, prefix)
            log(f"{policy}, {pair[0]}/{pair[1]}: {row['ppo_updates']} PPO updates, archived prefix matched, "
                f"reward {row['training_reward_rate']:.5f}, {row['seconds']:.2f}s")
    fixed = {policy: reference.evaluate(output / "fixed" / policy_slug(policy), holdouts, None,
                                        delay=policy == reference.FIXED[1]) for policy in reference.FIXED}
    replay.compare(fixed, read_json(archived("summary.json", inventory))["fixed"], "Fixed baselines on locked test set")
    summary = reference.summarize(fits, fixed)
    write_json(output / "summary.json", summary)
    if stage == "formal":
        write_json(output / "comparison.json", result_comparison(output, inventory, fits, summary))
    elapsed = perf_counter() - started
    log(f"Saved {len(fits)} fits in {elapsed:.2f}s")
    write_json(output / "timing.json", {"elapsed_seconds": elapsed, "fitting_seconds": sum(row["seconds"] for row in fits)})
    write_json(output / "manifest.json", {"stage": stage, "files": reference.files_under(output)})


def check_rollout(raw, updates, track, pair, prefix):
    category = track["category"]
    draws = action_uniforms(pair, prefix).reshape(category.shape)
    replay.same_array(raw["draw"], draws, "Recreated float32 draws")
    probabilities = raw["probability"]
    require(probabilities.shape == (*category.shape, len(DESKS)) and (probabilities >= 0).all()
            and np.isfinite(probabilities).all(), "Invalid values in policy probabilities")
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-6, rtol=0)
    cdf = np.cumsum(probabilities, axis=-1, dtype=np.float64).astype(np.float32)
    action = np.minimum(np.count_nonzero(cdf < draws[..., None], axis=-1), len(DESKS) - 1)
    replay.same_array(raw["action"], action, "Actions sampled from logged distribution")
    reward = (action == CORRECT_DESK[category]).astype(np.int8)
    replay.same_array(raw["reward"], reward, "True binary dispatch reward")
    replay.check_updates(updates, category, reward, raw["target_reward"])
    selected = np.take_along_axis(probabilities, action[..., None], axis=-1).squeeze(-1)
    np.testing.assert_allclose(np.exp(raw["log_probability"]), selected, atol=2e-7, rtol=3e-6)


def verify(output):
    started = perf_counter()
    torch.set_num_threads(1)
    info = read_json(output / "metadata.json")
    stage = info["stage"]
    prefix, pairs = schedule(stage)
    inventory, _, model, seed, test, saved_path = source()
    replay.compare(info["inherited_ppo_settings"], prior.run_settings("formal"), "Unchanged PPO parameters")
    replay.compare(info["environment"]["matrix"], model.matrix.tolist(), "Unchanged D kernel")
    replay.compare(info["sources"], reference.file_hashes(Path.cwd(), SOURCES), "Implementation source hashes")
    replay.compare(read_json(output / "manifest.json"), {"stage": stage, "files": reference.files_under(output)},
                   "Run archive integrity")
    replay.compare(digest(prior.track_file(output, "holdout", seed)), digest(saved_path), "Byte-identical fixed test set")
    signals, labels = replay.prototypes()
    saved = replay.arrays(output / "prototypes.npz", ("signal", "onehot"))
    replay.same_array(saved["signal"], signals, "CNN input prototypes")
    replay.same_array(saved["onehot"], labels, "Category codes")
    fits, fingerprints = [], []
    for slot, pair in enumerate(pairs):
        track = replay.arrays(prior.track_file(output, "train", pair[1]), reference.TRACK_FIELDS)
        prior.check_track(track, paths_for(model, pair[1], prefix, inventory))
        for policy in reference.MODES:
            folder = output / "fits" / f"{policy_slug(policy)}--{pair[1]}"
            updates = replay.read_csv(folder / "updates.csv")
            raw = replay.arrays(folder / "rollout.npz", replay.ROLLOUT_FIELDS)
            check_rollout(raw, updates, track, pair, prefix)
            table, weights = replay.checkpoint(folder, policy, pair, slot, track["category"], raw, updates,
                                               signals, labels, stage == "smoke")
            with np.load(folder / "milestone_probabilities.npz", allow_pickle=False) as milestones:
                expected = progress_checkpoints(prefix)
                replay.compare(milestones.files, [str(ep) for ep in expected], "Scheduled evaluation checkpoints")
                replay.same_array(milestones[str(expected[-1])], table, "Final policy probabilities", 1e-7)
                prefix_sha = prefix_check(folder, inventory, raw, updates, milestones, prefix)
            row = read_json(folder / "summary.json")
            proof = {"policy": policy, "init_seed": pair[0], "path_seed": pair[1], "episodes": prefix * 2,
                     "steps": int(raw["reward"].size), "ppo_updates": prefix * 4, "adam_updates": prefix * 12,
                     "truncated_rollouts": prefix * 2, "seconds": row["seconds"], "reward_total": int(raw["reward"].sum()),
                     "training_reward_rate": float(raw["reward"].mean()), **weights,
                     "heldout": replay.check_routes(folder / "routes", {seed: test}, policy, table)}
            replay.compare(row, proof, "Recomputed final model and test score")
            fits.append(proof)
            fingerprints.append({"policy": policy, "pair": list(pair), "prefix_sha256": prefix_sha,
                                 "final_checkpoint": weights["checkpoint"]})
    fixed = {policy: replay.check_routes(output / "fixed" / policy_slug(policy), {seed: test}, policy)
             for policy in reference.FIXED}
    replay.compare(fixed, read_json(archived("summary.json", inventory))["fixed"], "Unchanged fixed baseline")
    summary = replay.expected_summary(fits, fixed, pairs)
    replay.compare(read_json(output / "summary.json"), summary, "Paired-endpoint summary")
    if stage == "formal":
        replay.compare(read_json(output / "comparison.json"), result_comparison(output, inventory, fits, summary),
                       "Matched budgets and five-class decisions")
    return {"passed": True, "stage": stage, "fits": len(fits), "episodes_per_fit": prefix * 2,
            "replayed_prefix_episodes": prefix, "ppo_updates_per_fit": prefix * 4, "adam_updates_per_fit": prefix * 12,
            "holdout_sha256": digest(saved_path), "test_steps": int(test["category"].size),
            "manifest_sha256": digest(output / "manifest.json"), "checkpoints": fingerprints,
            "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    train = actions.add_parser("run")
    train.add_argument("--stage", required=True, choices=tuple(STAGES))
    train.add_argument("output", type=Path)
    check = actions.add_parser("verify")
    check.add_argument("output", type=Path)
    check.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.stage, args.output)
    else:
        proof = verify(args.output)
        if args.report:
            require(not args.report.resolve().is_relative_to(args.output.resolve()),
                    "Place verification beside the sealed run directory")
            write_json(args.report, proof)
        print(f"PASS: {proof['fits']} {proof['stage']} fits, identical prefix, "
              f"{proof['test_steps']} test steps, {proof['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
