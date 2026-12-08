"""Run the fixed Scheme D comparison at 8-, 16-, and 32-step PPO intervals."""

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

from rl_framework.config import Config
from rl_framework.utils import RolloutBuffer
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_markov_dynamics import optimizer_steps, policy_slug, projection_digest
from scripts import office_scheme_d_2000ep as previous


reference, replay, prior = previous.reference, previous.replay, previous.prior
ARCHIVE = Path("results/workflow/office-d-2000-001/formal")
ARCHIVE_SHA = "26e08466c879ae275736183f2cd58fa2a769d818ca58500260e024025ca406ff"
PHASE = previous.PREFIX
INTERVALS = (8, 16, 32)
STAGES = {"smoke": (16, 1), "formal": (PHASE, 3)}
MINIBATCH, EPOCHS = reference.archive.MINIBATCH, reference.archive.EPOCHS
SOURCES = (*previous.SOURCES, "scripts/office_scheme_d_3000ep.py")
ROLLOUT_FIELDS = (*replay.ROLLOUT_FIELDS, "terminal")
SCORE_FIELDS = ("overall", "stay", "switch", "reward_last100", "classes_correct")


def archived(name, inventory):
    key = Path(name).as_posix()
    return prior.checked_file(ARCHIVE / key, inventory[key])


def source():
    _, _, model, seed, test, path = previous.source()
    inventory = read_json(prior.checked_file(ARCHIVE / "manifest.json", ARCHIVE_SHA))["files"]
    config = read_json(archived("metadata.json", inventory))
    replay.compare(config["inherited_ppo_settings"], prior.run_settings("formal"), "Archived PPO settings")
    replay.compare(config["environment"]["matrix"], model.matrix.tolist(), "Archived D transition law")
    replay.compare(digest(archived(config["holdout"]["path"], inventory)), digest(path), "Unchanged holdout")
    for name, sha in config["sources"].items():
        prior.checked_file(Path(name), sha)
    return inventory, config, model, seed, test, path


def schedule(stage):
    phase, size = STAGES[stage]
    return phase, [tuple(p) for p in prior.run_settings("formal")["train_pairs"][:size]]


def fit_dir(output, interval, policy, path_seed):
    return output / "fits" / f"{interval:02d}" / f"{policy_slug(policy)}--{path_seed}"


def paths_for(model, path_seed, phase, inventory):
    rng = np.random.default_rng([path_seed, PHASE, 1])
    batches = [dynamics.sample_states(model, rng, PHASE, LENGTH) for _ in range(3)]
    rel = Path("tracks") / f"scheme-d--train-{path_seed}.npz"
    sealed = replay.arrays(archived(rel, inventory), reference.TRACK_FIELDS)
    prior.check_track(prior.make_track(model, np.concatenate(batches[:2])), sealed)
    return prior.make_track(model, np.concatenate([batch[:phase] for batch in batches]))


def uniforms(pair, phase):
    rng = np.random.default_rng([*pair, PHASE, 2])
    return rng.random(3 * PHASE * LENGTH, dtype=np.float32).reshape(3, PHASE, LENGTH)[:, :phase].ravel()


def milestones(phase):
    return (phase, phase * 2, phase * 3) if phase != PHASE else tuple(range(PHASE, PHASE * 3 + 1, 250))


def fit(output, interval, policy, pair, track, signals, labels, holdouts, phase):
    started = perf_counter()
    init_seed, path_seed = pair
    categories = track["category"]
    state = categories.ravel()
    terminal = track["terminal"].ravel()
    total = state.size
    require(total % interval == 0 and interval % MINIBATCH == 0, "Rollout is not aligned to the cadence")
    raw = {"action": np.empty(total, dtype=np.int64), "reward": np.empty(total, dtype=np.int8),
           "target_reward": np.empty(total, dtype=np.float32), "draw": uniforms(pair, phase),
           "probability": np.empty((total, len(DESKS)), dtype=np.float32),
           "log_probability": np.empty(total, dtype=np.float32), "value": np.empty(total, dtype=np.float32),
           "terminal": np.empty(total, dtype=bool)}
    x, y = torch.from_numpy(signals[state]), torch.from_numpy(labels[state])
    draw = torch.from_numpy(raw["draw"])
    agent = reference.archive.make_agent(reference.MODES[policy], signals, labels, init_seed)
    initial = projection_digest(agent) if policy == "CPPO" else None
    buffer = RolloutBuffer()
    snapshots, prefixes, updates = {}, {}, []
    for stop in range(interval, total + 1, interval):
        start = stop - interval
        for offset in range(start, stop, MINIBATCH):
            part = slice(offset, offset + MINIBATCH)
            with torch.no_grad():
                features = agent.feature_extractor(x[part], y[part])
                dist, _, _ = agent.actor(features)
                picks = (dist.probs.cumsum(-1) < draw[part, None]).sum(-1).clamp_(max=len(DESKS) - 1)
                raw["action"][part] = picks.numpy()
                raw["log_probability"][part] = dist.log_prob(picks).numpy()
                raw["probability"][part] = dist.probs.numpy()
                raw["value"][part] = agent.critic(features).squeeze(-1).numpy()
        block = slice(start, stop)
        raw["reward"][block] = raw["action"][block] == CORRECT_DESK[state[block]]
        for i in range(start, stop):
            code = state[i]
            buffer.store(signals[code], labels[code], int(raw["action"][i]), reference.archive.EMPTY_ACTION,
                         float(raw["log_probability"][i]), float(raw["reward"][i]), bool(terminal[i]), float(raw["value"][i]))
        raw["terminal"][block] = buffer.dones
        episode, offset = divmod(stop - 1, LENGTH)
        position, done = offset + 1, bool(buffer.dones[-1])
        require(len(buffer) == interval and done == (position == LENGTH), "Rollout boundary disagrees with the episode")
        continuation = 0.0
        if not done:
            continuation = reference.archive.critic_at_cut(agent, x[stop:stop + 1], y[stop:stop + 1])
            buffer.rewards[-1] += agent.gamma * continuation
        raw["target_reward"][block] = buffer.rewards
        boundaries = np.flatnonzero(raw["terminal"][block]) + 1
        cut_reward = buffer.rewards[-1]
        agent.update(buffer)
        update, adam = stop // interval, optimizer_steps(agent, agent.actor.discrete_head.weight)
        require(len(buffer) == 0 and adam == stop // MINIBATCH * EPOCHS, "Actual Adam cadence differs")
        updates.append({"episode": episode + 1, "cut_position": position, "steps": stop,
                        "ppo_updates": update, "adam_updates": adam, "terminal": int(done),
                        "next_position": None if done else position + 1,
                        "next_category": None if done else int(state[stop]), "bootstrap_value": continuation,
                        "cut_target_reward": cut_reward, "reward_total": int(raw["reward"][block].sum()),
                        "actor_loss": agent.actor_loss_val, "critic_loss": agent.critic_loss_val,
                        "terminal_offsets": "|".join(map(str, boundaries))})
        if done and episode + 1 in milestones(phase):
            key = str(episode + 1)
            snapshots[key] = previous.inspect_policy(agent, signals, labels)
            if episode + 1 in (phase, phase * 2, phase * 3):
                prefixes[key] = baseline.fingerprint(agent)

    elapsed = perf_counter() - started
    projection_steps = [optimizer_steps(agent, p) for p in agent.feature_extractor.fc.parameters()] if policy == "CPPO" else []
    require(all(n == adam for n in projection_steps), "CPPO projection skipped an Adam update")
    result_path = fit_dir(output, interval, policy, path_seed)
    pending = result_path.with_name(f".{result_path.name}.in-progress")
    pending.mkdir()
    filename = reference.CHECKPOINTS[policy]
    agent.save(str(pending / filename))
    checkpoint = {"file": filename, "frozen_weights_sha256": baseline.fingerprint(agent)}
    if policy == "CPPO":
        checkpoint["chapter4_load_frozen_pair"] = reference.archive.INIT_SEEDS.index(init_seed)
    table = snapshots[str(len(categories))]
    np.save(pending / "policy_probabilities.npy", table, allow_pickle=False)
    np.savez_compressed(pending / "milestone_probabilities.npz", **snapshots)
    np.savez_compressed(pending / "rollout.npz", **{name: a.reshape(*categories.shape, *a.shape[1:])
                                                   for name, a in raw.items()})
    write_csv(pending / "updates.csv", updates)
    write_json(pending / "endpoint_fingerprints.json", prefixes)
    row = {"interval": interval, "policy": policy, "init_seed": init_seed, "path_seed": path_seed,
           "episodes": len(categories), "steps": total, "ppo_updates": len(updates), "adam_updates": adam,
           "nonterminal_cuts": sum(not r["terminal"] for r in updates),
           "internal_terminals": int(raw["terminal"].sum()) - sum(r["terminal"] for r in updates),
           "seconds": elapsed, "reward_total": int(raw["reward"].sum()), "training_reward_rate": float(raw["reward"].mean()),
           "projection_adam_steps": projection_steps, "projection_initial_sha256": initial,
           "projection_final_sha256": projection_digest(agent) if policy == "CPPO" else None,
           "checkpoint": checkpoint, "heldout": reference.evaluate(pending / "routes", holdouts, table)}
    write_json(pending / "summary.json", row)
    pending.rename(result_path)
    return row


def verify_prefix(folder, inventory, arrays, updates, snapshots, fingerprints, phase):
    original = Path("fits") / folder.name
    n = 2 * phase if phase == PHASE else phase
    archived_raw = replay.arrays(archived(original / "rollout.npz", inventory), replay.ROLLOUT_FIELDS)
    for name in replay.ROLLOUT_FIELDS:
        replay.same_array(arrays[name][:n], archived_raw[name][:n], f"Interval 8 prefix {name}")
    old_rows = replay.read_csv(archived(original / "updates.csv", inventory))[:n * 2]
    actual = [{k: a[k] for k in b} for a, b in zip(updates[:n * 2], old_rows, strict=True)]
    replay.compare(actual, old_rows, "Interval 8 updates from archived prefix")
    if phase == PHASE:
        receipt = read_json(archived(original / "prefix.json", inventory))
        end = read_json(archived(original / "summary.json", inventory))["checkpoint"]["frozen_weights_sha256"]
        replay.compare(fingerprints[str(PHASE)], receipt["policy_sha256"], "Episode 1000 fingerprint")
        replay.compare(fingerprints[str(2 * PHASE)], end, "Episode 2000 fingerprint")
        with np.load(archived(original / "milestone_probabilities.npz", inventory), allow_pickle=False) as previous_q:
            for key in previous_q.files:
                replay.same_array(snapshots[key], previous_q[key], f"Archive probabilities at episode {key}")
    return n


def score_rows(output, phase, fits, test):
    switched = test["switched"]
    continued = ~switched
    continued[:, 0] = False
    truth = CORRECT_DESK[test["category"]]
    results = []
    for fit in fits:
        folder = fit_dir(output, fit["interval"], fit["policy"], fit["path_seed"])
        with np.load(folder / "milestone_probabilities.npz", allow_pickle=False) as archive:
            snapshots = dict(archive)
        with np.load(folder / "rollout.npz", allow_pickle=False) as archive:
            train_rewards = archive["reward"]
        for episode in milestones(phase):
            action = snapshots[str(episode)].argmax(axis=1)
            hits = action[test["category"]] == truth
            results.append({"interval": fit["interval"], "policy": fit["policy"], "init_seed": fit["init_seed"],
                            "path_seed": fit["path_seed"], "episode": episode, "overall": float(hits.mean()),
                            "stay": float(hits[continued].mean()), "switch": float(hits[switched].mean()),
                            "reward_last100": float(train_rewards[max(0, episode - 100):episode].mean()),
                            "classes_correct": int((action == CORRECT_DESK).sum()),
                            "desk_indices": "|".join(map(str, action))})
    return results


def analyze(rows, phase):
    summary, declines = [], []
    for interval in INTERVALS:
        for policy in reference.MODES:
            group = [r for r in rows if r["interval"] == interval and r["policy"] == policy]
            for endpoint in (phase, phase * 2, phase * 3):
                cases = [r for r in group if r["episode"] == endpoint]
                summary.append({"interval": interval, "policy": policy, "episode": endpoint, "seeds": len(cases),
                                "perfect_seeds": sum(r["classes_correct"] == len(DESKS) for r in cases),
                                **{metric: {"mean": float(np.mean(values)),
                                            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
                                   for metric in SCORE_FIELDS if (values := [r[metric] for r in cases])}})
            for seed in sorted({r["init_seed"] for r in group}):
                sample = [r for r in group if r["init_seed"] == seed and r["episode"] >= 2 * phase]
                final = sample[-1]
                peak = max(sample, key=lambda r: r["overall"])
                declines.append({"interval": interval, "policy": policy, "init_seed": seed, "peak_episode": peak["episode"],
                                 "peak_overall": peak["overall"], "final_overall": final["overall"],
                                 "drop_from_sampled_peak": peak["overall"] - final["overall"],
                                 "ever_perfect_since_midpoint": any(r["classes_correct"] == len(DESKS) for r in sample),
                                 "perfect_at_every_late_snapshot": all(r["classes_correct"] == len(DESKS) for r in sample),
                                 "final_classes_correct": final["classes_correct"]})
    return {"checkpoints": summary, "late_seed_trajectories": declines}


def execute(stage, output):
    started = perf_counter()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Choose an empty output directory")
    inventory, config, model, seed, test, path = source()
    phase, pairs = schedule(stage)
    (output / "tracks").mkdir()
    for interval in INTERVALS:
        (output / "fits" / f"{interval:02d}").mkdir(parents=True)
    holdout = prior.track_file(output, "holdout", seed)
    copyfile(path, holdout)
    signals, labels = reference.archive.observation_prototypes()
    np.savez_compressed(output / "prototypes.npz", signal=signals, onehot=labels)
    write_json(output / "metadata.json", {
        "stage": stage, "scope": "synthetic office tickets", "train_episodes": phase * 3, "train_pairs": [list(p) for p in pairs],
        "intervals": list(INTERVALS), "environment": config["environment"], "prior_archive_sha256": ARCHIVE_SHA,
        "holdout": {"seed": seed, "path": holdout.relative_to(output).as_posix(), "sha256": digest(holdout)},
        "inherited_ppo_settings": prior.run_settings("formal"), "rollout_forward_chunk": MINIBATCH,
        "rng": {"trajectory": ["path_seed", PHASE, 1], "trajectory_batches": [PHASE] * 3,
                "action": ["init_seed", "path_seed", PHASE, 2]},
        "milestones": list(milestones(phase)), "torch_threads": 1,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "argv": shlex.join([sys.executable, "-B", "-m", "scripts.office_scheme_d_3000ep", *sys.argv[1:]]),
        "versions": {"python": platform.python_version(), **{k: version(k) for k in ("torch", "numpy", "matplotlib")}},
        "sources": reference.file_hashes(Path.cwd(), SOURCES),
    })

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)

    log(f"Scheme D {stage}: {len(pairs)} paired seeds × {len(INTERVALS)} cadences, {3 * phase} episodes")
    tracks = {}
    for _, seed_path in pairs:
        tracks[seed_path] = paths_for(model, seed_path, phase, inventory)
        np.savez_compressed(prior.track_file(output, "train", seed_path), **tracks[seed_path])
    fits = []
    for interval in INTERVALS:
        for pair in pairs:
            for policy in reference.MODES:
                row = fit(output, interval, policy, pair, tracks[pair[1]], signals, labels, {seed: test["category"]}, phase)
                fits.append(row)
                log(f"Interval {interval:02d} | {policy} | {pair[0]}/{pair[1]} | {row['ppo_updates']} PPO, "
                    f"{row['adam_updates']} Adam | reward {row['training_reward_rate']:.5f} | {row['seconds']:.2f}s")
    rows = score_rows(output, phase, fits, test)
    write_csv(output / "milestone_scores.csv", rows)
    write_json(output / "summary.json", analyze(rows, phase))
    elapsed = perf_counter() - started
    log(f"Saved {len(fits)} fits in {elapsed:.2f}s")
    write_json(output / "timing.json", {"elapsed_seconds": elapsed, "fitting_seconds": sum(r["seconds"] for r in fits)})
    write_json(output / "manifest.json", {"stage": stage, "files": reference.files_under(output)})


def check_rollout(raw, rows, track, interval, pair, phase):
    shape = track["category"].shape
    state = track["category"].ravel()
    draws = uniforms(pair, phase).reshape(shape)
    replay.same_array(raw["draw"], draws, "Float32 action stream")
    expected_end = np.arange(1, state.size + 1) % LENGTH == 0
    replay.same_array(raw["terminal"], expected_end.reshape(shape), "Dones passed to PPO")
    probabilities = raw["probability"]
    require(probabilities.shape == (*shape, len(DESKS)) and np.isfinite(probabilities).all()
            and (probabilities >= 0).all(), "Invalid rollout probabilities")
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-6, rtol=0)
    cdf = np.cumsum(probabilities, axis=-1, dtype=np.float64).astype(np.float32)
    action = np.minimum(np.count_nonzero(cdf < draws[..., None], axis=-1), len(DESKS) - 1)
    replay.same_array(raw["action"], action, "Actions from recorded probabilities")
    reward = (action.ravel() == CORRECT_DESK[state]).astype(np.int8)
    replay.same_array(raw["reward"], reward.reshape(shape), "Recorded 0/1 reward")
    p_action = np.take_along_axis(probabilities, action[..., None], axis=-1).squeeze(-1)
    np.testing.assert_allclose(np.exp(raw["log_probability"]), p_action, atol=2e-7, rtol=3e-6)
    require(raw["value"].shape == shape and np.isfinite(raw["value"]).all(), "Invalid critic values")

    expected_reward = reward.astype(np.float32)
    replay.compare(len(rows), state.size // interval, "Number of PPO updates")
    cuts, internal = 0, 0
    gamma = Config().gamma
    for number, row in enumerate(rows, 1):
        end = number * interval
        start = end - interval
        offsets = np.flatnonzero(expected_end[start:end]) + 1
        position = (end - 1) % LENGTH + 1
        done = bool(expected_end[end - 1])
        cuts += not done
        internal += len(offsets) - int(done)
        expected = {"episode": (end - 1) // LENGTH + 1, "cut_position": position, "steps": end,
                    "ppo_updates": number, "adam_updates": end // MINIBATCH * EPOCHS, "terminal": int(done),
                    "next_position": "" if done else position + 1, "next_category": "" if done else state[end],
                    "reward_total": int(reward[start:end].sum()), "terminal_offsets": "|".join(map(str, offsets))}
        replay.compare({k: row[k] for k in expected}, {k: str(v) for k, v in expected.items()},
                       f"Update {number} boundary and counts")
        continuation = float(row["bootstrap_value"])
        require(all(np.isfinite(float(row[k])) for k in ("bootstrap_value", "actor_loss", "critic_loss")), "Nonfinite PPO update")
        if done:
            replay.compare(continuation, 0.0, "Zero continuation at a true terminal")
        target = int(reward[end - 1]) + gamma * continuation
        replay.compare(float(row["cut_target_reward"]), target, "Cut target reward")
        expected_reward[end - 1] = target
    replay.same_array(raw["target_reward"], expected_reward.reshape(shape), "Only nonterminal cut can change target reward")
    return cuts, internal


def verify(output):
    started = perf_counter()
    torch.set_num_threads(1)
    config = read_json(output / "metadata.json")
    stage = config["stage"]
    inventory, _, model, seed, test, path = source()
    phase, pairs = schedule(stage)
    replay.compare(read_json(output / "manifest.json"), {"stage": stage, "files": reference.files_under(output)},
                   "Sealed output")
    replay.compare(config["sources"], reference.file_hashes(Path.cwd(), SOURCES), "Current implementation hashes")
    replay.compare(config["environment"]["matrix"], model.matrix.tolist(), "D transition law")
    replay.compare(config["inherited_ppo_settings"], prior.run_settings("formal"), "Fixed PPO hyperparameters")
    replay.compare(config["intervals"], list(INTERVALS), "Requested cadence grid")
    replay.compare(config["train_episodes"], phase * 3, "Requested budget")
    replay.compare(digest(prior.track_file(output, "holdout", seed)), digest(path), "Byte-identical holdout")
    signals, labels = replay.prototypes()
    prototypes = replay.arrays(output / "prototypes.npz", ("signal", "onehot"))
    replay.same_array(prototypes["signal"], signals, "Office features")
    replay.same_array(prototypes["onehot"], labels, "Office category labels")
    fits, audited = [], []
    for interval in INTERVALS:
        for slot, pair in enumerate(pairs):
            track = replay.arrays(prior.track_file(output, "train", pair[1]), reference.TRACK_FIELDS)
            prior.check_track(track, paths_for(model, pair[1], phase, inventory))
            for policy in reference.MODES:
                folder = fit_dir(output, interval, policy, pair[1])
                raw = replay.arrays(folder / "rollout.npz", ROLLOUT_FIELDS)
                updates = replay.read_csv(folder / "updates.csv")
                cuts, internal = check_rollout(raw, updates, track, interval, pair, phase)
                table, weights = replay.checkpoint(folder, policy, pair, slot, track["category"], raw, updates,
                                                   signals, labels, stage == "smoke" and interval == 8)
                fingerprints = read_json(folder / "endpoint_fingerprints.json")
                replay.compare(fingerprints[str(phase * 3)], weights["checkpoint"]["frozen_weights_sha256"],
                               "Final policy fingerprint")
                with np.load(folder / "milestone_probabilities.npz", allow_pickle=False) as snapshots:
                    replay.compare(snapshots.files, [str(ep) for ep in milestones(phase)], "Milestone schedule")
                    replay.same_array(snapshots[str(phase * 3)], table, "Final policy replay", 1e-7)
                    prefix = verify_prefix(folder, inventory, raw, updates, snapshots, fingerprints, phase) if interval == 8 else 0
                stored = read_json(folder / "summary.json")
                size = track["category"].size
                proof = {"interval": interval, "policy": policy, "init_seed": pair[0], "path_seed": pair[1],
                         "episodes": phase * 3, "steps": size, "ppo_updates": size // interval,
                         "adam_updates": size // MINIBATCH * EPOCHS, "nonterminal_cuts": cuts,
                         "internal_terminals": internal, "seconds": stored["seconds"],
                         "reward_total": int(raw["reward"].sum()), "training_reward_rate": float(raw["reward"].mean()),
                         **weights, "heldout": replay.check_routes(folder / "routes", {seed: test}, policy, table)}
                replay.compare(stored, proof, "Verified PPO fit summary and test scores")
                fits.append(proof)
                audited.append({"interval": interval, "policy": policy, "pair": list(pair), "archive_prefix_episodes": prefix,
                                "ppo_updates": proof["ppo_updates"], "adam_updates": proof["adam_updates"],
                                "nonterminal_cuts": cuts, "internal_terminals": internal, **weights["checkpoint"]})
    computed = score_rows(output, phase, fits, test)
    saved = replay.read_csv(output / "milestone_scores.csv")
    for a, b in zip(saved, computed, strict=True):
        for name, value in b.items():
            observed = float(a[name]) if isinstance(value, float) else a[name]
            replay.compare(observed, value if isinstance(value, float) else str(value), f"Milestone {name}")
    replay.compare(read_json(output / "summary.json"), analyze(computed, phase), "Checkpoint and late-regression statistics")
    return {"passed": True, "stage": stage, "episodes_per_fit": phase * 3, "test_steps": test["category"].size,
            "holdout_sha256": digest(path), "manifest_sha256": digest(output / "manifest.json"),
            "fits": audited, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--stage", choices=tuple(STAGES), required=True)
    run.add_argument("output", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("output", type=Path)
    check.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.stage, args.output)
    else:
        proof = verify(args.output)
        if args.report:
            require(not args.report.resolve().is_relative_to(args.output.resolve()),
                    "Keep verification beside the sealed outputs")
            write_json(args.report, proof)
        print(f"PASS: {len(proof['fits'])} {proof['stage']} fits, {proof['test_steps']} fixed test steps, "
              f"{proof['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
