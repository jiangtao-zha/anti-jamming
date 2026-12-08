"""Independently audit fixed-budget Scheme C training and held-out routing."""

import argparse
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch

from rl_framework.config import Config
from rl_framework.utils import RolloutBuffer
from scripts.agent_workflow import Workflow, WorkflowError, digest, identity, read_json, require, write_json
from scripts.chapter4 import baseline
from scripts.office_scheme_c_1000ep import (
    CHECKPOINTS, HOLDOUTS, PLAN_SHA256, PPO_FIELDS, PRODUCER, REVIEW_SOURCES, SOURCES,
    assert_plan, file_hashes, holdout_source, manifest_subjects, track_name,
)
from scripts.verify_office_markov_dynamics import (
    CATEGORIES, CORRECT_DESK, DESKS, FIXED, INPUT_MODES, Mismatch, arrays, compare, feature_sha, office_agent,
    prototypes, read_csv, references, replay_probabilities, routing_stats, same_array,
)


STAGES = {"smoke": (16, [(142, 11701)]), "formal": (1000, [(42, 1701), (43, 1702), (44, 1703)])}
STRATA = ("overall", "first", "stay", "switch")
METRICS = ("training_reward_rate", *STRATA)
TRACK_FIELDS = ("category", "age", "switched", "terminal")
ROLLOUT_FIELDS = ("action", "reward", "target_reward", "draw", "probability", "log_probability", "value")
CHECKS = [
    "Approved plan, implementation, file hashes, archived holdout bytes and independent ticket tracks",
    "Paired action draws, desk choices, binary rewards, episode sums and midpoint bootstrap receipts",
    "PPO and Adam step counts, CPPO projection optimizer state and frozen checkpoint replay",
    "Greedy held-out actions, fixed rules, per-track strata and fit-seed sample statistics",
]


def check_track(track, entropy, episodes):
    expected = references("capped_age", entropy, episodes)
    for field, value in expected.items():
        same_array(track[field], value, f"track {field}")


def check_updates(rows, category, reward, target_reward):
    compare(len(rows), len(category) * 2, "PPO update count")
    expected_targets = reward.astype(np.float32)
    terminal = np.tile([0, 1], len(category))
    gamma = Config().gamma
    for i, row in enumerate(rows):
        episode, cut = divmod(i, 2)
        position = (cut + 1) * 8
        done = bool(terminal[i])
        compare(int(row["episode"]), episode + 1, "update episode")
        compare(int(row["cut_position"]), position, "cut position")
        compare(int(row["steps"]), (i + 1) * 8, "update environment steps")
        compare(int(row["ppo_updates"]), i + 1, "PPO updates")
        compare(int(row["adam_updates"]), (i + 1) * 3, "Adam updates")
        compare(int(row["terminal"]), int(done), "cut terminal")
        compare(row["next_position"], "" if done else "9", "midpoint next position")
        compare(row["next_category"], "" if done else str(category[episode, 8]), "midpoint next category")
        compare(int(row["reward_total"]), int(reward[episode, position - 8:position].sum()), "update true reward")
        next_value = float(row["bootstrap_value"])
        require(all(math.isfinite(float(row[key])) for key in ("actor_loss", "critic_loss", "bootstrap_value")),
                "Update loss and continuation value must be finite")
        if done:
            compare(next_value, 0.0, "terminal continuation value")
        adjusted = int(reward[episode, position - 1]) + gamma * next_value
        compare(float(row["cut_target_reward"]), adjusted, "cut target reward")
        expected_targets[episode, position - 1] = adjusted
    same_array(target_reward, expected_targets, "PPO target rewards")


def check_rollout(folder, pair, category):
    raw = arrays(folder / "rollout.npz", ROLLOUT_FIELDS)
    entropy = [*pair, len(category), 2]
    draws = np.random.default_rng(entropy).random(category.size, dtype=np.float32).reshape(category.shape)
    require(raw["draw"].dtype == np.float32 and raw["reward"].dtype == np.int8 and
            raw["target_reward"].dtype == np.float32, "Rollout evidence has the wrong reward or draw precision")
    same_array(raw["draw"], draws, "paired float32 action draws")
    probability = raw["probability"]
    require(probability.shape == category.shape + (5,) and np.isfinite(probability).all() and
            np.all(probability >= 0) and np.allclose(probability.sum(axis=-1), 1, rtol=0, atol=1e-6),
            "Invalid behavior-policy probabilities")
    cumulative = np.cumsum(probability, axis=-1, dtype=np.float64).astype(np.float32)
    action = np.minimum(np.count_nonzero(cumulative < draws[..., None], axis=-1), 4)
    same_array(raw["action"], action, "inverse-CDF sampled desk")
    reward = (action == CORRECT_DESK[category]).astype(np.int8)
    same_array(raw["reward"], reward, "binary reward from the assigned desk")
    logp, value = raw["log_probability"], raw["value"]
    picked = np.take_along_axis(probability, action[..., None], axis=-1).squeeze(-1)
    require(logp.shape == value.shape == category.shape and np.isfinite(logp).all() and np.isfinite(value).all()
            and np.allclose(np.exp(logp), picked, rtol=3e-6, atol=2e-7), "Invalid logged rollout values or log probabilities")
    updates = read_csv(folder / "updates.csv")
    check_updates(updates, category, reward, raw["target_reward"])
    totals = np.array([int(row["reward_total"]) for row in updates]).reshape(-1, 2).sum(axis=1)
    same_array(totals, reward.sum(axis=1), "episode true reward")
    return raw, updates


def replay_smoke(model, category, raw, updates, signals, labels):
    """Check the value receipt against the same pre-update critic, including the true terminal."""
    model.feature_extractor.train()
    buffer = RolloutBuffer()
    signal, label = torch.from_numpy(signals[category]), torch.from_numpy(labels[category])
    for i, row in enumerate(updates):
        e, half = divmod(i, 2)
        start, stop = half * 8, (half + 1) * 8
        indices = slice(start, stop)
        with torch.no_grad():
            feature = model.feature_extractor(signal[e, indices], label[e, indices])
            dist, _, _ = model.actor(feature)
            value = model.critic(feature).squeeze(-1).numpy()
            logp = dist.log_prob(torch.from_numpy(raw["action"][e, indices])).numpy()
            same_array(raw["probability"][e, indices], dist.probs.numpy(), "replayed pre-update policy", 1e-7)
            same_array(raw["value"][e, indices], value, "replayed pre-update critic", 1e-7)
            same_array(raw["log_probability"][e, indices], logp, "replayed action log probability", 1e-7)
            next_value = 0.0
            if stop == 8:
                model.feature_extractor.eval()
                next_feature = model.feature_extractor(signal[e, 8:9], label[e, 8:9])
                next_value = model.critic(next_feature).item()
                model.feature_extractor.train()
        compare(float(row["bootstrap_value"]), next_value, "replayed pre-update continuation")
        for k, t in enumerate(range(start, stop)):
            code = category[e, t]
            buffer.store(signals[code], labels[code], int(raw["action"][e, t]), np.empty(0, dtype=np.float32),
                         float(logp[k]), int(raw["reward"][e, t]), t == 15, float(value[k]))
        buffer.rewards[-1] += model.gamma * next_value
        model.update(buffer)
        compare(float(row["actor_loss"]), model.actor_loss_val, "replayed actor loss")
        compare(float(row["critic_loss"]), model.critic_loss_val, "replayed critic loss")
    return baseline.fingerprint(model)


def checkpoint(folder, policy, pair, slot, category, raw, rows, signals, labels, smoke):
    init_seed, _ = pair
    initial = office_agent(policy, init_seed, signals, labels)
    initial_projection = feature_sha(initial)
    file = CHECKPOINTS[policy]
    path = folder / file
    state = torch.load(path, map_location="cpu", weights_only=True)
    compare(state["input_mode"], INPUT_MODES[policy], "checkpoint input mode")
    compare(state["continuous_action"], False, "checkpoint action type")
    expected_replay = replay_smoke(initial, category, raw, rows, signals, labels) if smoke else None
    compat = {}
    if policy == "CPPO":
        loaded = baseline.load_frozen(path, slot)
        table = baseline.probabilities(loaded, baseline.complete_prototypes(loaded), np.arange(5))
        compat["chapter4_load_frozen_pair"] = slot
    else:
        loaded = office_agent(policy, init_seed, signals, labels)
        for module in ("feature_extractor", "actor", "critic"):
            getattr(loaded, module).load_state_dict(state[module])
        table = replay_probabilities(loaded, signals, labels)
    loaded.optimizer.load_state_dict(state["optimizer"])
    adam = len(category) * 6
    step = lambda p: int(loaded.optimizer.state[p]["step"].item())
    compare(step(loaded.actor.discrete_head.weight), adam, "checkpoint actor Adam updates")
    projection_steps = []
    if policy == "CPPO":
        projection_steps = [step(p) for p in loaded.feature_extractor.fc.parameters()]
        compare(projection_steps, [adam, adam], "checkpoint CPPO projection Adam updates")
        require(feature_sha(loaded) != initial_projection, "CPPO projection weights are unchanged")
    sha = baseline.fingerprint(loaded)
    if smoke:
        compare(sha, expected_replay, "checkpoint weights after independent replay")
    stored = np.load(folder / "policy_probabilities.npy", allow_pickle=False)
    same_array(stored, table, "frozen checkpoint probabilities", 1e-7)
    return table, {"projection_adam_steps": projection_steps, "projection_initial_sha256": initial_projection,
                   "projection_final_sha256": feature_sha(loaded),
                   "checkpoint": {"file": file, "frozen_weights_sha256": sha, **compat}}


def check_routes(folder, holdouts, policy, table=None):
    by_seed = {}
    for seed, track in holdouts.items():
        category = track["category"]
        data = arrays(folder / f"holdout-{seed}.npz", ("action", "reward"))
        if table is not None:
            probability = table[category]
            action = probability.argmax(axis=-1)
        else:
            action = np.array([[CORRECT_DESK[row[max(0, t - 1)] if policy == FIXED[1] else c]
                                for t, c in enumerate(row)] for row in category])
            probability = np.eye(5, dtype=np.float32)[action]
        hit = action == CORRECT_DESK[category]
        same_array(data["action"], action, f"{policy} held-out desk at seed {seed}")
        same_array(data["reward"], hit, f"{policy} held-out reward at seed {seed}")
        if table is None:
            expected = ~track["switched"] if policy == FIXED[1] else np.ones_like(hit)
            same_array(hit, expected, f"{policy} fixed-rule correctness")
        stats = routing_stats(category, action, probability)
        counts = stats["strata_counts_and_hits"] | {"overall": [stats["tickets"], stats["hits"]]}
        by_seed[str(seed)] = {key: {"hits": hits, "tickets": n, "accuracy": hits / n}
                             for key, (n, hits) in counts.items()}
    pooled = {}
    for key in STRATA:
        hits = sum(row[key]["hits"] for row in by_seed.values())
        n = sum(row[key]["tickets"] for row in by_seed.values())
        pooled[key] = {"hits": hits, "tickets": n, "accuracy": hits / n}
    return {"by_holdout": by_seed, "pooled": pooled}


def expected_summary(fits, fixed, pairs):
    def stats(rows):
        result = {}
        for metric in METRICS:
            data = [row[metric] for row in rows]
            result[metric] = {"n": len(data), "mean": statistics.mean(data),
                              "sample_sd": statistics.stdev(data) if len(data) > 1 else None}
        return result

    rates = {(row["policy"], row["path_seed"]): {"training_reward_rate": row["reward_total"] / row["steps"]} |
             {key: row["heldout"]["pooled"][key]["accuracy"] for key in STRATA} for row in fits}
    differences = []
    for init_seed, path_seed in pairs:
        difference = {"init_seed": init_seed, "path_seed": path_seed}
        for metric in METRICS:
            difference[metric] = rates["CPPO", path_seed][metric] - rates["Standard PPO", path_seed][metric]
        differences.append(difference)
    return {"sample_unit": "one fitted policy after pooling its fixed holdout tracks",
            "policies": {policy: stats([rates[policy, path_seed] for _, path_seed in pairs]) for policy in INPUT_MODES},
            "paired_cppo_minus_standard": {"by_pair": differences, "across_pairs": stats(differences)},
            "fixed": fixed}


def assert_rejected(field, check, *args):
    try:
        check(*args)
    except Mismatch as error:
        if error.details["field"] == field:
            return error.details
        raise
    raise WorkflowError(f"Verifier accepted a corrupted {field}")


def audit(workflow, directory, stage):
    torch.set_num_threads(1)
    episodes, pairs = STAGES[stage]
    smoke = stage == "smoke"
    info = read_json(directory / "metadata.json")
    cfg = Config()
    expected = {**workflow.context(), "plan_sha256": PLAN_SHA256, "producer": PRODUCER, "stage": stage,
                "flow": "capped_age", "train_episodes": episodes, "train_pairs": [list(pair) for pair in pairs],
                "episode_length": 16, "update_interval": 8, "minibatch": 8, "ppo_epochs": 3,
                "device": "cpu", "torch_threads": 1, "modes": INPUT_MODES, "continuous_action": False,
                "ppo_parameters": {name: getattr(cfg, name) for name in PPO_FIELDS},
                "tickets": list(CATEGORIES), "desks": list(DESKS), "correct_desk_index": CORRECT_DESK.tolist(),
                "rng": {"train": ["path_seed", episodes, 1], "action": ["init_seed", "path_seed", episodes, 2],
                        "action_draw_dtype": "float32"}, "sources": file_hashes(workflow.root, SOURCES)}
    compare({key: info[key] for key in expected}, expected, "training configuration")
    signals, labels = prototypes()
    saved = arrays(directory / "prototypes.npz", ("signal", "onehot"))
    same_array(saved["signal"], signals, "office prototypes")
    same_array(saved["onehot"], labels, "category codebook")

    holdouts = {}
    holdout_info = {}
    for seed, (counts, sha) in HOLDOUTS[stage].items():
        original = holdout_source(stage, seed)
        copy = directory / "tracks" / original.name
        compare(digest(workflow.root / original), sha, "archived held-out SHA-256")
        compare(digest(copy), sha, "copied held-out SHA-256")
        track = arrays(copy, TRACK_FIELDS)
        check_track(track, seed, counts[0])
        switched = int(track["switched"].sum())
        compare([len(track["category"]), len(track["category"]) * 15 - switched, switched], list(counts),
                "held-out strata counts")
        holdouts[seed] = track
        holdout_info[str(seed)] = {"source": original.as_posix(), "sha256": sha,
                                    "strata": dict(zip(STRATA[1:], counts, strict=True))}
    compare(info["holdouts"], holdout_info, "holdout provenance")
    fits, counterexamples = [], []
    for slot, pair in enumerate(pairs):
        init_seed, path_seed = pair
        train = arrays(directory / "tracks" / track_name("train", path_seed), TRACK_FIELDS)
        entropy = [path_seed, episodes, 1]
        check_track(train, entropy, episodes)
        category = train["category"]
        for policy in INPUT_MODES:
            folder = directory / "fits" / f"{policy.lower().replace(' ', '-')}--{path_seed}"
            raw, updates = check_rollout(folder, pair, category)
            table, replay = checkpoint(folder, policy, pair, slot, category, raw, updates, signals, labels, smoke)
            saved_fit = read_json(folder / "summary.json")
            seconds = saved_fit["seconds"]
            require(math.isfinite(seconds) and seconds > 0, "Missing fit timing")
            reward = raw["reward"]
            fit = {"policy": policy, "init_seed": init_seed, "path_seed": path_seed, "episodes": episodes,
                   "steps": reward.size, "ppo_updates": episodes * 2, "adam_updates": episodes * 6,
                   "truncated_rollouts": episodes, "seconds": seconds, "reward_total": int(reward.sum()),
                   "training_reward_rate": int(reward.sum()) / reward.size, **replay,
                   "heldout": check_routes(folder / "routes", holdouts, policy, table)}
            compare(saved_fit, fit, f"{folder.name} fit summary")
            fits.append(fit)
            if smoke and policy == "CPPO":
                wrong_cut = [updates[0] | {"next_position": "10"}, *updates[1:]]
                counterexamples.append(assert_rejected("midpoint next position", check_updates, wrong_cut, category,
                                                       reward, raw["target_reward"]))
                switch = train["switched"].copy()
                episode = int(np.flatnonzero(category[1:, 0] != category[:-1, -1])[0]) + 1
                switch[episode, 0] = True
                counterexamples.append(assert_rejected("track switched", check_track, train | {"switched": switch},
                                                       entropy, episodes))
    fixed = {policy: check_routes(directory / "fixed" / policy.lower().replace(" ", "-"), holdouts, policy)
             for policy in FIXED}
    summary = expected_summary(fits, fixed, pairs)
    compare(read_json(directory / "summary.json"), summary, "fit-seed and paired aggregate")
    expected_denominators = [256, 16, 172, 68] if smoke else [3072, 192, 2042, 838]
    compare([fixed[FIXED[0]]["pooled"][key]["tickets"] for key in STRATA], expected_denominators,
            "pooled held-out denominators")
    for filename in ("training-reward.png", "algorithm-metrics.png", "seed-comparison.png"):
        with (directory / "plots" / filename).open("rb") as image:
            require(image.read(8) == b"\x89PNG\r\n\x1a\n", f"Invalid figure {filename}")
    seconds = sum(fit["seconds"] for fit in fits)
    timing = read_json(directory / "timing.json")
    compare(timing["fitting_seconds"], seconds, "total fitting seconds")
    compare(timing["estimated_formal_fit_seconds"], seconds * 3 * 1000 / 16 if smoke else None, "formal fit estimate")
    require(timing["elapsed_seconds"] >= seconds and timing["generation_and_review_reserve_seconds"] > 0,
            "Invalid timing evidence")
    return {"fits": len(fits), "episodes_per_fit": episodes, "ppo_updates_per_fit": episodes * 2,
            "adam_updates_per_fit": episodes * 6, "midpoint_cuts_per_fit": episodes,
            "heldout_denominators": dict(zip(STRATA, expected_denominators, strict=True)),
            "timing": timing, "summary": summary}, counterexamples


def verify(workflow, directory, stage, reviewer):
    started = perf_counter()
    assert_plan(workflow)
    role, native_id = identity(reviewer)
    require(role == "critic" and native_id != identity(PRODUCER)[1], "Use a Critic distinct from the Executor")
    manifest, subjects = manifest_subjects(workflow, directory, stage)
    record = {**workflow.context(), "stage": "smoke" if stage == "smoke" else "run", "experiment_stage": stage,
              "plan_sha256": PLAN_SHA256, "producer": PRODUCER, "reviewer": reviewer, "feedback_id": None,
              "checks": [*CHECKS], "manifest": manifest, "subjects": subjects,
              "implementation_sha256": file_hashes(workflow.root, REVIEW_SOURCES)}
    if stage == "smoke":
        record["checks"].append("Smoke replay recomputed pre-update critic values and rejected both boundary mutations")
    try:
        checked, counterexamples = audit(workflow, directory, stage)
        record.update(verdict="PASS", observed=checked, counterexamples=counterexamples, errors=[])
    except Mismatch as error:
        record.update(verdict="FAIL", errors=[error.details])
    except (WorkflowError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        record.update(verdict="FAIL", errors=[{"field": "audit condition", "message": str(error)}])
    record["review_seconds"] = perf_counter() - started
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=tuple(STAGES))
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reviewer", help="Native Critic identity. Defaults to the registered plan reviewer.")
    args = parser.parse_args()
    try:
        workflow = Workflow(Path.cwd())
        assert_plan(workflow)
        source, target = args.input_dir.resolve(), args.report.resolve()
        boundary = workflow.root / workflow.run_dir
        require(target.is_relative_to(boundary) and not target.is_relative_to(source), "Write the review beside the run files")
        reviewer = args.reviewer or read_json(workflow.root / workflow.state["plan_review"]["path"])["reviewer"]
        report = verify(workflow, source, args.stage, reviewer)
        write_json(target, report)
        print(json.dumps({"report": target.relative_to(workflow.root).as_posix(), "verdict": report["verdict"],
                          "errors": report["errors"]}, indent=2, allow_nan=False))
        if report["verdict"] == "FAIL":
            parser.exit(1)
    except (WorkflowError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
