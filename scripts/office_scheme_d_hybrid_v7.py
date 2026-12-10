"""Frozen Scheme D office-ticket evaluation with five prescribed budget priors."""

import argparse
import csv
from itertools import product
from pathlib import Path
import platform

import numpy as np
import torch

from scripts import evaluate_office_scheme_d_hybrid_v6 as audit_v6
from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays, statistics
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics
from scripts.office_hybrid_optimum import expected_reward, expected_terms, optimum


V6 = Path("results/workflow/office-scheme-d-hybrid-v6")
BASE_COMMIT = "ad6e40549f407c63b93a3c58884ec2a889620eb8"
EPISODES = 3000
PAIRS = ((42, 1701), (43, 1702), (44, 1703), (45, 1704), (46, 1705))
CONDITIONS = (("A", 0), ("B", -5), ("C", 5), ("D", -10), ("E", 10))
TEST_SEED, TEST_EPISODES = 90683, 1024
CODE = Path(__file__)
PREPARED = ("environment_check.json", "model_fingerprints.json", "prior_parameters.csv", "historical_training.csv")
METRICS = ("reward", "route_accuracy", "completion", "budget_minutes", "service_value", "capacity_cost",
           "expected_reward", "theory_gap_test", "theory_gap_expected")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def priors(conditions=CONDITIONS, default_minutes=env.DEFAULT_MINUTES):
    """Apply each uniform relative bias in minutes before the original action mapping."""
    low, high = env.BUDGET_WINDOWS.T
    offsets = np.array([offset for _, offset in conditions], dtype=float)
    require(np.all(np.isfinite(offsets) & (np.abs(offsets) <= 10)), "Budget bias exceeds 10 percent")
    minutes = default_minutes * (1 + offsets[:, None] / 100)
    require(np.all(np.isfinite(minutes) & (minutes >= low) & (minutes <= high)),
            "Prescribed budget is outside a department's legal range")
    return minutes, (minutes - low) / (high - low)


def prior_rows():
    minutes, units = priors()
    np.testing.assert_array_equal(units[0], env.DEFAULT_FRACTIONS)
    theory = optimum()
    for (group, bias), minute_row, unit_row in zip(CONDITIONS, minutes, units, strict=True):
        for category, row in enumerate(theory):
            desk = row["desk"]
            budget = minute_row[desk]
            yield {"group": group, "bias_pct": bias, "category": row["category"], "department": DESKS[desk],
                   "range_min_minutes": env.BUDGET_WINDOWS[desk, 0],
                   "range_max_minutes": env.BUDGET_WINDOWS[desk, 1], "default_minutes": row["default_minutes"],
                   "bias_minutes": budget, "action_fraction": unit_row[desk], "optimum_minutes": row["optimum_minutes"],
                   "expected_completion_if_correct": float(expected_terms(category, budget)[0]),
                   "expected_reward_if_correct": float(expected_reward(category, desk, budget)),
                   "optimum_expected_reward": row["optimum_reward"]}


def load_models(signals, labels):
    receipts = read_json(V6 / "training_receipt.json")
    require([(r["method"], r["seed"], r["path"]) for r in receipts] ==
            [(method, *pair) for method, pair in product(v6.METHODS, PAIRS)], "Incomplete paired model archive")
    archive_rows = [r for r in csv_rows(V6 / "evaluation/test_state_parameters.csv")
                    if int(r["episode"]) == EPISODES and r["test"] == "original"]
    for record in receipts:
        method, seed, path = (record[key] for key in ("method", "seed", "path"))
        folder = v6.fit_dir(V6, method, path)
        receipt, = [c for c in record["checkpoints"] if c["episode"] == EPISODES]
        file = folder / receipt["file"]
        require(digest(file) == receipt["file_sha256"], f"Checkpoint byte hash changed: {file}")
        agent = v6.make_agent(method, signals, labels, seed)
        require(baseline.fingerprint(agent) == record["initial_weight_sha256"], "Initialization changed")
        saved = torch.load(file, weights_only=True, map_location="cpu")
        for name in baseline.WEIGHT_MODULES:
            module = getattr(agent, name)
            module.load_state_dict(saved[name])
            module.requires_grad_(False).eval()
        require(baseline.fingerprint(agent) == receipt["model_sha256"], "Checkpoint tensors changed")
        prior = record["archived_3000_sha256"]
        if prior is not None:
            require(prior == receipt["model_sha256"] == v6.archived_receipt(method, path)["final_weight_sha256"],
                    "V4/V5 model fingerprint differs from V6")
        optimizer = saved["optimizer"]
        rates = [group["lr"] for group in optimizer["param_groups"]]
        adam_steps = {int(state["step"].item()) for state in optimizer["state"].values()}
        expected_groups = agent.optimizer.param_groups
        require(rates == [group["lr"] for group in expected_groups] and
                [len(group["params"]) for group in optimizer["param_groups"]] ==
                [len(group["params"]) for group in expected_groups] and
                adam_steps == {18000}, "Archived optimizer configuration differs")
        policy = v6.policy_table(agent, signals, labels)
        snapshot = folder / "monitor_snapshots.npz"
        data = read_arrays(snapshot)
        slot, = np.flatnonzero(data["episode"] == EPISODES)
        for key, values in zip(("probabilities", "mean", "std"), policy, strict=True):
            np.testing.assert_array_equal(values, data[key][slot])
            require(np.isfinite(values).all(), "Nonfinite frozen policy")
        np.testing.assert_allclose(policy.probabilities.sum(axis=-1), 1, rtol=1e-6, atol=0)
        desk, fraction = v6.greedy(policy)
        stored = [r for r in archive_rows if r["method"] == method and int(r["seed"]) == seed]
        require([r["category"] for r in stored] == list(TICKETS), "Archived category order differs")
        np.testing.assert_array_equal([DESKS[d] for d in desk], [r["chosen_strategy"] for r in stored])
        low, high = env.BUDGET_WINDOWS[desk].T
        np.testing.assert_array_equal(low + fraction * (high - low), [float(r["budget_minutes"]) for r in stored])
        require(baseline.fingerprint(agent) == receipt["model_sha256"], "Frozen forward changed tensors")
        yield {"method": method, "seed": seed, "path": path, "episode": EPISODES, "checkpoint": str(file),
               "checkpoint_sha256": receipt["file_sha256"], "model_sha256": receipt["model_sha256"],
               "original_v4_v5_sha256": prior, "archived_lr": rates, "adam_steps": next(iter(adam_steps)),
               "forward_matches_v6_bitwise": True, "snapshot_sha256": digest(snapshot),
               "rollout_sha256": digest(folder / "rollout.npz")}, policy


def historical_training(fingerprints, tracks):
    archived = {(r["method"], int(r["seed"]), int(r["episode"])): float(r["sampled_reward"])
                for r in csv_rows(V6 / "evaluation/monitor_curves.csv") if 0 < int(r["episode"]) <= EPISODES}
    rows = []
    n = EPISODES * LENGTH
    window = v6.EVAL_EVERY * LENGTH
    for record in fingerprints:
        method, seed, path = (record[key] for key in ("method", "seed", "path"))
        log = read_arrays(v6.fit_dir(V6, method, path) / "rollout.npz")
        category, required = (tracks[path][k][:EPISODES].ravel() for k in ("category", "required"))
        reward = log["reward"][:n]
        replay = env.process(category, required, log["desk"][:n], log["fraction"][:n])
        np.testing.assert_array_equal(replay.reward, reward)
        for end in range(window, n + 1, window):
            episode = end // LENGTH
            mean = float(reward[end - window:end].mean())
            require(mean == archived[method, seed, episode], "Historical sampled reward differs from V6")
            rows.append({"method": method, "seed": seed, "path": path, "episode": episode,
                         "window_episodes": v6.EVAL_EVERY, "sampled_reward": mean})
    require(len(rows) == len(archived) == 600, "Incomplete historical reward evidence")
    return rows


def verify_old_test(policies):
    track = read_arrays(V6 / "evaluation/fresh_test.npz")
    for key, data in v6.bank(v6.FRESH_TEST_SEED, v6.FRESH_TEST_EPISODES).items():
        np.testing.assert_array_equal(track[key], data)
    rows = [r for r in csv_rows(V6 / "evaluation/test_metrics.csv")
            if r["test"] == "fresh" and int(r["episode"]) == EPISODES]
    require(len(rows) == 10, "Missing V6 test records")
    for row in rows:
        method, seed = row["method"], int(row["seed"])
        outcome = v6.deterministic_score(policies[method, seed], track)
        for key, value in env.summarize(outcome, track["required"]).items():
            np.testing.assert_allclose(value, float(row[key]), rtol=0, atol=1e-12)


def prepare(run):
    require(not run.exists() or not any(run.iterdir()), "Prepare requires an empty run directory")
    config, original_pairs, signals, labels, old_tracks, _ = v6.v2.input_data()
    pairs, _, tracks = audit_v6.track_replay(V6, config, original_pairs)
    protocol = read_json(V6 / "protocol.json")
    training, locked = protocol["training"], protocol["locked_cppo"]
    ppo = training["ppo"]
    require(pairs == PAIRS and len(protocol["environment"]["states"]) == 15 and len(TICKETS) == 5,
            "Scheme D or paired seeds changed")
    require((training["episode_steps"], training["interval"], ppo["lr"], ppo["max_grad_norm"],
             locked["head_lr"], locked["split"], locked["rollout_steps"], locked["max_grad_norm"])
            == (16, 8, .0001, .5, .0003, True, 8, .5), "Locked configuration changed")
    for _, path in original_pairs:
        for key, values in old_tracks[path].items():
            np.testing.assert_array_equal(tracks[path][key][:EPISODES], values)
    used_seeds = {config["holdout"]["seed"], v6.MONITOR_SEED, v6.FRESH_TEST_SEED, 90623,
                  v6.v5.v4.VALIDATION_SEED, v6.v5.VALIDATION_SEED, *(s for pair in pairs for s in pair)}
    require(TEST_SEED not in used_seeds, "V7 test seed was previously used in V6 or earlier")
    models = list(load_models(signals, labels))
    fingerprints = [record for record, _ in models]
    verify_old_test({(record["method"], record["seed"]): policy for record, policy in models})
    history = historical_training(fingerprints, tracks)
    budgets = list(prior_rows())
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "model_fingerprints.json", fingerprints)
    write_csv(run / "prior_parameters.csv", budgets)
    write_csv(run / "historical_training.csv", history)
    write_json(run / "environment_check.json", {
        "reference_commit": BASE_COMMIT, "v6_protocol_sha256": digest(V6 / "protocol.json"),
        "v6_training_receipt_sha256": digest(V6 / "training_receipt.json"),
        "v6_core_source_hashes": protocol["source_hashes"], "resources": protocol["resources"],
        "scheme_d_kernel": protocol["environment"], "base_training": training, "locked_cppo": locked,
        "v6_trajectory_hashes": protocol["track_hashes"], "training_tracks_replayed": len(tracks),
        "original_training_prefixes_replayed": len(old_tracks), "v2_manifest_sha256": v6.v2.ARCHIVE_SHA,
        "prototype_sha256": digest(v6.v2.ARCHIVE / "prototypes.npz"),
        "historical_reward_windows_replayed": len(history), "v6_old_test_steps_replayed": 8192,
        "v6_old_test_models_replayed": len(models), "previous_seeds_checked": sorted(used_seeds),
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__,
    })
    write_json(run / "protocol.json", {
        "reference_commit": BASE_COMMIT, "code_sha256": digest(CODE), "training_in_v7": False,
        "checkpoint_episode": EPISODES, "seed_pairs": PAIRS, "primary_group": "A",
        "conditions": [{"group": group, "bias_pct": bias} for group, bias in CONDITIONS],
        "test": {"seed": TEST_SEED, "episodes": TEST_EPISODES, "steps_per_episode": LENGTH,
                 "state_entropy": [TEST_SEED, 41027, 6], "demand_entropy": [TEST_SEED, 41027, 1]},
        "bias_basis": "Uniform multiplicative physical reservation minutes",
        "theory_basis": "Category-conditional demand, uniform 20 percent category weights for population expectation",
        "purpose": "Reproduce the previously reported V7 frozen evaluation with the original PyTorch checkpoint files",
        "prepared_sha256": {name: digest(run / name) for name in PREPARED},
    })
    print("Verified V6 sources, tracks, 10 checkpoints, 600 historical reward windows and original default budgets.")


def score(track, desk, fraction):
    category = track["category"]
    return env.process(category, track["required"], desk[category], fraction[category])


def metrics(outcome, track, desk, fraction, oracle_test, oracle_expected):
    low, high = env.BUDGET_WINDOWS[desk].T
    minutes = low + fraction * (high - low)
    expected = float(np.mean([expected_reward(i, d, b)
                             for i, (d, b) in enumerate(zip(desk, minutes, strict=True))]))
    return env.summarize(outcome, track["required"]) | {
        "expected_reward": expected, "theory_gap_expected": oracle_expected - expected,
        "theory_gap_test": oracle_test - float(outcome.reward.mean()),
    }


def paired_delta(joint, standard, same_route):
    budget_gain = joint.reward - same_route.reward
    route_gain = same_route.reward - standard.reward
    np.testing.assert_allclose(budget_gain + route_gain, joint.reward - standard.reward, rtol=0, atol=1e-12)
    return budget_gain, route_gain


def test_track():
    track = v6.bank(TEST_SEED, TEST_EPISODES)
    model = dynamics.kernel("D")
    states = dynamics.sample_states(model, [TEST_SEED, 41027, 6], TEST_EPISODES, LENGTH)
    np.testing.assert_array_equal(model.category[states], track["category"])
    require(len(np.unique(states)) == 15, "The held-out bank does not cover all combination states")
    return track | {"markov_state": states}


def evaluate(run):
    protocol = read_json(run / "protocol.json")
    require(protocol["code_sha256"] == digest(CODE) and protocol["prepared_sha256"] ==
            {name: digest(run / name) for name in PREPARED}, "Prepared evidence changed")
    check = read_json(run / "environment_check.json")
    require(check["v6_protocol_sha256"] == digest(V6 / "protocol.json")
            and check["v6_training_receipt_sha256"] == digest(V6 / "training_receipt.json")
            and check["v6_core_source_hashes"] == {name: digest(Path(name)) for name in v6.SOURCES},
            "V6 provenance changed")
    _, _, signals, labels, _, _ = v6.v2.input_data()
    models = list(load_models(signals, labels))
    require([record for record, _ in models] == read_json(run / "model_fingerprints.json"),
            "Frozen model evidence changed after preparation")
    policies = {(record["method"], record["seed"]): policy for record, policy in models}
    _, units = priors()
    theory = optimum()
    low, high = env.BUDGET_WINDOWS[CORRECT_DESK].T
    optimal = (np.array([r["optimum_minutes"] for r in theory]) - low) / (high - low)
    track = test_track()
    reference = score(track, CORRECT_DESK, optimal)
    oracle_test = float(reference.reward.mean())
    oracle_expected = float(np.mean([r["optimum_reward"] for r in theory]))

    scores, contrasts, states, raw = [], [], [], {}
    for seed, path in PAIRS:
        joint, standard = (policies[method, seed] for method in v6.METHODS)
        j_desk, j_unit = v6.greedy(joint)
        s_desk, s_unit = v6.greedy(standard)
        j_out = score(track, j_desk, j_unit)
        a_out = v6.deterministic_score(standard, track)
        np.testing.assert_array_equal(j_out.reward, v6.deterministic_score(joint, track).reward)
        identity = {"seed": seed, "path": path}
        scores.append({"method": v6.CPPO, "group": "joint", "bias_pct": None} | identity |
                      metrics(j_out, track, j_desk, j_unit, oracle_test, oracle_expected))
        raw[f"cppo_{seed}"] = j_out._asdict() | {"desk_by_case": j_desk, "fraction_by_case": j_unit}
        for category, ticket in enumerate(TICKETS):
            desk = j_desk[category]
            mask = track["category"] == category
            states.append(identity | {"category": ticket, "chosen_department": DESKS[desk],
                                      "correct_department": DESKS[CORRECT_DESK[category]],
                                      "learned_minutes": float(j_out.budget[mask][0]),
                                      "default_minutes_same_route": env.DEFAULT_MINUTES[desk],
                                      "theory_minutes_correct_route": theory[category]["optimum_minutes"],
                                      "completion": float(j_out.complete[mask].mean()),
                                      "reward": float(j_out.reward[mask].mean())})
        completions = []
        for (group, bias), unit in zip(CONDITIONS, units, strict=True):
            s_out = score(track, s_desk, unit[s_desk])
            np.testing.assert_array_equal(s_out.routed, a_out.routed)
            if group == "A":
                np.testing.assert_array_equal(unit[s_desk], s_unit)
                for actual, original in zip(s_out, a_out, strict=True):
                    np.testing.assert_array_equal(actual, original)
            same_route = score(track, j_desk, unit[j_desk])
            budget_gain, route_gain = paired_delta(j_out, s_out, same_route)
            evaluated = metrics(s_out, track, s_desk, unit[s_desk], oracle_test, oracle_expected)
            scores.append({"method": v6.STANDARD, "group": group, "bias_pct": bias} | identity | evaluated)
            contrasts.append({"group": group, "bias_pct": bias} | identity |
                             {"cppo_minus_standard": float((j_out.reward - s_out.reward).mean()),
                              "cppo_budget_only_gain": float(budget_gain.mean()),
                              "cppo_route_component": float(route_gain.mean()),
                              "standard_budget_only_vs_a": float((s_out.reward - a_out.reward).mean()),
                              "cppo_wins": bool(j_out.reward.mean() > s_out.reward.mean())})
            raw[f"standard_{group}_{seed}"] = s_out._asdict() | {
                "desk_by_case": s_desk, "fraction_by_case": unit[s_desk],
                "cppo_route_fixed_reward": same_route.reward}
            completions.append((bias, evaluated["completion"]))
        require(np.all(np.diff([value for _, value in sorted(completions)]) >= 0),
                "A larger budget reduced completion at a fixed route")

    grouped = {}
    for group in ("joint", *(key for key, _ in CONDITIONS)):
        rows = [r for r in scores if r["group"] == group]
        require(len(rows) == len(PAIRS), "Missing seed")
        grouped[group] = {metric: statistics([r[metric] for r in rows]) for metric in METRICS}
    paired = {}
    for group, _ in CONDITIONS:
        rows = [r for r in contrasts if r["group"] == group]
        paired[group] = {key: statistics([r[key] for r in rows]) for key in (
            "cppo_minus_standard", "cppo_budget_only_gain", "cppo_route_component", "standard_budget_only_vs_a")}
        paired[group]["cppo_wins"] = sum(r["cppo_wins"] for r in rows)
    write_csv(run / "per_seed_metrics.csv", scores)
    write_csv(run / "paired_effects.csv", contrasts)
    write_csv(run / "learned_parameters.csv", states)
    np.savez_compressed(run / "fresh_test.npz", **track)
    raw["category_expected_optimum"] = reference._asdict() | {
        "desk_by_case": CORRECT_DESK, "fraction_by_case": optimal}
    np.savez_compressed(run / "test_outcomes.npz",
                        **{f"{prefix}__{key}": values
                           for prefix, row in raw.items() for key, values in row.items()})
    files = ("per_seed_metrics.csv", "paired_effects.csv", "learned_parameters.csv",
             "fresh_test.npz", "test_outcomes.npz")
    write_json(run / "summary.json", {
        "protocol_sha256": digest(run / "protocol.json"), "result_sha256": {name: digest(run / name) for name in files},
        "steps_per_policy": int(track["category"].size),
        "category_counts": np.bincount(track["category"].ravel()).tolist(),
        "markov_state_counts": np.bincount(track["markov_state"].ravel()).tolist(),
        "theory": {"uniform_expected": oracle_expected, "same_test_realized": oracle_test},
        "scores": grouped, "paired": paired,
    })
    print(f"Completed {len(scores)} frozen policy evaluations on {track['category'].size} common steps.")
    for group, row in grouped.items():
        print(f"{group}: reward {row['reward']['mean']:.8f}, SD {row['reward']['sd']:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    v6.v5.v4.setup_torch()
    if args.stage == "prepare":
        prepare(args.run)
    else:
        evaluate(args.run)


if __name__ == "__main__":
    main()
