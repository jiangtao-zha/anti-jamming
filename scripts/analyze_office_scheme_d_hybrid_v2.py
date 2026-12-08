"""Replay saved Scheme D evidence and summarize paired office results."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import office_hybrid_resources as resources
from scripts import office_scheme_d_hybrid_v2 as experiment
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, write_csv
from scripts.chapter4 import baseline
from scripts.office_markov_dynamics import optimizer_steps


METRICS = ("reward", "route_accuracy", "completion", "budget_minutes", "unused_minutes")


def read_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays.items())


def verify_fit(folder, row, signals, labels, train, test):
    policy, seed = row["policy"], row["init_seed"]
    joint = policy == "joint-cppo"
    agent = experiment.make_agent(policy, signals, labels, seed)
    require(row["initial_weight_sha256"] == baseline.fingerprint(agent), "Unexpected initial weights")
    stored = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    require(stored["continuous_action"] is joint and stored["input_mode"] == experiment.POLICIES[policy],
            "Wrong saved action space")
    for module in baseline.WEIGHT_MODULES:
        getattr(agent, module).load_state_dict(stored[module])
    agent.optimizer.load_state_dict(stored["optimizer"])
    for group in agent.optimizer.param_groups:
        require(group["lr"] == experiment.LR, "Checkpoint learning rate changed")
        for parameter in group["params"]:
            require(optimizer_steps(agent, parameter) == row["adam_updates"], "Adam cadence changed")
            require(torch.isfinite(parameter).all(), "Nonfinite checkpoint parameter")
    require(row["final_weight_sha256"] == baseline.fingerprint(agent), "Checkpoint fingerprint changed")
    actual, predictions = experiment.evaluate(agent, signals, labels, test)
    require(actual == row["heldout"], "Heldout summary did not replay")
    saved = read_arrays(folder / "heldout.npz")
    for key, values in predictions.items():
        np.testing.assert_array_equal(values, saved[key])

    # Independently recompute paid and processed minutes directly from saved actions.
    raw = read_arrays(folder / "rollout.npz")
    categories, required, terminal = (train[k].ravel() for k in ("category", "required", "terminal"))
    require(len(raw["desk"]) == len(categories) == experiment.EPISODES * LENGTH, "Wrong rollout size")
    require(np.all((raw["desk"] >= 0) & (raw["desk"] < len(resources.BUDGET_WINDOWS))), "Invalid saved department")
    desk, latent = raw["desk"], raw["latent"]
    fraction = (squash_unit(torch.from_numpy(latent)).numpy()
                if joint else resources.DEFAULT_FRACTIONS[desk])
    np.testing.assert_array_equal(raw["fraction"], fraction)
    lower, upper = resources.BUDGET_WINDOWS[desk].T
    reserved = lower + (upper - lower) * raw["fraction"]
    routed = CORRECT_DESK[categories] == desk
    used = np.minimum(reserved, required) * routed
    complete = routed & (reserved >= required)
    utility = resources.COMPLETION_VALUE * complete + resources.PROGRESS_VALUE * (used / required)
    expected_reward = utility - resources.COST_PER_MINUTE * reserved
    for key, values in (("budget", reserved), ("routed", routed), ("complete", complete), ("used", used),
                        ("reward", expected_reward)):
        np.testing.assert_allclose(raw[key], values, atol=1e-14, rtol=0)
    require(all(np.isfinite(raw[k]).all() for k in ("old_score", "value", "latent")), "Nonfinite rollout data")
    diagnostics = read_arrays(folder / "updates.npz")["records"]
    expected_updates = len(categories) // experiment.INTERVAL
    require(diagnostics.shape == (expected_updates, 6) and np.isfinite(diagnostics).all(), "Missing PPO logs")
    np.testing.assert_array_equal(diagnostics[:, 4], np.arange(1, expected_updates + 1) * experiment.cadence.EPOCHS)
    terminal_cut = terminal[experiment.INTERVAL - 1::experiment.INTERVAL]
    require(np.all(diagnostics[terminal_cut, 5] == 0), "Terminal rollout used value bootstrap")
    require(np.any(diagnostics[~terminal_cut, 5] != 0), "Nonterminal bootstrap missing")
    require(row["nonterminal_rollouts"] == int((~terminal_cut).sum()), "Terminal counts differ")
    require(row["max_initial_ratio_error"] == float(diagnostics[:, 0].max()) < 1e-4,
            "Stored likelihood check failed")
    if joint:
        require(np.all(diagnostics[:, 2:4].max(axis=0) > 0)
                and all(value > 0 for value in row["continuous_weight_change_norm"].values()),
                "Continuous-head update missing")
    else:
        require(np.all(diagnostics[:, 2:4] == 0) and actual["budget_only_gain"] == 0, "Fixed arm used learned budget")
    return raw


def statistics(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def compare(rows, pairs):
    methods = experiment.POLICIES
    by_method = {}
    for method in methods:
        seed_rows = [row for row in rows if row["policy"] == method]
        by_method[method] = {
            **{key: statistics([row["heldout"][key] for row in seed_rows]) for key in METRICS},
            "switch_route_accuracy": statistics([row["heldout"]["switch"]["route_accuracy"] for row in seed_rows]),
            "switch_completion": statistics([row["heldout"]["switch"]["completion"] for row in seed_rows]),
            "stay_route_accuracy": statistics([row["heldout"]["stay"]["route_accuracy"] for row in seed_rows]),
            "stay_completion": statistics([row["heldout"]["stay"]["completion"] for row in seed_rows]),
            "last_100_training_reward": statistics([row["training_last_100_reward"] for row in seed_rows]),
        }
    final = {(row["policy"], row["init_seed"]): row["heldout"] for row in rows}
    contrasts = {}
    for control in ("discrete-cppo", "standard-ppo"):
        entries = []
        for seed, _ in pairs:
            joint, fixed = final[("joint-cppo", seed)], final[(control, seed)]
            difference = {key: joint[key] - fixed[key] for key in METRICS}
            allocation_gain = joint["budget_only_gain"]
            routing_gain = joint["same_route_fixed_reward"] - fixed["reward"]
            require(abs(difference["reward"] - allocation_gain - routing_gain) < 1e-12, "Gain decomposition failed")
            entries.append({"seed": seed, **difference, "allocation_gain": allocation_gain, "routing_gain": routing_gain})
        contrasts[control] = {"by_seed": entries, **{
            key: statistics([row[key] for row in entries]) for key in (*METRICS, "allocation_gain", "routing_gain")
        }}
    return {"by_method": by_method, "paired_joint_minus_control": contrasts}


def analyze(run):
    _, pairs, signals, labels, train, test = experiment.input_data()
    formal = run / "formal"
    config = read_json(formal / "config.json")
    require(config["source_hashes"] == {name: digest(Path(name)) for name in experiment.SOURCES}, "Trainer changed")
    require(config["preflight_sha256"] == digest(run / "preflight" / "preflight.json"), "Preflight mismatch")
    service = read_arrays(formal / "service_times.npz")
    np.testing.assert_array_equal(service["holdout"], test["required"])
    for _, seed in pairs:
        np.testing.assert_array_equal(service[f"train_{seed}"], train[seed]["required"])
    rows = read_json(formal / "fit_results.json")
    require([(r["policy"], r["init_seed"], r["path_seed"]) for r in rows] ==
            [(method, init, path) for init, path in pairs for method in experiment.POLICIES], "Fits missing")
    curves, heldout_rows, budget_rows = [], [], []
    for row in rows:
        policy, seed, path = (row[k] for k in ("policy", "init_seed", "path_seed"))
        folder = formal / "fits" / f"{policy}--{path}"
        require(row == read_json(folder / "summary.json"), "Duplicate summary differs")
        raw = verify_fit(folder, row, signals, labels, train[path], test)
        metrics = row["heldout"]
        heldout_rows.append({"policy": policy, "seed": seed, **{k: metrics[k] for k in METRICS},
                             "allocation_gain": metrics["budget_only_gain"]})
        for ticket, detail in metrics["by_ticket"].items():
            budget_rows.append({"policy": policy, "seed": seed, "ticket": ticket, **detail})
        for end in range(100, experiment.EPISODES + 1, 100):
            part = slice((end - 100) * LENGTH, end * LENGTH)
            curves.append({"policy": policy, "seed": seed, "episode": end,
                           "reward": float(raw["reward"][part].mean()), "route_accuracy": float(raw["routed"][part].mean()),
                           "completion": float(raw["complete"][part].mean()), "budget_minutes": float(raw["budget"][part].mean())})
    write_csv(run / "training_curves.csv", curves)
    write_csv(run / "heldout_metrics.csv", heldout_rows)
    write_csv(run / "budget_by_ticket.csv", budget_rows)
    results = compare(rows, pairs)
    write_json(run / "summary.json", results)
    record = {
        "status": "PASS", "checkpoints_reloaded": len(rows), "training_steps_recomputed": sum(r["steps"] for r in rows),
        "heldout_steps_replayed": len(rows) * test["category"].size, "test_episodes": len(test["category"]),
        "ppo_updates_per_fit": rows[0]["ppo_updates"], "adam_updates_per_fit": rows[0]["adam_updates"],
        "nonterminal_rollouts_per_fit": rows[0]["nonterminal_rollouts"],
        "max_initial_ratio_error": max(r["max_initial_ratio_error"] for r in rows),
        "archive_manifest_sha256": experiment.ARCHIVE_SHA,
    }
    write_json(run / "verification.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    analyze(parser.parse_args().run)
