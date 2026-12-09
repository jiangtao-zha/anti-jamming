"""Replay validation, then evaluate only the locked CPPO configuration on the original test bank."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v3 as trial
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays, statistics
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, TICKETS, write_csv
from scripts.office_hybrid_optimum import expected_reward, optimum
from scripts.office_markov_dynamics import optimizer_steps


def candidate_folder(root, row):
    return root / "validation_fits" / f"{row['candidate']}--{row['path']}"


def replay_training(raw, row, track):
    category, required, terminal = (track[k].ravel() for k in ("category", "required", "terminal"))
    np.testing.assert_array_equal(raw["fraction"], squash_unit(torch.from_numpy(raw["latent"])).numpy())
    score = env.process(category, required, raw["desk"], raw["fraction"])
    for key in ("budget", "routed", "complete", "reward"):
        np.testing.assert_array_equal(raw[key], getattr(score, key))
    logs = raw["updates"]
    np.testing.assert_array_equal(logs[:, 0], [trial.exploration(i) for i in range(0, len(category), trial.v2.INTERVAL)])
    require(np.isfinite(logs).all() and logs[:, 2].max() > 0, "Invalid budget update diagnostics")
    cut_terminal = terminal[trial.v2.INTERVAL - 1::trial.v2.INTERVAL]
    require(np.all(logs[cut_terminal, 3] == 0) and np.any(logs[~cut_terminal, 3] != 0), "Invalid value bootstrap")
    scale = np.repeat(logs[:, 0].astype(np.float32), trial.v2.INTERVAL)
    noise = np.random.default_rng([row["seed"], row["path"], 41027, 2]).standard_normal(len(category), dtype=np.float32)
    np.testing.assert_array_equal(raw["latent"], raw["mean"] + scale * noise)
    require(logs[:, 1].max() == row["max_ratio_error"] < 1e-4, "PPO likelihood replay check failed")
    return {
        "candidate": row["candidate"], "seed": row["seed"], "adam_updates": row["adam_updates"],
        "sampled_noise_sd": float(((raw["latent"] - raw["mean"])/scale).std()),
        "first_100_fraction_sd": float(raw["fraction"][:100 * LENGTH].std()),
        "last_100_fraction_sd": float(raw["fraction"][-100 * LENGTH:].std()),
        "budget_gradient_first_100_mean": float(logs[:200, 2].mean()),
        "budget_gradient_last_100_mean": float(logs[-200:, 2].mean()),
        "budget_head_change_norm": row["budget_head_change_norm"], "max_ratio_error": row["max_ratio_error"],
    }


def training_windows(name, seed, raw):
    rows = []
    for end in range(100, trial.v2.EPISODES + 1, 100):
        window = slice((end - 100) * LENGTH, end * LENGTH)
        rows.append({"method": name, "seed": seed, "episode": end, "reward": float(raw["reward"][window].mean()),
                     "route_accuracy": float(raw["routed"][window].mean()),
                     "completion": float(raw["complete"][window].mean())})
    return rows


def verify_validation(run, data):
    config, pairs, signals, labels, tracks, _ = data
    protocol, selection = (read_json(run / name) for name in ("protocol.json", "selection.json"))
    require(protocol["source_sha256"] == {p.name: digest(p) for p in trial.SOURCES}, "Training source changed")
    require(protocol["resources"] == env.specification() and protocol["environment"] == config["environment"],
            "Environment or reward changed")
    validation = trial.validation_track()
    track_file = run / "validation_track.npz"
    require(digest(track_file) == protocol["validation_sha256"], "Validation fingerprint changed")
    stored = read_arrays(track_file)
    for key, values in validation.items():
        np.testing.assert_array_equal(values, stored[key])
    candidates = selection["candidates"]
    require([(row["candidate"], row["seed"], row["path"]) for row in candidates] ==
            [(name, seed, path) for name in trial.CANDIDATES for seed, path in pairs], "Candidate runs are incomplete")
    diagnostics, policies, curves = [], {}, []
    for row in candidates:
        folder = candidate_folder(run, row)
        require(row == read_json(folder / "summary.json"), "Candidate receipt differs")
        model_path = folder / "checkpoint.pt"
        require(digest(model_path) == row["checkpoint_sha256"], "Candidate checkpoint changed")
        policy = trial.JointPolicy(row["candidate"], signals, labels, row["seed"])
        policy.load(model_path)
        require(policy.base.optimizer.param_groups[-1]["lr"] == trial.BUDGET_LR, "Budget learning rate changed")
        for group in policy.base.optimizer.param_groups:
            for parameter in group["params"]:
                require(optimizer_steps(policy.base, parameter) == row["adam_updates"] == 18000
                        and torch.isfinite(parameter).all(), "Invalid checkpoint parameter or optimizer count")
        action = trial.pick(policy, signals, labels)
        replay, _ = trial.measure(validation, *action)
        require(replay == row["validation"], "Validation score did not replay")
        raw = read_arrays(folder / "training.npz")
        diagnostics.append(replay_training(raw, row, tracks[row["path"]]))
        if row["candidate"] == selection["selected"]:
            policies[("joint-cppo", row["seed"])] = action
            curves.extend(training_windows("joint-cppo", row["seed"], raw))
    controls = {}
    for (seed, path), row in zip(pairs, selection["standard"], strict=True):
        agent, archived = trial.archived_agent("standard-ppo", signals, labels, seed, path)
        require(row["seed"] == seed and row["path"] == path and row["checkpoint"] == archived.as_posix()
                and row["sha256"] == digest(archived), "Standard PPO changed")
        desk, fraction, _ = trial.v2.policy_moments(agent, signals, labels)
        expect, _ = trial.measure(validation, desk, fraction)
        require(expect == row["validation"], "Standard PPO validation did not replay")
        controls[seed] = expect["reward"]
        policies[("standard-ppo", seed)] = (desk, fraction)
        curves.extend(training_windows("standard-ppo", seed, read_arrays(archived.with_name("rollout.npz"))))
    chosen, _ = trial.rank_selection(candidates, controls)
    require(chosen == selection["selected"], "Selection does not match the validation rule")
    return chosen, policies, curves, diagnostics


def state_results(method, seed, action):
    choices, fractions = action
    budgets = env.BUDGET_WINDOWS[choices]
    minutes = budgets[:, 0] + (budgets[:, 1] - budgets[:, 0]) * fractions
    return [{"method": method, "seed": seed, "category": name, "desk": int(choices[i]),
             "minutes": float(minutes[i]), "expected_reward": float(expected_reward(i, choices[i], minutes[i]))}
            for i, name in enumerate(TICKETS)]


def evaluate(run, data):
    final = run / "final"
    require(not final.exists(), "The final test bank was already evaluated for this run")
    chosen, policies, curves, diagnostics = verify_validation(run, data)
    test = data[-1]
    parameter_rows, fitted, evidence = [], [], {}
    theory = optimum()
    expected_default = float(np.mean([r["default_reward"] for r in theory]))
    expected_best = float(np.mean([r["optimum_reward"] for r in theory]))
    best_minutes = np.array([r["optimum_minutes"] for r in theory])
    lo, hi = env.BUDGET_WINDOWS[CORRECT_DESK].T
    optimum_action = (CORRECT_DESK, (best_minutes - lo) / (hi - lo))
    optimum_score, raw = trial.measure(test, *optimum_action)
    evidence.update({f"optimum_{key}": array for key, array in raw.items()})
    parameter_rows.extend(state_results("theoretical", None, optimum_action))
    for (method, seed), action in policies.items():
        score, raw = trial.measure(test, *action)
        expected = state_results(method, seed, action)
        parameter_rows.extend(expected)
        fitted.append({"method": method, "seed": seed, "reward": score["reward"],
                       "expected_reward": float(np.mean([r["expected_reward"] for r in expected])),
                       "route_accuracy": score["route_accuracy"], "completion": score["completion"],
                       "budget_minutes": score["budget_minutes"], "budget_only_gain": score["budget_only_gain"]})
        evidence.update({f"{method}_{seed}_{key}": array for key, array in raw.items()})
    per_fit = {(r["method"], r["seed"]): r for r in fitted}
    gains = [{"seed": seed,
              "test_gain": per_fit[("joint-cppo", seed)]["reward"] - per_fit[("standard-ppo", seed)]["reward"],
              "expected_gain": per_fit[("joint-cppo", seed)]["expected_reward"] - expected_default,
              "completion_gain": per_fit[("joint-cppo", seed)]["completion"] - per_fit[("standard-ppo", seed)]["completion"],
              "budget_only_gain": per_fit[("joint-cppo", seed)]["budget_only_gain"]}
             for seed, _ in data[1]]
    result = {
        "selected_candidate": chosen, "selection_receipt_sha256": digest(run / "selection.json"),
        "test_steps": int(test["category"].size),
        "theoretical": {"expected_default": expected_default, "expected_best": expected_best,
                        "expected_headroom": expected_best - expected_default, "optimum_on_test": optimum_score},
        "by_method": {method: {k: statistics([r[k] for r in fitted if r["method"] == method])
                               for k in ("reward", "expected_reward", "route_accuracy", "completion", "budget_minutes")}
                      for method in ("joint-cppo", "standard-ppo")},
        "paired": gains, "paired_test_gain": statistics([r["test_gain"] for r in gains]),
        "training_replay": {"verified_fits": len(diagnostics), "train_steps": len(diagnostics) * trial.v2.EPISODES * LENGTH,
                            "replayed_validation_steps": (len(diagnostics) + len(data[1])) * trial.VALIDATION_EPISODES * LENGTH},
    }
    pending = run / ".final-pending"
    pending.mkdir()
    write_csv(pending / "training_curves.csv", curves)
    write_csv(pending / "state_parameters.csv", parameter_rows)
    write_csv(pending / "seed_performance.csv", fitted)
    write_csv(pending / "exploration_diagnostics.csv", diagnostics)
    write_json(pending / "results.json", result)
    np.savez_compressed(pending / "test_actions.npz", **evidence)
    pending.rename(final)
    print(chosen, result["paired_test_gain"], "final test locked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(parser.parse_args().run, trial.v2.input_data())
