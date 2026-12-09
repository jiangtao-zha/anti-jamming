"""Verify the paired ablations and score the validation-locked arm on the original test."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v4 as trial
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays, statistics
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS, write_csv
from scripts.office_hybrid_optimum import expected_reward, optimum
from scripts.office_markov_dynamics import optimizer_steps


METRICS = ("reward", "route_accuracy", "completion", "budget_only_gain",
           "correct_only_gain", "minutes_mae_to_optimum", "expected_budget_regret", "expected_reward")


def verify_fit(folder, agent, arm, train, signals, labels, seed):
    joint = arm != trial.STANDARD
    raw = read_arrays(folder / "rollout.npz")
    cases, required, terminal = (train[key].ravel() for key in ("category", "required", "terminal"))
    for i, group in enumerate(agent.optimizer.param_groups):
        lr = trial.HEAD_LR if arm == "head-lr" and i == len(agent.optimizer.param_groups) - 1 else trial.v2.LR
        require(group["lr"] == lr, "Wrong optimizer learning rate")
        for parameter in group["params"]:
            require(optimizer_steps(agent, parameter) == 18000 and torch.isfinite(parameter).all(),
                    "Invalid fitted parameter or update count")
    count = trial.v2.EPISODES * LENGTH
    require(len(raw["reward"]) == count, "Invalid training trajectory length")
    fraction = (squash_unit(torch.from_numpy(raw["latent"])).numpy() if joint
                else env.DEFAULT_FRACTIONS[raw["desk"]])
    np.testing.assert_array_equal(fraction, raw["fraction"])
    outcome = env.process(cases, required, raw["desk"], raw["fraction"])
    for key, array in outcome._asdict().items():
        np.testing.assert_array_equal(array, raw[key])
    logs = read_arrays(folder / "updates.npz")["records"]
    require(logs.shape == (6000, 6) and np.isfinite(logs).all() and logs[:, 0].max() < 1e-4,
            "PPO likelihood or update log is invalid")
    np.testing.assert_array_equal(logs[:, 4], 3 * np.arange(1, 6001))
    done = terminal[trial.v2.INTERVAL - 1::trial.v2.INTERVAL]
    require(np.all(logs[done, 5] == 0) and np.any(logs[~done, 5] != 0), "Incorrect terminal bootstrap")
    proof = {"arm": arm, "seed": seed, "ppo_updates": len(logs), "adam_updates": int(logs[-1, 4]),
             "max_ratio_error": float(logs[:, 0].max()), "std_first_100": None, "std_last_100": None,
             "bn_batches": None, "bn_affine_changed": None}
    if joint:
        require(np.all(logs[:, 1:4].max(axis=0) > 0), "An action head lacked gradients")
        model = agent.feature_extractor.state_dict()
        counters = {v.item() for key, v in model.items() if key.endswith("num_batches_tracked")}
        expected_counter = 0 if arm == "freeze-bn" else 24000
        require(counters == {expected_counter}, "Unexpected CNN normalization updates")
        proof["bn_batches"] = expected_counter
        if arm == "freeze-bn":
            initial = trial.v2.make_agent("joint-cppo", signals, labels, seed).feature_extractor
            for key, old in initial.state_dict().items():
                if key.endswith(("running_var", "running_mean", "num_batches_tracked")):
                    torch.testing.assert_close(model[key], old, rtol=0, atol=0)
            changed = any(not torch.equal(layer.weight, first.weight) for layer, first in
                          zip(agent.feature_extractor.conv, initial.conv, strict=True)
                          if isinstance(layer, torch.nn.BatchNorm1d))
            require(changed, "Frozen BN experiment also froze affine weights")
            proof["bn_affine_changed"] = changed
    if arm in trial.ARMS:
        scale = read_arrays(folder / "exploration.npz")["sampled_std"]
        factors = (np.repeat([trial.scale_factor(step) for step in range(0, count, trial.v2.INTERVAL)],
                             trial.v2.INTERVAL) if arm == "decay-std" else 1.0)
        require(scale.shape == (count,) and np.isfinite(scale).all() and
                np.all((scale >= np.exp(-3.0) * factors - 1e-6) & (scale <= np.exp(.5) * factors + 1e-6)),
                "Recorded Gaussian scales violate the arm configuration")
        proof["std_first_100"] = float(scale[:100 * LENGTH].mean())
        proof["std_last_100"] = float(scale[-100 * LENGTH:].mean())
    return raw, proof


def training_windows(arm, seed, raw):
    windows = []
    for end in range(100, trial.v2.EPISODES + 1, 100):
        block = slice((end - 100) * LENGTH, end * LENGTH)
        windows.append({"arm": arm, "seed": seed, "episode": end, "reward": float(raw["reward"][block].mean()),
                        "route_accuracy": float(raw["routed"][block].mean()),
                        "completion": float(raw["complete"][block].mean())})
    finish = windows[-1]
    peak = max((row for row in windows if row["episode"] >= 2000), key=lambda row: row["reward"])
    return windows, {"arm": arm, "seed": seed, "first_100_reward": windows[0]["reward"],
                     "final_100_reward": finish["reward"], "late_peak_reward": peak["reward"],
                     "late_peak_episode": peak["episode"], "late_reward_drop": peak["reward"] - finish["reward"]}


def state_and_score(arm, seed, score, actions, theoretical):
    policy = score["by_category_policy"]
    states = []
    for i, name in enumerate(TICKETS):
        desk = policy["desk"][i]
        lo, hi = env.BUDGET_WINDOWS[desk]
        minutes = float(lo + (hi - lo) * policy["fraction"][i])
        expected = float(expected_reward(i, desk, minutes))
        correct = desk == CORRECT_DESK[i]
        optimum_minutes = theoretical[i]["optimum_minutes"]
        states.append({
            "arm": arm, "seed": seed, "category": name, "chosen_department": DESKS[desk],
            "correct_department": DESKS[CORRECT_DESK[i]], "correct": bool(correct), "minutes": minutes,
            "default_for_choice": float(env.DEFAULT_MINUTES[desk]), "optimum_minutes": optimum_minutes,
            "minutes_error_on_correct_choice": minutes - optimum_minutes if correct else None,
            "expected_reward": expected, "theoretical_expected_reward": theoretical[i]["optimum_reward"],
            "expected_budget_regret_on_correct_choice": theoretical[i]["optimum_reward"] - expected if correct else None,
            "latent_std": None if policy["latent_scale"] is None else policy["latent_scale"][i],
            "observed_reward": score["by_ticket"][name]["reward"],
        })
    valid = [row for row in states if row["correct"]]
    default_delta = actions["reward"] - actions["same_route_fixed_reward"]
    routed = actions["routed"]
    overview = {"arm": arm, "seed": seed, **{k: score[k] for k in METRICS[:4]},
                "same_route_fixed_reward": score["same_route_fixed_reward"],
                "correct_only_gain": float(default_delta[routed].mean()) if routed.any() else None,
                "minutes_mae_to_optimum": float(np.mean([abs(r["minutes_error_on_correct_choice"]) for r in valid]))
                if valid else None,
                "expected_budget_regret": float(np.mean([r["expected_budget_regret_on_correct_choice"] for r in valid]))
                if valid else None,
                "expected_reward": float(np.mean([r["expected_reward"] for r in states])),
                "correct_state_count": len(valid)}
    return overview, states


def aggregate(rows):
    result = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        block = [r for r in rows if r["arm"] == arm]
        metrics = {}
        for key in METRICS:
            values = [r[key] for r in block if r[key] is not None]
            metrics[key] = statistics(values) if len(values) > 1 else ({"mean": values[0]} if values else {})
        result[arm] = metrics
    return result


def verify_validation(run, data, theoretical):
    config, pairs, signals, labels, tracks, _ = data
    protocol, lock = (read_json(run / file) for file in ("protocol.json", "selection.json"))
    require(protocol["source_hashes"] == {name: digest(Path(name)) for name in trial.SOURCES}, "Trainer changed")
    require(protocol["v2_config_sha256"] == digest(trial.V2_RUN / "config.json")
            and protocol["environment"] == config["environment"]
            and protocol["resources"] == env.specification(), "Environment or baseline differs")
    validation = trial.validation_track()
    path = run / "validation_track.npz"
    require(digest(path) == protocol["validation_sha256"], "Validation track changed")
    saved = read_arrays(path)
    for key, array in validation.items():
        np.testing.assert_array_equal(saved[key], array)
    records = lock["validation_rows"]
    arm_order = (trial.BASELINE, trial.STANDARD, *trial.ARMS)
    require([(r["arm"], r["seed"], r["path"]) for r in records] ==
            [(arm, seed, path) for arm in arm_order for seed, path in pairs], "Missing or reordered trials")
    chosen, gains = trial.selection(records)
    require(chosen == lock["selected_arm"] and gains == lock["contrasts"], "Qualification does not replay")
    require(records[:6] == read_json(run / "control_validation.json"), "Baseline validation records changed")
    metrics, states, curves, late, proofs = [], [], [], [], []
    for row in records:
        arm, seed, path = (row[key] for key in ("arm", "seed", "path"))
        folder = trial.folder_for(run, arm, path)
        require(digest(folder / "checkpoint.pt") == row["checkpoint_sha256"], "Checkpoint byte hash changed")
        agent = trial.checkpoint(folder, arm, signals, labels, seed)
        score, prediction = trial.evaluate_checkpoint(agent, arm, signals, labels, validation)
        require(score == row["validation"], "Validation scores did not replay")
        if arm in trial.ARMS:
            require(row == read_json(folder / "trial.json"), "Validation trial record changed")
            stored = read_arrays(folder / "heldout.npz")
            for key, array in prediction.items():
                np.testing.assert_array_equal(stored[key], array)
        total, state_rows = state_and_score(arm, seed, score, prediction, theoretical)
        metrics.append(total)
        states.extend(state_rows)
        raw, evidence = verify_fit(folder, agent, arm, tracks[path], signals, labels, seed)
        proofs.append(evidence)
        windows, decline = training_windows(arm, seed, raw)
        curves.extend(windows)
        late.append(decline)
    return chosen, metrics, states, curves, late, proofs


def paired_validation(rows, late):
    original = {r["seed"]: r for r in rows if r["arm"] == trial.BASELINE}
    decay = {(r["arm"], r["seed"]): r["late_reward_drop"] for r in late}
    diffs = []
    for row in rows:
        arm, seed = row["arm"], row["seed"]
        if arm in trial.ARMS:
            base = original[seed]
            diffs.append({"arm": arm, "seed": seed, "reward_gain_vs_v2": row["reward"] - base["reward"],
                          "route_gain_vs_v2": row["route_accuracy"] - base["route_accuracy"],
                          "parameter_gain_vs_v2": row["budget_only_gain"] - base["budget_only_gain"],
                          "late_drop_change_vs_v2": decay[(arm, seed)] - decay[(trial.BASELINE, seed)]})
    return diffs


def analyze(run, data):
    pending, final = run / ".evaluation-pending", run / "evaluation"
    require(not final.exists(), "The final test was already evaluated")
    theory = optimum()
    chosen, metrics, states, curves, late, proofs = verify_validation(run, data, theory)
    config, pairs, signals, labels, _, test = data
    test_rows, test_states, actions = [], [], {}
    for arm in (chosen, trial.BASELINE, trial.STANDARD):
        for seed, path in pairs:
            folder = trial.folder_for(run, arm, path)
            agent = trial.checkpoint(folder, arm, signals, labels, seed)
            score, evidence = trial.evaluate_checkpoint(agent, arm, signals, labels, test)
            if arm in (trial.BASELINE, trial.STANDARD):
                require(score == read_json(folder / "summary.json")["heldout"], "Original fixed test differs")
            row, by_state = state_and_score(arm, seed, score, evidence, theory)
            test_rows.append(row)
            test_states.extend(by_state)
            actions.update({f"{arm}_{seed}_{key}": value for key, value in evidence.items()})
    low, high = env.BUDGET_WINDOWS[CORRECT_DESK].T
    fraction = (np.array([r["optimum_minutes"] for r in theory]) - low) / (high - low)
    category, required = test["category"], test["required"]
    theoretical_result = env.process(category, required, CORRECT_DESK[category], fraction[category])
    test_summary = aggregate(test_rows)
    lookup = {(r["arm"], r["seed"]): r for r in test_rows}
    gains = {arm: {str(seed): lookup[(chosen, seed)]["reward"] - lookup[(arm, seed)]["reward"] for seed, _ in pairs}
             for arm in (trial.BASELINE, trial.STANDARD)}
    pending.mkdir()
    for name, rows in (
        ("validation_metrics", metrics), ("validation_state_parameters", states), ("training_curves", curves),
        ("late_training", late), ("training_verification", proofs), ("paired_validation", paired_validation(metrics, late)),
        ("test_metrics", test_rows), ("test_state_parameters", test_states),
    ):
        write_csv(pending / f"{name}.csv", rows)
    np.savez_compressed(pending / "test_actions.npz", **actions)
    write_json(pending / "summary.json", {
        "locked_arm": chosen, "selection_sha256": digest(run / "selection.json"),
        "test_seed": config["holdout"]["seed"], "test_steps": int(category.size),
        "validation": aggregate(metrics), "test": test_summary,
        "test_selected_minus_controls": {arm: {"by_seed": values, **statistics(list(values.values()))}
                                         for arm, values in gains.items()},
        "theory": {"default_expected": float(np.mean([r["default_reward"] for r in theory])),
                   "best_expected": float(np.mean([r["optimum_reward"] for r in theory])),
                   "realized_on_test": float(theoretical_result.reward.mean())},
        "verified_training_steps": len(proofs) * trial.v2.EPISODES * LENGTH,
        "reused_controls": 6, "new_fits": len(proofs) - 6,
    })
    pending.rename(final)
    print(f"Validation locked {chosen}. Original fixed test scored.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    trial.setup_torch()
    analyze(parser.parse_args().run, trial.v2.input_data())
