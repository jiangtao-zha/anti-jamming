"""Verify the instrumented runs, analyze episodes 900–1500, and score final checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as trial
from scripts import office_scheme_d_v6_diagnostics as diag
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays, statistics
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, write_csv
from scripts.chapter4 import baseline
from scripts.office_hybrid_optimum import optimum
from scripts.office_markov_dynamics import optimizer_steps


PHASE_START, PHASE_END, LATE_START = 900, 1500, 4000
TEST_ENDPOINTS = (3000, trial.EPISODES)


def load_checkpoints(folder, record, signals, labels, snapshots):
    method, seed = record["method"], record["seed"]
    agent = trial.make_agent(method, signals, labels, seed)
    require(baseline.fingerprint(agent) == record["initial_weight_sha256"], "Initialization changed")
    require([c["episode"] for c in record["checkpoints"]] == [*trial.KEY_EPISODES, trial.EPISODES],
            "Missing diagnostic or final checkpoints")
    for receipt in record["checkpoints"]:
        episode = receipt["episode"]
        path = folder / receipt["file"]
        require(digest(path) == receipt["file_sha256"], "Checkpoint byte hash changed")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for name in baseline.WEIGHT_MODULES:
            getattr(agent, name).load_state_dict(saved[name])
        require(baseline.fingerprint(agent) == receipt["model_sha256"], "Checkpoint model hash changed")
        require(receipt["includes_optimizer"] == (episode in TEST_ENDPOINTS), "Wrong checkpoint kind")
        if receipt["includes_optimizer"]:
            agent.optimizer.load_state_dict(saved["optimizer"])
            for i, group in enumerate(agent.optimizer.param_groups):
                lr = trial.v5.COMBO_PLAN.head_lr if method == trial.CPPO and i == len(agent.optimizer.param_groups) - 1 else trial.v2.LR
                require(group["lr"] == lr, "Checkpoint learning rate changed")
                for param in group["params"]:
                    require(torch.isfinite(param).all() and optimizer_steps(agent, param) == episode * 6,
                            "Invalid checkpoint parameter or Adam count")
        if episode == 3000 and record["archived_3000_sha256"] is not None:
            expected = trial.archived_receipt(method, record["path"])["final_weight_sha256"]
            require(receipt["model_sha256"] == expected == record["archived_3000_sha256"], "3000-episode archive differs")
        table = trial.policy_table(agent, signals, labels)
        slot, = np.flatnonzero(snapshots["episode"] == episode)
        for key, value in zip(("probabilities", "mean", "std"), table, strict=True):
            np.testing.assert_array_equal(snapshots[key][slot], value)


def verify_training(folder, record, track):
    raw = read_arrays(folder / "rollout.npz")
    method, seed, path = (record[k] for k in ("method", "seed", "path"))
    n_steps = trial.EPISODES * LENGTH
    require(all(len(values) == n_steps for values in raw.values()), "Training archive has wrong length")
    category, required, terminal = (track[key].ravel() for key in ("category", "required", "terminal"))
    if method == trial.CPPO:
        _, noise = trial.rollout_inputs((seed, path), n_steps)
        np.testing.assert_array_equal(raw["latent"], raw["normal_mean"] + raw["normal_std"] * noise.numpy())
        np.testing.assert_array_equal(raw["fraction"], squash_unit(torch.from_numpy(raw["latent"])).numpy())
    else:
        np.testing.assert_array_equal(raw["fraction"], env.DEFAULT_FRACTIONS[raw["desk"]])
    score = env.process(category, required, raw["desk"], raw["fraction"])
    for key, values in score._asdict().items():
        np.testing.assert_array_equal(values, raw[key])
    archive = read_arrays(folder / "updates.npz")
    np.testing.assert_array_equal(archive["columns"], trial.v5.UPDATE_COLUMNS)
    updates = archive["records"]
    step = trial.v2.INTERVAL
    metric = dict(zip(trial.v5.UPDATE_COLUMNS, updates.T, strict=True))
    require(updates.shape[0] == n_steps // step == record["ppo_updates"] and record["adam_updates"] == 36000,
            "Unexpected training budget")
    np.testing.assert_array_equal(metric["adam"], 3 * np.arange(1, len(updates) + 1))
    cuts = terminal[step-1::step]
    require(np.all(metric["bootstrap"][cuts] == 0) and np.any(metric["bootstrap"][~cuts] != 0),
            "Incorrect value bootstrap")
    require(np.isfinite(updates).all() and np.isfinite(raw["old_score"]).all() and
            metric["ratio_error"].max() < 1e-4 and metric["route_grad"].max() > 0 and
            np.all(metric["mean_kl"] >= 0), "Invalid rollout or optimization diagnostics")
    if method == trial.CPPO:
        require(metric["mean_grad"].max() > 0 and metric["scale_grad"].max() > 0, "Missing continuous gradients")
    if record["archived_3000_sha256"] is not None:
        prior = trial.archived_prefix(method, path)
        for name, expected in read_arrays(prior / "rollout.npz").items():
            np.testing.assert_array_equal(raw[name][:48000], expected)
        expected = read_arrays(prior / "updates.npz")["records"]
        np.testing.assert_array_equal(updates[:len(expected), :expected.shape[1]], expected)
    return raw, metric


def track_replay(run, config, originals):
    protocol = read_json(run / "protocol.json")
    require(protocol["source_hashes"] == {name: digest(Path(name)) for name in trial.SOURCES},
            "Training source changed")
    require(protocol["environment"] == config["environment"] and protocol["resources"] == env.specification()
            and protocol["locked_cppo"] == read_json(trial.V5_RUN / "protocol.json")["combo"]
            and protocol["v5_selection_sha256"] == digest(trial.V5_RUN / "selection.json"), "V5 settings differ")
    pairs = (*originals, *trial.ADDED_PAIRS)
    require(protocol["training"]["seed_pairs"] == [list(p) for p in pairs], "Seed pairs differ")
    directory = run / "tracks"
    require(protocol["track_hashes"] == {p.name: digest(p) for p in sorted(directory.glob("*.npz"))},
            "Trajectory archive changed")
    monitor = read_arrays(directory / "monitor.npz")
    track_data = {path: read_arrays(directory / f"train-{path}.npz") for _, path in pairs}
    for key, data in trial.bank(trial.MONITOR_SEED, trial.MONITOR_EPISODES).items():
        np.testing.assert_array_equal(monitor[key], data)
    for path, track in track_data.items():
        for key, data in trial.training_track(path).items():
            np.testing.assert_array_equal(track[key], data)
    return pairs, monitor, track_data


def build_curves(record, snapshots, raw, updates, track, monitor, theory):
    method, seed = record["method"], record["seed"]
    parts = diag.training_decomposition(raw, track, method)
    expected_episodes = np.arange(0, trial.EPISODES + 1, trial.EVAL_EVERY)
    np.testing.assert_array_equal(snapshots["episode"], expected_episodes)
    require(np.isfinite(snapshots["probabilities"]).all(), "Nonfinite policy probabilities")
    rows, state_rows = [], []
    for i, episode in enumerate(expected_episodes):
        policy = trial.PolicyTable(*(snapshots[key][i] for key in ("probabilities", "mean", "std")))
        score, states = diag.describe_policy(policy, monitor, theory)
        require(score["reward"] == snapshots["reward"][i], "Periodic deterministic reward did not replay")
        identity = {"method": method, "seed": seed, "episode": int(episode)}
        row = identity | {"deterministic_reward": score["reward"], "monitor_strategy_accuracy": score["route_accuracy"],
                          "monitor_fixed_parameter_reward": score["same_strategy_fixed_reward"],
                          "monitor_budget_only_gain": score["budget_only_gain"],
                          "monitor_minutes_mae_if_correct": score["minutes_mae_if_correct"],
                          "monitor_expected_regret_if_correct": score["expected_regret_if_correct"],
                          "monitor_expected_regret": score["uniform_expected_regret"],
                          "snapshot_latent_mean": float(policy.mean.mean()) if policy.mean.size else None,
                          "snapshot_exploration_variance": float(np.mean(policy.std**2)) if policy.std.size else None,
                          **diag.modeled_exploration(policy)}
        start, stop = (int(episode) - trial.EVAL_EVERY) * LENGTH, int(episode) * LENGTH
        sample = slice(start, stop)
        update = slice(start // trial.v2.INTERVAL, stop // trial.v2.INTERVAL)
        for key, values in parts.items():
            row[key] = float(values[sample].mean()) if episode else None
        row["sampled_reward"] = float(raw["reward"][sample].mean()) if episode else None
        for key in ("mean_kl", "mean_unclipped_grad", "grad_clip_rate", "route_grad", "mean_grad", "scale_grad"):
            value = float(updates[key][update].mean()) if episode else None
            row[key] = value if method == trial.CPPO or key not in ("mean_grad", "scale_grad") else None
        row["max_kl"] = float(updates["max_kl"][update].max()) if episode else None
        row["gradient_p95"] = float(np.quantile(updates["mean_unclipped_grad"][update], .95)) if episode else None
        row["training_variance"] = (float(np.mean(raw["normal_std"][sample]**2))
                                    if episode and method == trial.CPPO else None)
        row["sampled_budget_p10"] = float(np.quantile(raw["budget"][sample], .1)) if episode else None
        row["sampled_budget_p90"] = float(np.quantile(raw["budget"][sample], .9)) if episode else None
        rows.append(row)
        state_rows.extend(identity | state for state in states)
    return rows, state_rows


CHANGE_FIELDS = (
    "sampled_reward", "training_greedy_reward", "training_greedy_route_default_reward",
    "training_greedy_budget_only_gain", "training_discrete_exploration", "training_continuous_exploration",
    "training_sampled_route_accuracy", "training_greedy_route_accuracy", "deterministic_reward",
    "monitor_strategy_accuracy", "monitor_fixed_parameter_reward", "monitor_budget_only_gain",
    "monitor_expected_regret", "model_discrete_exploration", "model_continuous_exploration",
)


def phase_and_late(curves):
    phases, late, associations = [], [], []
    for method, seed in dict.fromkeys((r["method"], r["seed"]) for r in curves):
        rows = {r["episode"]: r for r in curves if (r["method"], r["seed"]) == (method, seed)}
        phase = [r for e, r in rows.items() if PHASE_START <= e <= PHASE_END]
        edge, last = rows[PHASE_START], rows[PHASE_END]
        low = min(phase, key=lambda r: r["deterministic_reward"])
        low_sampled = min(phase, key=lambda r: r["sampled_reward"])
        phases.append({"method": method, "seed": seed, **{f"delta_{f}": last[f] - edge[f] for f in CHANGE_FIELDS},
                       "start_deterministic": edge["deterministic_reward"], "end_deterministic": last["deterministic_reward"],
                       "start_sampled": edge["sampled_reward"], "end_sampled": last["sampled_reward"],
                       "phase_low_deterministic": low["deterministic_reward"], "phase_low_episode": low["episode"],
                       "phase_low_sampled": low_sampled["sampled_reward"], "phase_low_sampled_episode": low_sampled["episode"],
                       "phase_deterministic_drop": edge["deterministic_reward"] - low["deterministic_reward"],
                       "low_delta_fixed_strategy": low["monitor_fixed_parameter_reward"] - edge["monitor_fixed_parameter_reward"],
                       "low_delta_budget": low["monitor_budget_only_gain"] - edge["monitor_budget_only_gain"]})
        end = rows[trial.EPISODES]
        late.append({"method": method, "seed": seed,
                     "final_sampled_reward": end["sampled_reward"], "final_deterministic_reward": end["deterministic_reward"],
                     "late_sampled_drop": max(r["sampled_reward"] for e, r in rows.items() if e >= LATE_START) - end["sampled_reward"],
                     "late_deterministic_drop": max(r["deterministic_reward"] for e, r in rows.items() if e >= LATE_START)
                     - end["deterministic_reward"]})
        y = np.diff([r["deterministic_reward"] for r in phase])
        for name in ("mean_kl", "mean_unclipped_grad", "training_variance"):
            values = [r[name] for r in phase[1:]]
            corr = None
            if all(v is not None for v in values) and np.std(values) > 1e-12 and np.std(y) > 1e-12:
                corr = float(np.corrcoef(values, y)[0, 1])
            associations.append({"method": method, "seed": seed, "indicator": name, "windows": len(y),
                                 "pearson_with_deterministic_change": corr})
    return phases, late, associations


def stats_of(rows, metrics):
    return {name: statistics([r[name] for r in rows]) for name in metrics}


def analyze(run, data):
    config, originals, signals, labels, _, old_test = data
    output = run / "evaluation"
    require(not output.exists(), "Final evaluation already exists")
    pairs, monitor, tracks = track_replay(run, config, originals)
    receipts = read_json(run / "training_receipt.json")
    require([(r["method"], r["seed"], r["path"]) for r in receipts] ==
            [(method, seed, path) for method in trial.METHODS for seed, path in pairs], "Missing paired fits")
    theory = optimum()
    curves, states, endpoints = [], [], {}
    for record in receipts:
        method, seed, path = (record[k] for k in ("method", "seed", "path"))
        folder = trial.fit_dir(run, method, path)
        require(record == read_json(folder / "trial.json"), "Saved receipt differs")
        snapshots = read_arrays(folder / "monitor_snapshots.npz")
        load_checkpoints(folder, record, signals, labels, snapshots)
        raw, updates = verify_training(folder, record, tracks[path])
        windows, by_state = build_curves(record, snapshots, raw, updates, tracks[path], monitor, theory)
        curves.extend(windows)
        states.extend(by_state)
        for episode in TEST_ENDPOINTS:
            slot, = np.flatnonzero(snapshots["episode"] == episode)
            endpoints[(method, seed, episode)] = trial.PolicyTable(
                *(snapshots[key][slot] for key in ("probabilities", "mean", "std")))
    phase, late, associations = phase_and_late(curves)
    # The new independent test is materialized only after all training and trajectory verification.
    fresh = trial.bank(trial.FRESH_TEST_SEED, trial.FRESH_TEST_EPISODES)
    test_metrics, test_states = [], []
    test_summary, comparisons = {}, {}
    for split, track in (("original", old_test), ("fresh", fresh)):
        lo, hi = env.BUDGET_WINDOWS[CORRECT_DESK].T
        best_fraction = (np.array([t["optimum_minutes"] for t in theory]) - lo) / (hi - lo)
        category = track["category"]
        best = env.process(category, track["required"], CORRECT_DESK[category], best_fraction[category])
        test_summary[split] = {"count": int(category.size), "theory_reward": float(best.reward.mean()), "epochs": {}}
        comparisons[split] = {"paired": {}, "extension": {}}
        for episode in TEST_ENDPOINTS:
            current = []
            for method in trial.METHODS:
                for seed, _ in pairs:
                    policy = endpoints[(method, seed, episode)]
                    score, by_state = diag.describe_policy(policy, track, theory)
                    identity = {"test": split, "method": method, "seed": seed, "episode": episode}
                    current.append(identity | score)
                    test_states.extend(identity | row for row in by_state)
            test_metrics.extend(current)
            test_summary[split]["epochs"][str(episode)] = {
                method: stats_of([r for r in current if r["method"] == method],
                                 ("reward", "route_accuracy", "completion", "budget_only_gain", "uniform_expected_regret"))
                for method in trial.METHODS}
            lookup = {(r["method"], r["seed"]): r["reward"] for r in current}
            paired = {str(seed): lookup[(trial.CPPO, seed)] - lookup[(trial.STANDARD, seed)] for seed, _ in pairs}
            comparisons[split]["paired"][str(episode)] = {"by_seed": paired, **statistics(list(paired.values()))}
        lookup = {(r["method"], r["seed"], r["episode"]): r["reward"] for r in test_metrics if r["test"] == split}
        for method in trial.METHODS:
            change = {str(seed): lookup[(method, seed, 6000)] - lookup[(method, seed, 3000)] for seed, _ in pairs}
            comparisons[split]["extension"][method] = {"by_seed": change, **statistics(list(change.values()))}
    pending = run / ".evaluation-pending"
    pending.mkdir()
    for name, table in (("monitor_curves", curves), ("monitor_states", states), ("phase_900_1500", phase),
                        ("late_training", late), ("phase_indicator_association", associations),
                        ("test_metrics", test_metrics), ("test_state_parameters", test_states),
                        ("theoretical_optima", theory)):
        write_csv(pending / f"{name}.csv", table)
    np.savez_compressed(pending / "fresh_test.npz", **fresh)
    write_json(pending / "summary.json", {
        "training_receipt_sha256": digest(run / "training_receipt.json"), "fresh_test_sha256": digest(pending / "fresh_test.npz"),
        "checkpoint_count": sum(len(r["checkpoints"]) for r in receipts),
        "verified_training_steps": sum(r["steps"] for r in receipts),
        "exact_archived_3000_prefixes": sum(r["archived_3000_sha256"] is not None for r in receipts),
        "phase": {group: {method: stats_of([r for r in phase if r["method"] == method and r["seed"] in seeds],
                                          ("delta_sampled_reward", "delta_deterministic_reward",
                                           "delta_training_greedy_reward", "delta_training_discrete_exploration",
                                           "delta_training_continuous_exploration", "delta_monitor_fixed_parameter_reward",
                                           "delta_monitor_budget_only_gain", "phase_deterministic_drop"))
                          for method in trial.METHODS}
                  for group, seeds in (("all_five", {s for s, _ in pairs}), ("original_three", {s for s, _ in originals}))},
        "late": {method: stats_of([r for r in late if r["method"] == method],
                                 ("late_sampled_drop", "late_deterministic_drop", "final_deterministic_reward"))
                 for method in trial.METHODS},
        "test": test_summary, "comparisons": comparisons,
    })
    pending.rename(output)
    print(f"Verified {len(receipts)} paired fits and evaluated both fixed endpoints on both tests.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    trial.v5.v4.setup_torch()
    analyze(parser.parse_args().run, trial.v2.input_data())
