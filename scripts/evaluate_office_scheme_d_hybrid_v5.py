"""Verify the two-stage stability study and evaluate the validation-locked policy."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from scripts import evaluate_office_scheme_d_hybrid_v4 as previous
from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v5 as trial
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.analyze_office_scheme_d_hybrid_v2 import read_arrays, statistics
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, write_csv
from scripts.chapter4 import baseline
from scripts.office_hybrid_optimum import optimum
from scripts.office_markov_dynamics import optimizer_steps


CONTROLS = {trial.HEAD: "head-lr", trial.SPLIT: "split-clip", trial.STANDARD: trial.STANDARD}


def load_agent(folder, receipt, signals, labels):
    seed, arm = receipt["seed"], receipt["arm"]
    require(digest(folder / "checkpoint.pt") == receipt["checkpoint_sha256"], "Checkpoint fingerprint changed")
    if arm in CONTROLS:
        return trial.v4.checkpoint(folder, CONTROLS[arm], signals, labels, seed)
    plan = trial.Plan(**receipt["plan"])
    agent = trial.make_agent(plan, signals, labels, seed)
    require(baseline.fingerprint(agent) == receipt["initial_weight_sha256"], "Initial policy differs")
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    for name in baseline.WEIGHT_MODULES:
        getattr(agent, name).load_state_dict(state[name])
    agent.optimizer.load_state_dict(state["optimizer"])
    require(baseline.fingerprint(agent) == receipt["final_weight_sha256"], "Final policy differs")
    for i, group in enumerate(agent.optimizer.param_groups):
        lr = plan.head_lr if i == len(agent.optimizer.param_groups) - 1 else trial.v2.LR
        require(abs(group["lr"] - lr * plan.lr_end_factor) < 1e-12, "Recorded learning rate differs")
        for parameter in group["params"]:
            require(torch.isfinite(parameter).all() and optimizer_steps(agent, parameter) == 18000,
                    "Invalid optimizer state")
    return agent


def verify_training(folder, receipt, track, agent, signals, labels):
    arm, seed, path = (receipt[k] for k in ("arm", "seed", "path"))
    if arm in CONTROLS:
        raw, _ = previous.verify_fit(folder, agent, CONTROLS[arm], track, signals, labels, seed)
        return raw, None
    plan = trial.Plan(**receipt["plan"])
    raw = read_arrays(folder / "rollout.npz")
    category, required, terminal = (track[k].ravel() for k in ("category", "required", "terminal"))
    n_steps = len(category)
    require(len(raw["reward"]) == n_steps == trial.v2.EPISODES * LENGTH, "Wrong number of steps")
    noise = np.random.default_rng([seed, path, 41027, 2]).standard_normal(n_steps, dtype=np.float32)
    np.testing.assert_array_equal(raw["latent"], raw["normal_mean"] + raw["normal_std"] * noise)
    np.testing.assert_array_equal(raw["fraction"], squash_unit(torch.from_numpy(raw["latent"])).numpy())
    outcome = env.process(category, required, raw["desk"], raw["fraction"])
    for key, value in outcome._asdict().items():
        np.testing.assert_array_equal(raw[key], value)
    saved = read_arrays(folder / "updates.npz")
    np.testing.assert_array_equal(saved["columns"], trial.UPDATE_COLUMNS)
    records = dict(zip(trial.UPDATE_COLUMNS, saved["records"].T, strict=True))
    n_updates = n_steps // plan.rollout_steps
    require(len(records["adam"]) == n_updates == receipt["ppo_updates"] and receipt["adam_updates"] == 18000,
            "Incorrect PPO cadence")
    np.testing.assert_array_equal(records["adam"], (plan.rollout_steps // trial.v2.INTERVAL) *
                                  3 * np.arange(1, n_updates + 1))
    ends = terminal[plan.rollout_steps - 1::plan.rollout_steps]
    require(np.all(records["bootstrap"][ends] == 0), "Terminal rollout bootstrapped")
    if np.any(~ends):
        require(np.any(records["bootstrap"][~ends] != 0), "Nonterminal bootstrap missing")
    factor = np.array([trial.lr_factor(i, n_updates, plan.lr_end_factor) for i in range(n_updates)])
    np.testing.assert_array_equal(records["body_lr"], trial.v2.LR * factor)
    np.testing.assert_array_equal(records["head_lr"], plan.head_lr * factor)
    require(np.isfinite(saved["records"]).all() and records["ratio_error"].max() < 1e-4,
            "Rollout action likelihood replay failed")
    require(all(records[k].max() > 0 for k in ("route_grad", "mean_grad", "scale_grad")), "Missing action gradient")
    require(np.all(records["mean_kl"] >= 0) and np.all(records["max_kl"] >= records["mean_kl"] - 1e-9)
            and np.all((records["grad_clip_rate"] >= 0) & (records["grad_clip_rate"] <= 1))
            and np.all(records["mean_unclipped_grad"] >= 0), "Invalid KL or norm diagnostics")
    return raw, {
        "arm": arm, "seed": seed, "ppo_updates": n_updates, "adam_updates": int(records["adam"][-1]),
        "nonterminal_bootstraps": int((~ends).sum()), "maximum_ratio_error": float(records["ratio_error"].max()),
        "mean_kl": float(records["mean_kl"].mean()), "largest_minibatch_kl": float(records["max_kl"].max()),
        "clipped_gradient_fraction": float(records["grad_clip_rate"].mean()),
        "mean_preclip_gradient_norm": float(records["mean_unclipped_grad"].mean()),
        "final_body_lr": float(records["body_lr"][-1]), "final_head_lr": float(records["head_lr"][-1]),
    }


def validate_protocol(run, config, pairs):
    protocol, selection, gate = (read_json(run / name) for name in
                                 ("protocol.json", "selection.json", "combination_gate.json"))
    require(protocol["source_hashes"] == {name: digest(Path(name)) for name in trial.SOURCES}, "Trainer changed")
    require(protocol["environment"] == config["environment"] and protocol["resources"] == env.specification()
            and protocol["v4_selection_sha256"] == digest(trial.V4_RUN / "selection.json"), "Inputs changed")
    path = run / "validation_track.npz"
    require(protocol["validation_sha256"] == digest(path), "Validation archive changed")
    validation = trial.validation_track()
    copied = read_arrays(path)
    for key, values in validation.items():
        np.testing.assert_array_equal(values, copied[key])
    rows = selection["validation_rows"]
    arms = (*CONTROLS, trial.COMBO, *trial.CHANGES)
    require([(r["arm"], r["seed"], r["path"]) for r in rows] ==
            [(arm, seed, path) for arm in arms for seed, path in pairs], "Missing trial")
    require(rows[:9] == read_json(run / "archived_controls.json"), "Archived control records changed")
    require(trial.combination_gate(rows[:12]) == gate and selection["reference_arm"] == gate["reference"],
            "Combination gate did not replay")
    base = trial.COMBO_PLAN if gate["passed"] else trial.HEAD_PLAN
    plans = {trial.COMBO: trial.COMBO_PLAN} | {key: replace(base, **change) for key, change in trial.CHANGES.items()}
    require(all(r["plan"] == asdict(plans[r["arm"]]) for r in rows[9:]), "An intervention changed extra settings")
    chosen, metrics = trial.lock_final(gate["reference"], rows)
    require(chosen == selection["selected_arm"] and metrics == selection["metrics"], "Final lock did not replay")
    return validation, rows, gate, chosen


def summarize_stability(metrics, late, reference):
    lookup = {(r["arm"], r["seed"]): r for r in metrics}
    drops = {(r["arm"], r["seed"]): r["late_reward_drop"] for r in late}
    result = []
    for row in metrics:
        arm, seed = row["arm"], row["seed"]
        base = lookup[(reference, seed)]
        result.append({"arm": arm, "seed": seed, "validation_reward": row["reward"],
                       "reward_gain_vs_reference": row["reward"] - base["reward"],
                       "budget_only_gain": row["budget_only_gain"], "strategy_accuracy": row["route_accuracy"],
                       "late_reward_drop": drops[(arm, seed)],
                       "late_drop_change_vs_reference": drops[(arm, seed)] - drops[(reference, seed)]})
    return result


def analyze(run, data):
    config, pairs, signals, labels, tracks, test = data
    target = run / "evaluation"
    require(not target.exists(), "The final test was already evaluated")
    validation, records, gate, selected = validate_protocol(run, config, pairs)
    theoretical = optimum()
    curves, late, val_metrics, val_states, diagnostics, agents = [], [], [], [], [], {}
    for receipt in records:
        arm, seed, path = (receipt[key] for key in ("arm", "seed", "path"))
        folder = trial.folder_for(run, arm, path)
        agent = load_agent(folder, receipt, signals, labels)
        scores, actions = trial.v2.evaluate(agent, signals, labels, validation)
        require(scores == receipt["validation"], "Validation reward changed on checkpoint reload")
        if arm not in CONTROLS:
            require(receipt == read_json(folder / "trial.json"), "Trial record changed")
            archived = read_arrays(folder / "validation_actions.npz")
            for key, values in actions.items():
                np.testing.assert_array_equal(archived[key], values)
        raw, proof = verify_training(folder, receipt, tracks[path], agent, signals, labels)
        windows, decline = previous.training_windows(arm, seed, raw)
        metrics, states = previous.state_and_score(arm, seed, scores, actions, theoretical)
        curves.extend(windows)
        late.append(decline)
        val_metrics.append(metrics)
        val_states.extend(states)
        if proof is not None:
            diagnostics.append(proof)
        if arm in (selected, trial.STANDARD):
            agents[(arm, seed)] = agent
    # The independent selection and checkpoint replay are complete before computing original-test scores.
    test_metrics, test_states, recorded = [], [], {}
    for (arm, seed), agent in agents.items():
        scores, actions = trial.v2.evaluate(agent, signals, labels, test)
        results, states = previous.state_and_score(arm, seed, scores, actions, theoretical)
        test_metrics.append(results)
        test_states.extend(states)
        recorded.update({f"{arm}_{seed}_{name}": values for name, values in actions.items()})
    low, high = env.BUDGET_WINDOWS[CORRECT_DESK].T
    fraction = (np.array([r["optimum_minutes"] for r in theoretical]) - low) / (high - low)
    category = test["category"]
    best_test = env.process(category, test["required"], CORRECT_DESK[category], fraction[category])
    values = {(r["arm"], r["seed"]): r["reward"] for r in test_metrics}
    paired = {str(seed): values[(selected, seed)] - values[(trial.STANDARD, seed)] for seed, _ in pairs}
    pending = run / ".evaluation-pending"
    pending.mkdir()
    for name, table in (
        ("training_curves", curves), ("late_training", late), ("validation_metrics", val_metrics),
        ("validation_state_parameters", val_states), ("optimizer_diagnostics", diagnostics),
        ("stability_by_seed", summarize_stability(val_metrics, late, gate["reference"])),
        ("test_metrics", test_metrics), ("test_state_parameters", test_states),
    ):
        write_csv(pending / f"{name}.csv", table)
    np.savez_compressed(pending / "test_actions.npz", **recorded)
    write_json(pending / "summary.json", {
        "stage_1": gate, "locked_arm": selected, "selection_sha256": digest(run / "selection.json"),
        "validation": previous.aggregate(val_metrics), "test": previous.aggregate(test_metrics),
        "late_training_drop": {arm: statistics([r["late_reward_drop"] for r in late if r["arm"] == arm])
                               for arm in dict.fromkeys(r["arm"] for r in late)},
        "selected_minus_standard": {"by_seed": paired, **statistics(list(paired.values()))},
        "test_seed": config["holdout"]["seed"], "test_steps": int(category.size),
        "theory": {"default_expected": float(np.mean([r["default_reward"] for r in theoretical])),
                   "best_expected": float(np.mean([r["optimum_reward"] for r in theoretical])),
                   "realized_on_test": float(best_test.reward.mean())},
        "verified_checkpoint_count": len(records), "training_steps_replayed": len(records) * trial.v2.EPISODES * LENGTH,
    })
    pending.rename(target)
    print(f"Selected {selected}. Final test paired gain: {statistics(list(paired.values()))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    trial.v4.setup_torch()
    analyze(parser.parse_args().run, trial.v2.input_data())
