"""Recompute Scheme C outputs from the saved test banks and frozen checkpoints."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK
from scripts.chapter4 import baseline, observation_objective as objective, run, scheme_c as study, supplement
from scripts.office_markov_dynamics import track_fields


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify_masks(masks):
    for mask, case in zip(masks, study.SCENARIOS, strict=True):
        require(np.isclose(mask.mean(), case.rate, rtol=0, atol=1e-14), f"Wrong quota at {case.key}")
        if case.block:
            for row in mask:
                edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
                require(np.all(edges[1::2] - edges[::2] == case.block), f"Wrong block length at {case.key}")


def verify_selection(root, seed, agent, prototypes, arrays):
    cats = arrays[f"{seed}_validation_category"]
    masks = arrays[f"{seed}_validation_mask"]
    validation = run.missing_examples(prototypes[cats], masks, study.WINDOW)
    results = []
    for observation, variant in (("shared", study.VARIANTS[0]),
                                 *((item, study.VARIANTS[1]) for item in study.OBSERVATIONS)):
        directory = root / f"seed-{seed}" / observation
        logs = supplement.read_csv(directory / "training.csv")
        model, epoch = objective.frozen_gru(directory / f"{variant.key}.pt", variant)
        scored = min(logs, key=lambda row: float(row["validation_loss"]))
        require(epoch == int(scored["epoch"]) and all(int(r["selected_epoch"]) == epoch for r in logs),
                "Selected epoch did not minimize its validation objective")
        decision_loss = objective.classification_loss(agent.actor, cats.astype(np.int64), masks,
                                                       hide_category=observation == "complete")
        error, classification = objective.score_validation(model, validation, decision_loss, 256)
        np.testing.assert_allclose(error, float(scored["validation_mse"]), rtol=0, atol=2e-7)
        if observation != "shared":
            np.testing.assert_allclose(classification, float(scored["validation_task_loss"]), rtol=0, atol=2e-7)
        results.append({"observation": observation, "epoch": epoch, "validation_feature_mse": error,
                        "checkpoint_sha256": objective.file_sha(directory / f"{variant.key}.pt")})
    return results


def verify_metrics(raw, test, masks, rows):
    true_desk = CORRECT_DESK[test]
    switch = track_fields(test)["switched"]
    for i, observation in enumerate(study.OBSERVATIONS):
        for j, (scenario, mask) in enumerate(zip(study.SCENARIOS, masks, strict=True)):
            choices = raw["choice"][i, j]
            hits = choices == true_desk
            for name in raw:
                values = raw[name][i, j]
                require(np.isfinite(values).all(), "Nonfinite per-step evidence")
                expected = np.broadcast_to(values[0, ~mask], values[:, ~mask].shape)
                np.testing.assert_array_equal(values[:, ~mask], expected)
            for k, method in enumerate(study.METHODS):
                row = rows[observation, scenario.key, method]
                observed = hits[k]
                checks = {"reward": observed.mean(), "missing_reward": observed[mask].mean() if mask.any() else None,
                          "missing_switch_reward": observed[mask & switch].mean() if (mask & switch).any() else None,
                          "missing_mse": raw["mse"][i, j, k][mask].mean() if mask.any() else None}
                require(int(row["missing_steps"]) == int(mask.sum()), "Incorrect outage denominator")
                require(int(row["missing_switch_steps"]) == int((mask & switch).sum()), "Incorrect switch denominator")
                for name, value in checks.items():
                    if value is None:
                        require(row[name] == "", f"Undefined {name} must be empty")
                    else:
                        np.testing.assert_allclose(value, float(row[name]), rtol=0, atol=2e-7)


def switch_after_visible_step(raw, categories, masks):
    changes = categories[:, 1:] != categories[:, :-1]
    eligible = masks[:, :, 1:] & ~masks[:, :, :-1] & changes
    previous_desk = CORRECT_DESK[categories[:, :-1]]
    result = {}
    for i, observation in enumerate(study.OBSERVATIONS):
        result[observation] = {
            method: int(((raw["choice"][i, :, j, :, 1:] == previous_desk) & eligible).sum())
            for j, method in enumerate(study.METHODS)
        }
    return {"eligible_switch_events": int(eligible.sum()), "previous_category_correct_desk_counts": result}


def verify(root):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = study.read_json(root / "config.json")
    profile = study.PROFILES[config["profile"]]
    _, hashes, holdout, keep, parent_training = study.archive_inputs()
    require(hashes == config["baseline_files_sha256"], "Incorrect baseline hash inventory")
    expected, _ = study.dataset(profile, holdout, keep, parent_training)
    with np.load(root / "trajectories_and_masks.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    require(arrays.keys() == expected.keys(), "Unexpected split inventory")
    for name, value in arrays.items():
        np.testing.assert_array_equal(value, expected[name])
        if name.endswith("_mask"):
            verify_masks(value)
    seen = parent_training | {row.tobytes() for row in holdout}
    for name, paths in arrays.items():
        if name.endswith("_category") and name != "test_category":
            keys = {row.tobytes() for row in paths}
            require(len(keys) == len(paths) and keys.isdisjoint(seen), "Fitting tracks overlap another split")
            seen.update(keys)
    require({row.tobytes() for row in arrays["test_category"]}.isdisjoint(parent_training),
            "Test track overlaps frozen CPPO training")
    categories = np.tile(arrays["test_category"], (study.TEST_REPEATS, 1))
    masks = arrays["test_mask"]
    predictions, _ = study.analytic_evidence(categories, masks)
    with np.load(root / "analytic_posteriors.npz", allow_pickle=False) as archived:
        for scenario, q in zip(study.SCENARIOS, predictions, strict=True):
            np.testing.assert_allclose(q, archived[scenario.key], rtol=0, atol=1e-13)
            np.testing.assert_allclose(q.sum(axis=1), np.ones(len(q)), rtol=0, atol=1e-13)
    all_rows = supplement.read_csv(root / "metrics_by_seed.csv")
    official = study.read_json(root / "audit.json")["frozen"]
    seeds = []
    for pair, audit in zip(profile.pairs, official, strict=True):
        seed = run.SEEDS[pair]
        agent, prototypes, reference, frozen = study.frozen_policy(pair, holdout)
        require(audit == {**frozen, "frozen_state_unchanged": True}, "Frozen CPPO audit differs")
        models = study.load_compensators(root, seed)
        reloaded, _ = study.evaluate_pair(agent, prototypes, reference, categories, masks, predictions, models, seed)
        with np.load(root / f"seed-{seed}" / "test_steps.npz", allow_pickle=False) as archived:
            raw = dict(archived)
        np.testing.assert_array_equal(raw["choice"], reloaded["choice"])
        for field in ("p_correct", "mse"):
            np.testing.assert_allclose(raw[field], reloaded[field], rtol=0, atol=2e-7)
        rows = {(r["observation"], r["scenario"], r["method"]): r for r in all_rows if int(r["seed"]) == seed}
        require(len(rows) == len(study.OBSERVATIONS) * len(study.SCENARIOS) * len(study.METHODS),
                "Incomplete per-seed metrics")
        verify_metrics(raw, categories, masks, rows)
        selection = verify_selection(root, seed, agent, prototypes, arrays)
        seeds.append({"seed": seed, "test_score_entries": int(raw["choice"].size), "checkpoint_selection": selection,
                      "switch_after_visible_step": switch_after_visible_step(raw, categories, masks)})
    return {"passed": True, "test_episodes": len(arrays["test_category"]),
            "test_repeats": study.TEST_REPEATS, "verified_seeds": seeds, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = verify(args.run_dir)
    if args.report:
        run.write_json(args.report, result)
    print(f"PASS: {len(result['verified_seeds'])} seeds, {result['test_episodes']} holdout episodes, "
          f"{result['test_repeats']} matched mask schedules, {result['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
