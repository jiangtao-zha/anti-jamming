"""Verify the retained fixed office-ticket holdout and score tables from their source inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS
from scripts.chapter4 import baseline, gru_adaptation as study, gru_adaptation_metrics as metrics
from scripts.chapter4 import observation_objective as reference, run, supplement


VERIFIER_SOURCE = "scripts/chapter4/verify_gru_adaptation.py"
PROBABILITY_SUM_ATOL = 2e-7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_raw(raw, categories, archived):
    """Check sample identity, temporal metadata, masks, and score identities from fixed data."""
    np.testing.assert_array_equal(raw["categories"], categories)
    np.testing.assert_array_equal(raw["correct_desk"], CORRECT_DESK[categories])
    np.testing.assert_array_equal(raw["missing"], archived)
    np.testing.assert_array_equal(raw["arm_ids"], study.ARMS)
    np.testing.assert_array_equal(raw["scenario_ids"], [scenario.key for scenario in run.SCENARIOS])
    np.testing.assert_array_equal(raw["method_ids"], study.ALL_METHODS)
    np.testing.assert_array_equal(raw["transition"][:, 0], study.FIRST)
    np.testing.assert_array_equal(raw["transition"][:, 1:],
                                  np.where(categories[:, 1:] != categories[:, :-1], study.SWITCH, study.STAY))
    arm_count, scenario_count, method_count = len(study.ARMS), len(run.SCENARIOS), len(study.ALL_METHODS)
    expected_shape = (arm_count, scenario_count, method_count, *categories.shape)
    require(raw["probabilities"].shape == (*expected_shape, len(DESKS)), "Probability coverage mismatch")
    require(raw["probabilities"].dtype == np.float32, "Expected original single-precision probabilities")
    for name in ("choice", "p_correct", "p_wrong", "feature_mse"):
        require(raw[name].shape == expected_shape, f"Step coverage mismatch for {name}")
    require(raw["missing"].dtype == np.bool_, "Expected Boolean outage masks")
    require(raw["observed_category"].shape == (arm_count, *archived.shape), "Category-code coverage mismatch")
    require(np.isfinite(raw["probabilities"]).all(), "A test probability is nonfinite")
    require((raw["probabilities"] >= 0).all() and (raw["probabilities"] <= 1).all(), "Invalid probabilities")
    require(np.isfinite(raw["feature_mse"]).all() and (raw["feature_mse"] >= 0).all(), "Invalid feature error")
    # Sum the retained Float32 components without adding Float32 reduction error.
    totals = raw["probabilities"].sum(axis=-1, dtype=np.float64)
    np.testing.assert_allclose(totals, 1, rtol=0, atol=PROBABILITY_SUM_ATOL)
    np.testing.assert_array_equal(raw["choice"], raw["probabilities"].argmax(axis=-1))
    correct = np.broadcast_to(raw["correct_desk"], expected_shape)[..., None]
    np.testing.assert_array_equal(raw["p_correct"],
                                  np.take_along_axis(raw["probabilities"], correct, axis=-1)[..., 0])
    wrong = raw["probabilities"].copy()
    np.put_along_axis(wrong, correct, -np.inf, axis=-1)
    np.testing.assert_array_equal(raw["p_wrong"], wrong.max(axis=-1))
    reference_probs = raw["probabilities"][0, 0, 0]
    expected_nonzero = 0
    for i, (scenario, missing) in enumerate(zip(run.SCENARIOS, archived, strict=True)):
        require(int(missing.sum()) == round(scenario.rate * categories.size), f"Wrong quota: {scenario.key}")
        if scenario.mode == "burst":
            changes = np.diff(np.pad(missing.astype(np.int8), ((0, 0), (1, 1))), axis=1)
            begins, starts = np.nonzero(changes == 1)
            ends, stops = np.nonzero(changes == -1)
            np.testing.assert_array_equal(begins, ends)
            np.testing.assert_array_equal(stops - starts, scenario.block)
        expected_nonzero += int(missing.sum())
        np.testing.assert_array_equal(raw["observed_category"][0, i], categories)
        np.testing.assert_array_equal(raw["observed_category"][1, i], np.where(missing, -1, categories))
        latest = np.full(categories.shape[0], -1, dtype=int)
        for t in range(categories.shape[1]):
            latest[~missing[:, t]] = t
            has_history = latest >= 0
            age = np.where(has_history, t - latest, categories.shape[1] + 1)
            expected_recent = np.where(has_history, categories[np.arange(len(latest)), latest.clip(min=0)], -1)
            anchor = np.where(missing[:, t] & (age <= study.WINDOW), latest, -1)
            expected_map = np.where(missing[:, t], 0.2 + 0.8 * np.where(anchor >= 0, (5 / 8) ** age, 0), np.nan)
            np.testing.assert_array_equal(raw["history_age"][i, :, t], age)
            np.testing.assert_array_equal(raw["recent_category"][i, :, t], expected_recent)
            np.testing.assert_array_equal(raw["anchor_step"][i, :, t], anchor)
            np.testing.assert_allclose(raw["theoretical_map_probability"][i, :, t], expected_map, rtol=0, atol=1e-15)
        for a in range(arm_count):
            np.testing.assert_array_equal(raw["probabilities"][a, i, 0], reference_probs)
            for m in range(method_count):
                np.testing.assert_array_equal(raw["probabilities"][a, i, m][~missing], reference_probs[~missing])
                np.testing.assert_array_equal(raw["feature_mse"][a, i, m][~missing], 0)
    require(expected_nonzero == study.EXAMPLE_COUNTS[-1], "Missing count differs from fixed test denominator")
    np.testing.assert_array_equal(raw["feature_mse"][0, :, study.METHODS.index("residual_gru")],
                                  raw["feature_mse"][1, :, study.METHODS.index("residual_gru")])
    predicted = raw["candidate_missing_features"]
    require(predicted.shape == (expected_nonzero, 256), "Invalid candidate feature coverage")
    require(np.isfinite(predicted).all(), "Candidate features contain nonfinite values")
    np.testing.assert_array_equal(predicted[raw["anchor_step"][archived] < 0], 0)
    return float(np.abs(totals - 1).max())


@torch.inference_mode()
def check_checkpoint(candidate, epoch, rows, pair, prototypes, bank, mask, maximum):
    require(len(rows) > 0, "Missing fit trace")
    require(all(row["method"] == study.VARIANT.key and int(row["window"]) == study.WINDOW for row in rows),
            "Unexpected method or input window in fit trace")
    require([int(row["epoch"]) for row in rows] == list(range(1, len(rows) + 1)), "Noncontiguous epochs")
    require(len(rows) <= maximum, "Epoch limit exceeded")
    for row in rows:
        require((int(row["train_examples"]), int(row["validation_examples"])) == study.EXAMPLE_COUNTS[:2],
                "Fit or validation example count differs from archive")
        require(int(row["selected_epoch"]) == epoch, "Inconsistent selected epoch")
    values = [float(row["validation_mse"]) for row in rows]
    require(all(np.isfinite(float(row[field])) and float(row[field]) >= 0 for row in rows
                for field in ("train_mse", "validation_mse")), "Nonfinite fit metric")
    require(epoch == int(np.argmin(values)) + 1, f"Wrong checkpoint selection for {run.SEEDS[pair]}")
    improving, improving_at, plateau = float("inf"), 0, None
    for current, value in enumerate(values, 1):
        if value < improving * (1 - study.STOP.relative_improvement):
            improving, improving_at = value, current
        if current >= study.STOP.min_epochs and current - improving_at >= study.STOP.patience:
            plateau = current
            break
    require(plateau == len(rows) or plateau is None and len(rows) == maximum, "Unexpected stop epoch")
    expected_reason = "validation_plateau" if plateau else "epoch_limit"
    require(all(row["stop_reason"] == expected_reason for row in rows), "Incorrect epoch stop reason")
    x, available, truth = run.missing_examples(prototypes[bank], mask, study.WINDOW)
    total = 0.0
    for start in range(0, len(truth), 256):
        batch = slice(start, start + 256)
        predicted = candidate(x[batch], available[batch])
        total += (predicted - truth[batch]).square().mean().item() * len(predicted)
    np.testing.assert_allclose(total / len(truth), values[epoch - 1], rtol=0, atol=metrics.TOLERANCE)


def check_latency(path, seeds):
    rows = []
    for row in supplement.read_csv(path):
        rows.append({key: int(value) if key in
                     ("seed", "episode", "step", "repetition", "parameters", "latency_ns") else value
                     for key, value in row.items()})
    groups = metrics.group_records(rows, metrics.LATENCY_KEYS)
    expected = {(a, s, q, m) for a in study.ARMS for s in seeds
                for q in ("recent_two_missing", "window_empty") for m in study.METHODS}
    require(set(groups) == expected, "Latency seed, method, observation or query coverage mismatch")
    for key, observations in groups.items():
        require([r["repetition"] for r in observations] == list(range(study.REPEATS)), f"Latency count for {key}")
        parameters = 36480 if key[-1] in study.METHODS[3:] else 0
        require(all((r["episode"], r["step"], r["parameters"]) == (0, 5, parameters)
                    and r["latency_ns"] > 0 for r in observations), f"Invalid latency data for {key}")
    return rows


def check_table(path, records):
    observed = supplement.read_csv(path)
    require(len(observed) == len(records), f"Row coverage differs in {path}")
    for index, (row, wanted) in enumerate(zip(observed, records, strict=True), 1):
        expected = {key: "" if value is None else str(value) for key, value in wanted.items()}
        require(row == expected, f"Recomputed values disagree in {path} data row {index}")


def verify(root):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = read_json(root / "config.json")
    pairs = study.PAIR_PROFILES[config["profile"]]
    seeds = [run.SEEDS[pair] for pair in pairs]
    require((config["task_id"], config["run_id"], config["input_version"], config["plan_sha256"]) ==
            (study.TASK_ID, study.RUN_ID, study.INPUT_VERSION, study.PLAN_SHA256), "Wrong run or plan")
    require(config["seeds"] == seeds and config["methods"] == list(study.METHODS), "Wrong fixed evaluation matrix")
    require(config["observations"] == list(study.ARMS) and config["diagnostics"] == list(study.DIAGNOSTICS),
            "Wrong arms or diagnostics")
    maximum = 1 if config["profile"] == "smoke" else 48
    require(config["gru"]["max_epochs"] == maximum and config["gru"]["stop"] ==
            {"min_epochs": 16, "patience": 8, "relative_improvement": 0.001}, "Wrong fit schedule")
    banks, masks, archived, hashes = study.task_inputs(pairs)
    require(hashes == config["archived_inputs_sha256"], "Frozen archive bytes have changed")
    recorded_verifier_sha = config["source_sha256"][VERIFIER_SOURCE]
    verifier_sha = reference.file_sha(Path(VERIFIER_SOURCE))
    for filename, expected in config["source_sha256"].items():
        if filename != VERIFIER_SOURCE:
            require(reference.file_sha(Path(filename)) == expected, f"Producer source bytes differ for {filename}")
    manifest = read_json(root / "manifest.json")
    for name, expected in manifest.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), f"Manifest path outside of run: {name}")
        require(reference.file_sha(path) == expected, f"Artifact fingerprint differs for {name}")
    epochs = supplement.read_csv(root / "epochs.csv")
    require({int(row["seed"]) for row in epochs} == set(seeds), "Wrong fit trace seeds")
    audit = read_json(root / "audit.json")
    require([entry["seed"] for entry in audit] == seeds, "Wrong audit seed coverage")
    cases, groups, flips, matched, probability_sum_errors = [], [], [], [], []
    for pair, seed, record in zip(pairs, seeds, audit, strict=True):
        destination = root / f"seed-{seed}"
        with np.load(destination / "raw_steps.npz", allow_pickle=False) as stored:
            raw = {key: stored[key] for key in stored.files}
        categories, test_mask = banks[pair]["test"], masks[pair]["test"]
        probability_sum_errors.append(check_raw(raw, categories, test_mask))
        agent, ordinary, task_aware, control_epochs = study.load_controls(pair, seed)
        digest = baseline.fingerprint(agent)
        require(digest == record["frozen_before_sha256"] == record["frozen_after_sha256"] ==
                archived[pair]["frozen_weights_sha256"], f"Frozen model bytes differ at {seed}")
        require(record["frozen_eval_no_grad"] and control_epochs == record["control_epochs"], "Wrong frozen state")
        prototypes = baseline.complete_prototypes(agent)
        require(study.prototype_audit(prototypes) == record["prototype_audit"], "Prototype audit differs")
        checkpoint = destination / "residual_gru.pt"
        candidate, selected = study.load_candidate(checkpoint)
        require(record["candidate_sha256"] == reference.file_sha(checkpoint), "Candidate checkpoint bytes differ")
        require(record["candidate_parameters"] == sum(p.numel() for p in candidate.parameters()) == 36480,
                "The residual candidate does not have the archived parameter count")
        require(selected == record["candidate_epoch"], "Candidate epoch doesn't match audit")
        logs = [row for row in epochs if int(row["seed"]) == seed]
        check_checkpoint(candidate, selected, logs, pair, prototypes, banks[pair]["validation"],
                         masks[pair]["validation"], maximum)
        replay = study.evaluate_seed(agent, prototypes, categories, test_mask, ordinary, task_aware, candidate)
        require(raw.keys() == replay.keys(), "Raw file fields differ")
        for name in raw:
            if name in ("probabilities", "p_correct", "p_wrong", "feature_mse"):
                np.testing.assert_allclose(raw[name], replay[name], rtol=0, atol=metrics.TOLERANCE,
                                           err_msg=f"Holdout replay disagrees for {seed}/{name}")
            else:
                np.testing.assert_array_equal(raw[name], replay[name], err_msg=f"Holdout replay: {seed}/{name}")
        require(baseline.fingerprint(agent) == digest, "Frozen model changed during verifier replay")
        require((record["time_rows"], record["actions"], record["missing_per_arm"]) ==
                (len(study.ARMS) * test_mask.size, len(study.ARMS) * test_mask.size * len(study.METHODS),
                 int(test_mask.sum())), "Audit denominator differs")
        table, slices, transitions = metrics.collect(seed, raw)
        matched.append(metrics.check_archived(table))
        cases.extend(table)
        groups.extend(slices)
        flips.extend(transitions)
        print(f"verified seed={seed} rows={record['time_rows']} actions={record['actions']} "
              f"missing_per_arm={record['missing_per_arm']} control_rows={matched[-1]['rows']}", flush=True)
        del raw, replay
    tables = metrics.build_tables(cases, groups, flips, check_latency(root / "latency_raw.csv", seeds))
    for filename, expected in tables.items():
        check_table(root / filename, expected)
    require(read_json(root / "stability.json") == metrics.stability(tables["paired_by_seed.csv"]),
            "Stable-advantage rollup differs")
    for row in tables["paired_scenarios.csv"]:
        if row["rate"] > 0:
            np.testing.assert_allclose(row["reward_delta"], row["rate"] * row["missing_reward_delta"], rtol=0, atol=1e-12)
        else:
            require(row["reward_delta"] == 0 and row["missing_reward_delta"] is None, "Wrong no-outage delta")
    expected_paths = {*(name for name in tables), "config.json", "epochs.csv", "audit.json",
                      "runtime.json", "stability.json",
                      *(f"seed-{seed}/{name}" for seed in seeds for name in ("raw_steps.npz", "residual_gru.pt"))}
    require(set(manifest) == expected_paths, "Manifest does not cover exactly the evaluated products")
    print(json.dumps({"status": "PASS", "role": "executor self-check", "seeds": seeds,
                      "time_rows": sum(r["time_rows"] for r in audit), "actions": sum(r["actions"] for r in audit),
                      "matched_controls": matched, "elapsed_seconds": perf_counter() - started,
                      "probability_sums": {"accumulator": "float64", "absolute_tolerance": PROBABILITY_SUM_ATOL,
                                           "maximum_absolute_error": max(probability_sum_errors)},
                      "recorded_verifier_sha256": recorded_verifier_sha, "verifier_sha256": verifier_sha}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    verify(parser.parse_args().run_dir)
