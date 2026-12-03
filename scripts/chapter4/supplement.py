"""Run the paired Chapter 4 CPPO budget and update-interval supplement."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
from itertools import combinations
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from scripts.benchmark_ticket_routing import LENGTH, STAY_PROBABILITY, write_csv
from scripts.chapter4 import baseline, run
from scripts.chapter4.missing import VARIANTS


VARIANTS_IN_STUDY = tuple(v for v in VARIANTS if v.key in ("gru", "mask_gru"))
METHODS = run.MAIN_METHODS
INTERVALS = baseline.archive.INTERVALS
BUDGETS = {"smoke": (20, 40), "formal": (500, 1000)}
STOP = run.ValidationStop(min_epochs=16, patience=8, relative_improvement=0.001)
EPOCHS = {"smoke": 2, "formal": 48}
BASELINE = Path("results/chapter4")
EXTRA_METRICS = ("mse_over_zero", "reward_delta_from_full")
AGGREGATE_METRICS = (*run.METRICS, *EXTRA_METRICS)
CONTRAST_METRICS = ("reward", "missing_reward", "expected_reward", "missing_mse", "mse_over_zero",
                    "reward_delta_from_full")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def trial_dir(root, episodes, interval, seed):
    return root / f"ep-{episodes:04d}_update-{interval:02d}" / f"seed-{seed}"


def fixed_banks(source, pairs):
    banks, masks, hashes = {}, {}, {}
    scenarios = [s.key for s in run.SCENARIOS]
    for pair in pairs:
        seed = run.SEEDS[pair]
        path = source / f"seed-{seed}" / "trajectories_and_masks.npz"
        hashes[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["scenario_ids"], scenarios)
            banks[pair] = {split: saved[split] for split in run.SPLITS}
            masks[pair] = {split: saved[f"{split}_mask"] for split in run.SPLITS}
    return banks, masks, hashes


def training_paths(banks, episodes):
    """Extend the exact 600-episode replay with paths outside the fixed banks."""
    archive = baseline.archive
    prefixes = {pair: baseline.original_paths(pair) for pair in range(len(run.SEEDS))}
    occupied = {tuple(row) for data in (baseline.original_holdout(), *prefixes.values()) for row in data}
    for bank in banks.values():
        for split in run.SPLITS:
            for row in bank[split]:
                key = tuple(row)
                if key in occupied:
                    raise ValueError(f"An archived {split} episode overlaps the policy training or another partition")
                occupied.add(key)
    # The common generator indexes complete categorical sequences as compact bytes.
    seen = {bytes(row) for row in occupied}
    paths, record = {}, {}
    for pair in banks:
        prefix = prefixes[pair][:episodes]
        extension = []
        seed = [archive.TRAIN_PATH_SEEDS[pair], episodes, 703]
        rejects = 0
        if episodes > len(prefix):
            extension, rejects = run.split_paths(np.random.default_rng(seed), episodes - len(prefix), seen)
        paths[pair] = np.concatenate((prefix, extension)) if len(extension) else prefix
        record[str(run.SEEDS[pair])] = {"archived_prefix_episodes": len(prefix), "extension_episodes": len(extension),
                                        "extension_seed": seed, "extension_resampled_duplicates": rejects}
    return paths, record


def enrich(rows):
    key_fields = ("episodes", "interval", "seed", "scenario")
    lookup = {tuple(row[k] for k in key_fields) + (row["method"],): row for row in rows}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        zero = lookup[key + ("zero",)]["missing_mse"]
        row["mse_over_zero"] = row["missing_mse"] / zero if zero else None
        row["reward_delta_from_full"] = row["reward"] - lookup[key + ("full",)]["reward"]


def reduce_cases(rows, index, *, include_complete=False):
    table = defaultdict(list)
    for row in rows:
        if include_complete or row["rate"] > 0:
            table[tuple(row[key] for key in index)].append(row)
    result = []
    for keys, entries in table.items():
        record = {**dict(zip(index, keys, strict=True)), "conditions": len(entries)}
        for metric in AGGREGATE_METRICS:
            values = [row[metric] for row in entries if row[metric] is not None]
            record[metric] = float(np.mean(values)) if values else None
        result.append(record)
    return result


def seed_contrasts(rows, archive_rows, budgets):
    lookup = {(r["episodes"], r["interval"], r["seed"], r["method"]): r for r in rows + archive_rows}

    def compare(row, target, comparison):
        ref = lookup[target]
        result = {key: row[key] for key in ("episodes", "interval", "seed", "method")}
        result.update({"comparison": comparison, "reference_episodes": target[0],
                       "reference_interval": target[1], "reference_method": target[3]})
        for metric in CONTRAST_METRICS:
            a, b = row[metric], ref[metric]
            result[f"{metric}_delta"] = a - b if a is not None and b is not None else None
        return result

    result = []
    for row in rows:
        episodes, interval, seed, method = (row[k] for k in ("episodes", "interval", "seed", "method"))
        controls = {"gru": ("zero", "locf"), "mask_gru": ("zero", "locf", "gru")}
        result.extend(compare(row, (episodes, interval, seed, c), "compensation")
                      for c in controls.get(method, ()))
        if episodes == max(budgets):
            result.append(compare(row, (min(budgets), interval, seed, method), "training_budget"))
        result.extend(compare(row, (episodes, short, seed, method), "update_interval")
                      for short, long in combinations(INTERVALS, 2) if interval == long)
        if archive_rows:
            result.append(compare(row, (600, 8, seed, method), "original_600"))
    return result


def archive_metrics(source):
    previous = []
    for row in read_csv(source / "metrics_by_seed.csv"):
        if row["method"] in METHODS:
            previous.append({**row, "episodes": 600, "interval": 8, "seed": int(row["seed"]),
                             "rate": float(row["rate"]),
                             **{m: float(row[m]) if row[m] else None for m in run.METRICS}})
    enrich(previous)
    return previous


def write_tables(root, metrics, fits, audits, source, budgets):
    cfg = ("episodes", "interval")
    enrich(metrics)
    config_seed = reduce_cases(metrics, (*cfg, "seed", "method"))
    per_rate = reduce_cases(metrics, (*cfg, "seed", "rate", "method"), include_complete=True)
    archived = reduce_cases(archive_metrics(source), (*cfg, "seed", "method")) if budgets == BUDGETS["formal"] else []
    contrasts = seed_contrasts(config_seed, archived, budgets)
    contrast_keys = ("comparison", *cfg, "method", "reference_episodes", "reference_interval", "reference_method")
    write_csv(root / "metrics_by_seed.csv", metrics)
    write_csv(root / "condition_summary.csv", run.summarize(metrics, (*cfg, "scenario", "mode", "rate", "block", "method"),
                                                         AGGREGATE_METRICS))
    write_csv(root / "configuration_by_seed.csv", config_seed)
    write_csv(root / "configuration_summary.csv", run.summarize(config_seed, (*cfg, "method"), AGGREGATE_METRICS))
    write_csv(root / "rate_summary.csv", run.summarize(per_rate, (*cfg, "rate", "method"), AGGREGATE_METRICS))
    write_csv(root / "paired_by_seed.csv", contrasts)
    write_csv(root / "paired_summary.csv", run.summarize(contrasts, contrast_keys,
                                                        tuple(f"{m}_delta" for m in CONTRAST_METRICS)))
    if archived:
        write_csv(root / "original_600_by_seed.csv", archived)
    write_csv(root / "gru_training.csv", fits)
    run.write_json(root / "verification.json", audits)


def execute(profile_name, root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Select an empty output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = baseline.archive
    previous = run.PROFILES[profile_name]
    budgets = BUDGETS[profile_name]
    profile = run.Profile(previous.pairs, max(budgets), previous.split_episodes, EPOCHS[profile_name], previous.batch_size)
    source = BASELINE / profile_name
    banks, masks, hashes = fixed_banks(source, profile.pairs)
    paths, path_info = training_paths(banks, max(budgets))
    cfg = archive.Config()
    keys = ("lr", "gamma", "gae_lambda", "eps_clip", "entropy_coef", "value_clip", "value_clip_eps",
            "max_grad_norm", "conv_out_dim", "fc_hidden_dim")
    run.write_json(root / "config.json", {
        "benchmark": "office ticket routing", "profile": profile_name,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "device": "cpu", "threads": 1, "budgets": budgets, "intervals": INTERVALS,
        "methods": METHODS, "episode_length": LENGTH, "stay_probability": STAY_PROBABILITY, "known_category": True,
        "scenarios": [asdict(scenario) for scenario in run.SCENARIOS], "ppo": {**{key: getattr(cfg, key) for key in keys},
        "epochs_per_update": archive.EPOCHS, "minibatch_size": archive.MINIBATCH},
        "gru": {**asdict(STOP), "enabled": profile_name == "formal", "max_epochs": profile.epochs,
                "window": 4, "hidden": run.HIDDEN, "learning_rate": run.LEARNING_RATE, "batch_size": profile.batch_size},
        "seeds": [{"pair": p, "ppo": archive.INIT_SEEDS[p], "ppo_path": archive.TRAIN_PATH_SEEDS[p],
                   "gru": run.SEEDS[p], "ppo_action_uniform_seed": [archive.INIT_SEEDS[p], archive.TRAIN_PATH_SEEDS[p], 600, 2]}
                  for p in profile.pairs],
        "archived_split_directory": str(source), "archived_split_sha256": hashes, "training_paths": path_info,
    })
    metrics, fits, audits = [], [], []
    for pair in profile.pairs:
        seed = run.SEEDS[pair]
        for interval in INTERVALS:
            directories = {n: trial_dir(root, n, interval, seed) for n in budgets}
            for destination in directories.values():
                destination.mkdir(parents=True)
            results = baseline.train_endpoints(pair, paths[pair], interval, directories, retain_updates=True)
            print(f"Seed {seed}, interval {interval}: both PPO checkpoints saved; archive replay verified", flush=True)
            for episodes, destination in directories.items():
                labels = {"episodes": episodes, "interval": interval}
                audit = results[episodes]
                ppo = baseline.load_frozen(destination / "complete_cppo.pt", pair)
                if baseline.fingerprint(ppo) != audit["frozen_weights_sha256"]:
                    raise RuntimeError("Restored CPPO does not match the saved weights")
                features = baseline.complete_prototypes(ppo)
                train, validation = (run.missing_examples(features[banks[pair][split]], masks[pair][split], 4)
                                     for split in ("train", "validation"))
                models = {}
                for variant in VARIANTS_IN_STUDY:
                    model, rows = run.fit_gru(variant, train, validation, profile, pair, destination,
                                              stop=STOP if profile_name == "formal" else None)
                    models[variant.key] = model
                    rows = [{**labels, **row} for row in rows]
                    fits.extend(rows)
                    write_csv(destination / f"{variant.key}_training.csv", rows)
                    tail = rows[-1]
                    print(f"Seed {seed}, {episodes}/{interval}, {variant.key}: "
                          f"{tail['epoch']} epochs, selected {tail['selected_epoch']}, "
                          f"{tail.get('stop_reason', 'smoke')}", flush=True)
                traces = run.evaluate(ppo, features, banks[pair]["test"], masks[pair]["test"], models, seed,
                                      destination, variants=VARIANTS_IN_STUDY)
                metrics.extend({**labels, **row} for row in traces)
                if baseline.fingerprint(ppo) != audit["frozen_weights_sha256"]:
                    raise RuntimeError("A frozen CPPO parameter or normalization statistic changed")
                audits.append({**labels, "seed": seed, "pair": pair, **audit, "frozen_weights_unchanged": True,
                               "zero_missing_bitwise_equal": True, "observed_bitwise_equal": True})
                print(f"Seed {seed}, {episodes}/{interval}: fixed-test evaluation finished", flush=True)
    write_tables(root, metrics, fits, audits, source, budgets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=BUDGETS)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    execute(arguments.profile, arguments.output_dir)
