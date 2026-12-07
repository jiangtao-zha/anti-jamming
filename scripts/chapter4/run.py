"""Run the Chapter 4 feature-outage study on the office-ticket benchmark."""

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, STAY_PROBABILITY, tickets, write_csv
from scripts.chapter4 import baseline
from scripts.chapter4.missing import (
    VARIANTS, Scenario, TicketGRU, complete_with_gru, history, last_observed, observe, sample_missing,
)


RATES = (0.10, 0.20, 0.30, 0.50)
BLOCKS = (1, 2, 4, 8)
SCENARIOS = (Scenario("complete", 0), *(Scenario("random", rate) for rate in RATES),
             *(Scenario("burst", rate, block) for rate in RATES for block in BLOCKS))
METHODS = ("full", "zero", "locf", *(variant.key for variant in VARIANTS))
MAIN_METHODS = ("full", "zero", "locf", "gru", "mask_gru")
SPLITS = ("train", "validation", "test")
SEEDS = (41017, 41959, 42863)


@dataclass(frozen=True)
class Profile:
    pairs: tuple
    ppo_episodes: int
    split_episodes: tuple
    epochs: int
    batch_size: int


@dataclass(frozen=True)
class ValidationStop:
    min_epochs: int
    patience: int
    relative_improvement: float


PROFILES = {
    "smoke": Profile((0,), 40, (20, 10, 10), 1, 128),
    "formal": Profile((0, 1, 2), 600, (100, 80, 160), 8, 256),
}
LEARNING_RATE = 0.002
HIDDEN = 32
METRICS = ("reward", "expected_reward", "episode_reward", "missing_reward", "observed_reward",
           "missing_switch_reward", "missing_stay_reward", "missing_mse")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def split_paths(rng, episodes, seen):
    """Keep distinct ordered class paths across the fixed evaluation and fitting banks."""
    accepted = []
    resampled = 0
    while len(accepted) < episodes:
        for path in tickets(rng, episodes - len(accepted)):
            key = path.astype(np.uint8).tobytes()
            if key in seen:
                resampled += 1
            else:
                seen.add(key)
                accepted.append(path)
    return np.stack(accepted), resampled


def build_banks(profile, pair, seen):
    seed = SEEDS[pair]
    paths, masks, provenance = {}, {}, {}
    for i, (split, count) in enumerate(zip(SPLITS, profile.split_episodes, strict=True), start=1):
        path_seed = [seed, i, 701]
        paths[split], resampled = split_paths(np.random.default_rng(path_seed), count, seen)
        mask_seeds = [[seed, i, 702, j] for j in range(len(SCENARIOS))]
        masks[split] = np.stack([
            sample_missing(paths[split].shape, scenario, np.random.default_rng(s))
            for scenario, s in zip(SCENARIOS, mask_seeds, strict=True)
        ])
        provenance[split] = {"episodes": count, "path_seed": path_seed, "resampled_duplicate_paths": resampled,
                             "mask_seeds": dict(zip((s.key for s in SCENARIOS), mask_seeds, strict=True))}
    return paths, masks, provenance


def missing_examples(complete, masks, window):
    inputs, availability, targets = [], [], []
    for mask in masks[1:]:
        episodes, steps = np.nonzero(mask)
        x, available = history(observe(complete, mask), window, episodes, steps)
        inputs.append(x)
        availability.append(available)
        targets.append(torch.from_numpy(complete[episodes, steps]))
    return torch.cat(inputs), torch.cat(availability), torch.cat(targets)


def fit_gru(variant, training, validation, profile, pair, out, *, stop=None, task_losses=None,
            model_class=TicketGRU, on_epoch=None):
    x, available, targets = training
    xv, av, tv = validation
    seed = SEEDS[pair]
    # Share initialization and the sample order across paired configurations.
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 1)
    model = model_class(targets.shape[-1], variant, HIDDEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    logs, best_state = [], None
    best_loss, best_epoch = float("inf"), 0
    anchor, anchor_epoch = float("inf"), 0
    stop_reason = "epoch_limit"
    for epoch in range(1, profile.epochs + 1):
        model.train()
        aggregate = 0.0
        training_task_sum = 0.0
        for batch in torch.randperm(len(targets), generator=shuffle).split(profile.batch_size):
            predicted = model(x[batch], available[batch])
            reconstruction = (predicted - targets[batch]).square().mean()
            loss = reconstruction
            if task_losses is not None:
                decision = task_losses[0](predicted, batch)
                training_task_sum += decision.item() * len(batch)
                loss = reconstruction + decision
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            aggregate += reconstruction.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validation_error = 0.0
            validation_task_sum = 0.0
            for i in range(0, len(tv), profile.batch_size):
                batch = slice(i, i + profile.batch_size)
                predicted = model(xv[batch], av[batch])
                reconstruction = (predicted - tv[batch]).square().mean()
                validation_error += reconstruction.item() * len(xv[batch])
                if task_losses is not None:
                    validation_task_sum += task_losses[1](predicted, batch).item() * len(xv[batch])
        validation_mse = validation_error / len(tv)
        val = validation_mse + validation_task_sum / len(tv)
        train_loss = (aggregate + training_task_sum) / len(targets)
        if not np.isfinite(val) or not np.isfinite(train_loss):
            raise RuntimeError(f"Nonfinite GRU loss for {variant.key}, seed {seed}, epoch {epoch}")
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            best_state = copy.deepcopy(model.state_dict())
        logs.append({"seed": seed, "method": variant.key, "window": variant.window, "epoch": epoch,
                     "train_examples": len(targets), "validation_examples": len(tv),
                     "train_mse": aggregate / len(targets), "validation_mse": validation_mse})
        if task_losses is not None:
            logs[-1].update({"train_task_loss": training_task_sum / len(targets),
                             "validation_task_loss": validation_task_sum / len(tv),
                             "train_loss": train_loss, "validation_loss": val})
        if on_epoch is not None:
            on_epoch({**logs[-1], "selected_epoch": best_epoch})
        if stop is not None:
            if val < anchor * (1 - stop.relative_improvement):
                anchor, anchor_epoch = val, epoch
            if epoch >= stop.min_epochs and epoch - anchor_epoch >= stop.patience:
                stop_reason = "validation_plateau"
                break

    for row in logs:
        row["selected_epoch"] = best_epoch
        if stop is not None:
            row["stop_reason"] = stop_reason
    checkpoint = out / f"{variant.key}.pt"
    torch.save({"weights": best_state, "variant": asdict(variant), "hidden": HIDDEN,
                "dimension": targets.shape[-1], "epoch": best_epoch}, checkpoint)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(loaded["weights"])
    model.eval().requires_grad_(False)
    return model, logs


def masked_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def collect_metrics(seed, scenario, method, truth, choices, probs, errors, mask, switch, stay, age):
    reward = choices == truth
    return {"seed": seed, "scenario": scenario.key, "mode": scenario.mode, "rate": scenario.rate,
            "block": scenario.block, "method": method, "steps": mask.size, "missing_steps": int(mask.sum()),
            "actual_rate": float(mask.mean()), "missing_switch_steps": int((mask & switch).sum()),
            "missing_stay_steps": int((mask & stay).sum()),
            "missing_no_prior_steps": int((mask & (age > LENGTH)).sum()),
            "missing_no_history_w4_steps": int((mask & (age > 4)).sum()),
            "reward": float(reward.mean()), "expected_reward": float(probs.mean(dtype=np.float64)),
            "episode_reward": float(reward.sum(axis=1).mean()),
            "missing_reward": masked_mean(reward, mask), "observed_reward": masked_mean(reward, ~mask),
            "missing_switch_reward": masked_mean(reward, mask & switch),
            "missing_stay_reward": masked_mean(reward, mask & stay), "missing_mse": masked_mean(errors, mask)}


def evaluate(agent, prototypes, categories, masks, models, seed, destination, *, variants=VARIANTS,
             hide_category=False):
    complete = prototypes[categories]
    correct = CORRECT_DESK[categories]
    reference = baseline.probabilities(agent, complete, categories)
    switch = np.zeros_like(categories, dtype=bool)
    stay = switch.copy()
    switch[:, 1:] = categories[:, 1:] != categories[:, :-1]
    stay[:, 1:] = ~switch[:, 1:]
    rows = []
    methods = ("full", "zero", "locf", *(variant.key for variant in variants))
    fields = ("episode", "step", "category", "correct_desk", "missing", "age", "switch",
              *(f"{method}_{metric}" for method in methods for metric in ("choice", "p_correct", "mse")))
    e, t = np.indices(categories.shape)
    with gzip.open(destination / "test_steps.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=4) as handle:
        writer = csv.writer(handle)
        writer.writerow(("scenario", *fields))
        for scenario, missing in zip(SCENARIOS, masks, strict=True):
            if not np.isclose(missing.mean(), scenario.rate, atol=1e-12):
                raise RuntimeError("A test mask has the wrong realized rate")
            visible_categories = np.where(missing, -1, categories) if hide_category else categories
            visible = observe(complete, missing)
            filled = {"full": complete, "zero": visible.values, "locf": last_observed(visible)}
            for variant in variants:
                filled[variant.key] = complete_with_gru(visible, models[variant.key], variant.window)
            columns = [e, t, categories, correct, missing.astype(np.int8), visible.age, switch.astype(np.int8)]
            for method in methods:
                values = filled[method]
                np.testing.assert_array_equal(values[~missing], complete[~missing])
                probs = reference if method == "full" else baseline.probabilities(agent, values, visible_categories)
                np.testing.assert_array_equal(probs[~missing], reference[~missing])
                decisions = probs.argmax(axis=-1)
                p_correct = np.take_along_axis(probs, correct[..., None], axis=-1)[..., 0]
                error = np.square(values - complete).mean(axis=-1, dtype=np.float64)
                if not np.isfinite(error).all():
                    raise RuntimeError(f"Invalid test feature error for {method}, {scenario.key}")
                columns.extend((decisions, np.round(p_correct.astype(np.float64), 10), np.round(error, 10)))
                rows.append(collect_metrics(seed, scenario, method, correct, decisions, p_correct, error,
                                            missing, switch, stay, visible.age))
            writer.writerows((scenario.key, *row) for row in zip(*(c.ravel().tolist() for c in columns), strict=True))
    return rows


@torch.no_grad()
def benchmark(agent, models, prototypes, categories, seed):
    """Time one prepared missing-frame window plus the frozen actor on a CPU."""
    sample = categories[:1]
    e, t = np.array([0]), np.array([4])
    complete = prototypes[sample]
    missing = np.zeros(sample.shape, dtype=bool)
    missing[0, 3:5] = True
    visible = observe(complete, missing)
    label = torch.eye(len(DESKS), dtype=torch.float32)[sample[e, t]]
    constant = {key: torch.from_numpy(values[e, t]) for key, values in
                {"full": complete, "zero": visible.values, "locf": last_observed(visible)}.items()}
    recurrent = {variant.key: history(visible, variant.window, e, t) for variant in VARIANTS}
    rows = []
    for method in METHODS:
        model = models.get(method)

        def forward():
            signal = model(*recurrent[method]) if model is not None else constant[method]
            return agent.actor(torch.cat((signal, label), dim=1))[0].probs.argmax(dim=1)

        for _ in range(64):
            forward()
        durations = []
        for _ in range(320):
            before = perf_counter_ns()
            forward()
            durations.append((perf_counter_ns() - before) / 1000)
        rows.append({"seed": seed, "method": method, "additional_parameters": 0 if model is None else
                     sum(p.numel() for p in model.parameters()), "latency_median_us": float(np.median(durations)),
                     "latency_p90_us": float(np.percentile(durations, 90)), "repetitions": len(durations)})
    return rows


def summarize(rows, groups, metrics):
    grouped = {}
    for item in rows:
        key = tuple(item[g] for g in groups)
        grouped.setdefault(key, []).append(item)
    output = []
    for key, records in grouped.items():
        row = {**dict(zip(groups, key, strict=True)), "seed_count": len(records)}
        for metric in metrics:
            observed = [item[metric] for item in records if item[metric] is not None]
            row[f"{metric}_mean"] = float(np.mean(observed)) if observed else None
            row[f"{metric}_sd"] = float(np.std(observed, ddof=1)) if len(observed) > 1 else None
        output.append(row)
    return output


def pairs(rows):
    source = {(row["seed"], row["scenario"], row["method"]): row for row in rows}
    output = []
    for row in rows:
        if row["method"] != "mask_gru":
            continue
        for other in METHODS:
            if other == "mask_gru":
                continue
            ref = source[row["seed"], row["scenario"], other]
            deltas = {f"{col}_delta": row[col] - ref[col] if row[col] is not None and ref[col] is not None else None
                      for col in METRICS}
            output.append({**{c: row[c] for c in ("seed", "scenario", "mode", "rate", "block")},
                           "comparison": other, **deltas})
    return output


def execute(profile_name, out):
    profile = PROFILES[profile_name]
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Select an empty output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = [baseline.original_holdout(), *(baseline.original_paths(pair) for pair in profile.pairs)]
    seen = {row.astype(np.uint8).tobytes() for bank in paths for row in bank}
    config = {"benchmark": "office ticket routing", "profile": profile_name, **asdict(profile),
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
              "machine": platform.machine(), "threads": 1, "stay_probability": STAY_PROBABILITY,
              "episode_length": LENGTH, "reward": "1 for the correct department, 0 otherwise",
              "known_category": True, "scenarios": [{"id": s.key, **asdict(s)} for s in SCENARIOS],
              "gru_variants": [asdict(v) for v in VARIANTS], "hidden": HIDDEN, "learning_rate": LEARNING_RATE,
              "batch_size": profile.batch_size, "split_excludes_exact_class_trajectories": True,
              "seed_groups": {str(i): SEEDS[i] for i in profile.pairs}, "decisions": "greedy",
              "timing_scope": "prepared CPU inputs, single frame compensation plus frozen actor; excludes CNN and history construction"}
    write_json(out / "config.json", config)
    metrics, training, speeds, audits = [], [], [], []
    for pair in profile.pairs:
        seed = SEEDS[pair]
        destination = out / f"seed-{seed}"
        destination.mkdir()
        ppo, audit = baseline.rebuild(pair, profile.ppo_episodes, destination)
        prototypes = baseline.complete_prototypes(ppo)
        banks, masks, provenance = build_banks(profile, pair, seen)
        np.savez_compressed(destination / "trajectories_and_masks.npz", **banks,
                            **{f"{split}_mask": mask for split, mask in masks.items()},
                            scenario_ids=np.array([s.key for s in SCENARIOS]))
        write_json(destination / "split.json", provenance)
        print(f"Seed {seed}: CPPO saved, {audit['ppo_steps']} steps reproduce archived rewards", flush=True)
        models = {}
        for window in sorted({v.window for v in VARIANTS}):
            train = missing_examples(prototypes[banks["train"]], masks["train"], window)
            valid = missing_examples(prototypes[banks["validation"]], masks["validation"], window)
            for variant in (v for v in VARIANTS if v.window == window):
                model, rows = fit_gru(variant, train, valid, profile, pair, destination)
                models[variant.key] = model
                training.extend(rows)
                print(f"Seed {seed}: {variant.key}, selected epoch {rows[-1]['selected_epoch']}", flush=True)
            del train, valid
        before = audit["frozen_weights_sha256"]
        metrics.extend(evaluate(ppo, prototypes, banks["test"], masks["test"], models, seed, destination))
        speeds.extend(benchmark(ppo, models, prototypes, banks["test"], seed))
        after = baseline.fingerprint(ppo)
        if before != after:
            raise RuntimeError("A frozen CPPO parameter or normalization buffer changed")
        audits.append({"seed": seed, "pair": pair, **audit, "frozen_weights_unchanged": before == after,
                       "zero_missing_bitwise_equal": True, "observed_bitwise_equal": True})
        print(f"Seed {seed}: completed {len(SCENARIOS)} conditions on the paired test bank", flush=True)

    grouping = ("scenario", "mode", "rate", "block")
    contrasts = pairs(metrics)
    write_csv(out / "metrics_by_seed.csv", metrics)
    write_csv(out / "summary.csv", summarize(metrics, (*grouping, "method"), METRICS))
    write_csv(out / "paired_by_seed.csv", contrasts)
    write_csv(out / "paired_summary.csv", summarize(contrasts, (*grouping, "comparison"),
                                                     tuple(f"{c}_delta" for c in METRICS)))
    write_csv(out / "training.csv", training)
    write_csv(out / "inference.csv", speeds)
    write_json(out / "verification.json", audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    execute(args.profile, args.output_dir)


if __name__ == "__main__":
    main()
