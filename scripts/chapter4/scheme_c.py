"""Train and score causal compensation on the frozen Scheme C office benchmark."""

import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, write_csv
from scripts.chapter4 import baseline, observation_objective as objective, run, supplement
from scripts.chapter4.missing import complete_with_gru, history, last_observed, observe, sample_missing
from scripts.office_markov_dynamics import flow_paths, track_fields, transition_manifest


SOURCE = Path("results/workflow/office-c-1000-001/formal")
SOURCE_HASH = "c8fa715a2327ec760331d76b9bb4dd80c0d265aaab22456f6acaa60ba8f709a5"
HOLDOUT_SEEDS = (9101, 9102, 9103)
FLOW = "capped_age"
WINDOW = 8
VARIANTS = tuple(replace(v, window=WINDOW) for v in objective.COMPENSATORS)
METHODS = (*objective.METHODS, "markov")
OBSERVATIONS = objective.OBSERVATIONS
RATES = (0.10, 0.30, 0.50)
SCENARIOS = tuple(s for s in run.SCENARIOS if s.rate == 0 or s.rate in RATES)
TEST_REPEATS = 5
TEST_MASK_SEED = 71081
PROFILES = {
    "smoke": replace(run.PROFILES["formal"], pairs=(0,), ppo_episodes=1000,
                     split_episodes=(20, 10), epochs=1),
    "formal": replace(run.PROFILES["formal"], ppo_episodes=1000, split_episodes=(100, 80),
                      epochs=supplement.EPOCHS["formal"]),
}
FLOW_TABLE = transition_manifest()["flows"][FLOW]
TRANSITION = np.asarray(FLOW_TABLE["matrix"])
INITIAL = np.asarray(FLOW_TABLE["initial"])
STATE_CATEGORY = np.asarray(FLOW_TABLE["states"])[:, 0]
CLOCK_PRIOR = np.stack([INITIAL @ np.linalg.matrix_power(TRANSITION, t) for t in range(LENGTH)])
RATES_SCORED = (*run.METRICS, "missing_with_history_reward", "missing_without_history_reward",
                "missing_full_delta", "missing_zero_delta")
PAIRED_METRICS = ("reward", "missing_reward", "missing_switch_reward", "missing_mse")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_inputs():
    """Lock the published weights, trajectory bytes and matching simulator source."""
    file_sha = objective.file_sha
    if file_sha(SOURCE / "manifest.json") != SOURCE_HASH:
        raise ValueError("Chapter 3 manifest differs from the published archive")
    manifest = read_json(SOURCE / "manifest.json")["files"]
    locked = {str(SOURCE / "manifest.json"): SOURCE_HASH}

    def checked(name):
        path = SOURCE / name
        digest = file_sha(path)
        if digest != manifest[name]:
            raise ValueError(f"Chapter 3 archive changed: {path}")
        locked[str(path)] = digest
        return path

    metadata = read_json(checked("metadata.json"))
    pairs = tuple(tuple(pair) for pair in metadata["train_pairs"])
    expected_pairs = tuple(zip(baseline.archive.INIT_SEEDS, baseline.archive.TRAIN_PATH_SEEDS, strict=True))
    if (metadata["flow"], metadata["train_episodes"], metadata["update_interval"], pairs) != (
            FLOW, 1000, 8, expected_pairs):
        raise ValueError("Unexpected Scheme C baseline")
    for name in ("scripts/office_markov_dynamics.py", "scripts/benchmark_ticket_routing.py",
                 "scripts/chapter4/baseline.py", "results/decision_training/office_600ep/run_project_models.py",
                 "rl_framework/config.py", "rl_framework/ppo_agent.py"):
        locked[name] = file_sha(Path(name))
        if locked[name] != metadata["sources"][name]:
            raise ValueError(f"Chapter 3 implementation changed: {name}")

    def categories(split, seeds):
        tracks = []
        for seed in seeds:
            with np.load(checked(f"tracks/{FLOW}--{split}-{seed}.npz"), allow_pickle=False) as track:
                tracks.append(track["category"].astype(np.uint8))
        return np.concatenate(tracks)

    holdout = categories("holdout", HOLDOUT_SEEDS)
    training = categories("train", baseline.archive.TRAIN_PATH_SEEDS)
    parent_training_keys = {episode.tobytes() for episode in training}
    keep = np.array([e.tobytes() not in parent_training_keys for e in holdout], dtype=bool)
    for path_seed in baseline.archive.TRAIN_PATH_SEEDS:
        checked(f"fits/cppo--{path_seed}/complete_cppo.pt")
        checked(f"fits/cppo--{path_seed}/policy_probabilities.npy")
    return metadata, locked, holdout, keep, parent_training_keys


def draw_paths(seed, split_index, count, seen):
    paths, rejected, entropy = [], 0, []
    draw = 0
    while len(paths) < count:
        key = [seed, split_index, 3041, draw]
        entropy.append(key)
        for row in flow_paths(FLOW, key, count - len(paths)).astype(np.uint8):
            identity = row.tobytes()
            if identity in seen:
                rejected += 1
            else:
                paths.append(row)
                seen.add(identity)
        draw += 1
    return np.stack(paths), {"path_entropy": entropy, "rejected_duplicate_episodes": rejected}


def masks_for(shape, entropy):
    keys = [[*entropy, j] for j in range(len(SCENARIOS))]
    masks = [sample_missing(shape, scenario, np.random.default_rng(key))
             for scenario, key in zip(SCENARIOS, keys, strict=True)]
    return np.stack(masks), keys


def dataset(profile, holdout, keep, parent_training_keys):
    selected = holdout[keep]
    mask_shape = (TEST_REPEATS * len(selected), LENGTH)
    test_mask, test_keys = masks_for(mask_shape, [TEST_MASK_SEED])
    arrays = {"test_category": selected, "test_archive_rows": np.flatnonzero(keep), "test_mask": test_mask}
    seen = parent_training_keys | {episode.tobytes() for episode in holdout}
    details = {"test": {"episodes": len(selected), "archived_episodes": len(holdout),
                        "holdout_seeds": HOLDOUT_SEEDS, "excluded_archive_rows": np.flatnonzero(~keep).tolist(),
                        "mask_schedule_repeats": TEST_REPEATS, "mask_entropy": test_keys}, "fitting": {}}
    for pair in profile.pairs:
        seed = run.SEEDS[pair]
        details["fitting"][str(seed)] = {}
        for split_index, (split, count) in enumerate(zip(("train", "validation"), profile.split_episodes,
                                                          strict=True), start=1):
            paths, info = draw_paths(seed, split_index, count, seen)
            mask, keys = masks_for(paths.shape, [seed, split_index, 3042])
            arrays[f"{seed}_{split}_category"] = paths
            arrays[f"{seed}_{split}_mask"] = mask
            details["fitting"][str(seed)][split] = {"episodes": count, **info, "mask_entropy": keys}
    return arrays, details


def visible_history(categories, episodes, steps):
    positions = steps[:, None] - np.arange(WINDOW, 0, -1)
    return np.where(positions >= 0, categories[episodes[:, None], positions.clip(min=0)], -1)


def markov_posterior(past, steps, *, last_only=False, transition=TRANSITION, clock_prior=CLOCK_PRIOR):
    """Filter category and the three category-major hidden phases on the causal window."""
    positions = steps[:, None] - np.arange(WINDOW, 0, -1)
    if last_only:
        last_slot = np.max(np.where(past >= 0, positions, -1), axis=1)
        past = np.where((positions == last_slot[:, None]) & (positions >= 0), past, -1)
    probabilities = clock_prior[np.maximum(steps - WINDOW, 0)].copy()
    for column in range(WINDOW):
        active = positions[:, column] >= 0
        observed = past[active, column, None]
        compatible = (observed < 0) | (observed == STATE_CATEGORY)
        filtered = probabilities[active] * compatible
        probabilities[active] = (filtered / filtered.sum(axis=1, keepdims=True)) @ transition
    return probabilities.reshape(len(past), len(CORRECT_DESK), 3).sum(axis=2)


def analytic_evidence(categories, masks, *, predict=markov_posterior):
    predictions, records = [], []
    for scenario, mask in zip(SCENARIOS, masks, strict=True):
        episode, step = np.nonzero(mask)
        past = visible_history(np.where(mask, -1, categories.astype(np.int16, copy=False)), episode, step)
        q = predict(past, step)
        last = predict(past, step, last_only=True)
        predictions.append(q)
        if mask.any():
            truth = categories[mask]
            target = np.eye(len(CORRECT_DESK))[truth]
            for name, values in (("age_filter", q), ("last_frame_prior", last)):
                p_true = values[np.arange(len(truth)), truth]
                records.append({"scenario": scenario.key, "predictor": name, "steps": len(truth),
                                "category_accuracy": float((values.argmax(axis=1) == truth).mean()),
                                "category_nll": float(-np.log(p_true).mean()),
                                "category_brier": float(np.square(values - target).sum(axis=1).mean())})
    return predictions, records


def frozen_policy(pair, holdout):
    seed = baseline.archive.TRAIN_PATH_SEEDS[pair]
    folder = SOURCE / "fits" / f"cppo--{seed}"
    agent = baseline.load_frozen(folder / "complete_cppo.pt", pair)
    complete = baseline.complete_prototypes(agent)
    reference = baseline.probabilities(agent, complete, np.arange(len(CORRECT_DESK)))
    archived = np.load(folder / "policy_probabilities.npy", allow_pickle=False)
    np.testing.assert_allclose(reference, archived, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(reference.argmax(axis=1), archived.argmax(axis=1))
    hits = reference[holdout].argmax(axis=2) == CORRECT_DESK[holdout]
    switch = track_fields(holdout)["switched"]
    report = {"path_seed": seed, "init_seed": baseline.archive.INIT_SEEDS[pair], "gru_seed": run.SEEDS[pair],
              "archived_holdout_correct": int(hits.sum()), "archived_holdout_steps": int(hits.size),
              "archived_switch_correct": int(hits[switch].sum()), "archived_switch_steps": int(switch.sum()),
              "state_sha256": baseline.fingerprint(agent)}
    return agent, complete, reference, report


def train_pair(profile, pair, agent, prototypes, arrays, out):
    seed = run.SEEDS[pair]
    splits = [(arrays[f"{seed}_{name}_category"], arrays[f"{seed}_{name}_mask"])
              for name in ("train", "validation")]
    train, validation = [run.missing_examples(prototypes[cats], masks, WINDOW) for cats, masks in splits]
    fit_seconds = {}
    trace = []
    plain, task = VARIANTS
    stop = supplement.STOP if profile.epochs > 1 else None
    for observation, variant in (("shared", plain), ("partial", task), ("complete", task)):
        destination = out / f"seed-{seed}" / observation
        destination.mkdir(parents=True)
        losses = None if observation == "shared" else tuple(
            objective.classification_loss(agent.actor, cats.astype(np.int64), masks,
                                          hide_category=observation == "complete")
            for cats, masks in splits
        )
        start = perf_counter()
        _, rows = run.fit_gru(variant, train, validation, profile, pair, destination, stop=stop, task_losses=losses)
        fit_seconds[observation] = perf_counter() - start
        logs = list(objective.curves(observation, rows))
        write_csv(destination / "training.csv", logs)
        trace.extend(logs)
        print(f"seed={seed} {observation}/{variant.key}: epoch {rows[-1]['epoch']}, "
              f"selected={rows[-1]['selected_epoch']}, seconds={fit_seconds[observation]:.2f}", flush=True)
    return trace, fit_seconds


def load_compensators(root, seed):
    directory = root / f"seed-{seed}"
    plain, task = VARIANTS
    common, _ = objective.frozen_gru(directory / "shared" / "gru.pt", plain)
    return {
        observation: (common, objective.frozen_gru(directory / observation / "task_gru.pt", task)[0])
        for observation in OBSERVATIONS
    }


def evaluate_pair(agent, prototypes, reference, categories, masks, predictions, models, seed):
    """Record each test choice, probability of the correct desk, and feature MSE."""
    complete = prototypes[categories]
    correct = CORRECT_DESK[categories]
    full = reference[categories]
    shape = (len(OBSERVATIONS), len(SCENARIOS), len(METHODS), *categories.shape)
    trace = {"choice": np.empty(shape, dtype=np.uint8), "p_correct": np.empty(shape, dtype=np.float32),
             "mse": np.zeros(shape, dtype=np.float32)}
    for case, (mask, posterior) in enumerate(zip(masks, predictions, strict=True)):
        # The compensation functions receive only features at observed positions.
        visible = observe(np.where(mask[..., None], 0, complete), mask)
        common = {"zero": visible.values[mask], "locf": last_observed(visible)[mask],
                  "markov": (posterior @ prototypes).astype(np.float32)}
        if mask.any():
            common["gru"] = complete_with_gru(visible, models["partial"][0], WINDOW)[mask]
        for obs_index, observation in enumerate(OBSERVATIONS):
            labels = np.full(int(mask.sum()), -1) if observation == "complete" else categories[mask]
            features = common.copy()
            if mask.any():
                features["task_gru"] = complete_with_gru(visible, models[observation][1], WINDOW)[mask]
            for method_index, method in enumerate(METHODS):
                probabilities = full.copy()
                slot = (obs_index, case, method_index)
                if method != "full" and mask.any():
                    compensated = features[method]
                    probabilities[mask] = baseline.probabilities(agent, compensated, labels)
                    trace["mse"][slot][mask] = np.square(compensated - complete[mask]).mean(axis=-1)
                trace["choice"][slot] = probabilities.argmax(axis=-1)
                trace["p_correct"][slot] = np.take_along_axis(probabilities, correct[..., None], axis=-1)[..., 0]
    return trace, metrics_from_trace(trace, categories, masks, seed)


def metrics_from_trace(trace, categories, masks, seed):
    correct = CORRECT_DESK[categories]
    switch = track_fields(categories)["switched"]
    stay = ~switch
    stay[:, 0] = False
    rows = []
    for i, observation in enumerate(OBSERVATIONS):
        for j, (scenario, mask) in enumerate(zip(SCENARIOS, masks, strict=True)):
            visible = observe(np.zeros((*categories.shape, 1), dtype=np.float32), mask)
            no_history = mask & (visible.age > WINDOW)
            choices, probs, mse = (trace[name][i, j] for name in ("choice", "p_correct", "mse"))
            full_hits, zero_hits = choices[:2] == correct
            for k, method in enumerate(METHODS):
                row = run.collect_metrics(seed, scenario, method, correct, choices[k], probs[k], mse[k],
                                          mask, switch, stay, visible.age)
                hits = choices[k] == correct
                rows.append({"observation": observation, **row,
                             "missing_no_history_w8_steps": int(no_history.sum()),
                             "missing_with_history_reward": run.masked_mean(hits, mask & ~no_history),
                             "missing_without_history_reward": run.masked_mean(hits, no_history),
                             "missing_full_delta": run.masked_mean(hits.astype(int) - full_hits, mask),
                             "missing_zero_delta": run.masked_mean(hits.astype(int) - zero_hits, mask)})
    return rows


@torch.no_grad()
def duration_probe(models, prototypes, seed):
    """Change the observed run length with the latest category and gap fixed."""
    records = []
    count = len(CORRECT_DESK)
    for gap in (1, 2, 4):
        for age in (1, 3):
            cases = [(c, other) for c in range(count) for other in range(count) if other != c]
            path = np.full((len(cases), LENGTH), -1)
            positions = WINDOW - gap + np.arange(-2, 1)
            for row, (c, other) in enumerate(cases):
                path[row, positions] = [other, other, c] if age == 1 else [c, c, c]
            episode = np.arange(len(cases))
            step = np.full(len(cases), WINDOW)
            visible = observe(np.where(path[..., None] < 0, 0, prototypes[path]), path < 0)
            x, available = history(visible, WINDOW, episode, step)
            posterior = markov_posterior(visible_history(path, episode, step), step)
            c = np.asarray(cases)[:, 0]
            centroid = (prototypes.sum(axis=0) - prototypes[c]) / (count - 1)
            axis = prototypes[c] - centroid
            for observation, (plain, task) in models.items():
                for method, prediction in (("gru", plain(x, available).numpy()),
                                           ("task_gru", task(x, available).numpy()),
                                           ("markov", posterior @ prototypes)):
                    persistence = ((prediction - centroid) * axis).sum(axis=1) / np.square(axis).sum(axis=1)
                    for case, value in zip(cases, persistence, strict=True):
                        records.append({"seed": seed, "observation": observation, "method": method,
                                        "gap": gap, "age": age, "last_category": case[0],
                                        "other_category": case[1], "persistence_projection": float(value)})
    return records


def aggregate(rows):
    positive = [r for r in rows if r["rate"] > 0]
    groups = {
        "overall": ("observation", "method"),
        "rates": ("observation", "rate", "method"),
        "lengths": ("observation", "mode", "block", "method"),
    }
    tables = {"metrics_by_seed": rows, "conditions": run.summarize(
        rows, ("observation", "scenario", "mode", "rate", "block", "method"), RATES_SCORED)}
    for name, keys in groups.items():
        by_seed = (*keys, "seed")
        grouped = {}
        for row in positive:
            grouped.setdefault(tuple(row[k] for k in by_seed), []).append(row)
        cases = []
        for key, group in grouped.items():
            case = {**dict(zip(by_seed, key, strict=True)), "conditions": len(group)}
            for metric in RATES_SCORED:
                eligible = [r[metric] for r in group if r[metric] is not None]
                case[metric] = float(np.mean(eligible)) if eligible else None
            cases.append(case)
        tables[f"{name}_by_seed"] = cases
        tables[name] = run.summarize(cases, keys, RATES_SCORED)
    pairs = {(r["observation"], r["seed"], r["method"]): r for r in tables["overall_by_seed"]}
    changes = []
    for observation in OBSERVATIONS:
        for seed in sorted({r["seed"] for r in rows}):
            for method in ("gru", "task_gru"):
                current = pairs[observation, seed, method]
                for comparator in ("zero", "locf", "markov", *(("gru",) if method == "task_gru" else ())):
                    earlier = pairs[observation, seed, comparator]
                    changes.append({"observation": observation, "seed": seed, "method": method,
                                    "comparator": comparator,
                                    **{key: current[key] - earlier[key] for key in PAIRED_METRICS}})
    tables["paired_by_seed"] = changes
    tables["paired"] = run.summarize(changes, ("observation", "method", "comparator"), PAIRED_METRICS)
    return tables


def execute(profile_name, output):
    profile = PROFILES[profile_name]
    start = perf_counter()
    metadata, locked, holdout, keep, earlier = archive_inputs()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Select an empty run folder")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arrays, splits = dataset(profile, holdout, keep, earlier)
    np.savez_compressed(output / "trajectories_and_masks.npz", **arrays)
    run.write_json(output / "config.json", {
        "scope": "synthetic office tickets",
        "argv": shlex.join(sys.argv),
        "profile": profile_name,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"python": platform.python_version(), **{k: version(k) for k in ("torch", "numpy", "matplotlib")}},
        "baseline_files_sha256": locked, "baseline_pairs": metadata["train_pairs"],
        "baseline_episodes": metadata["train_episodes"], "baseline_update_interval": metadata["update_interval"],
        "flow": FLOW, "transition": FLOW_TABLE, "observation": OBSERVATIONS, "statistics": "paired fit seed; sample SD",
        "methods": METHODS, "scenarios": [asdict(s) for s in SCENARIOS], "splits": splits,
        "gru": {**asdict(profile), "lr": run.LEARNING_RATE, "hidden": run.HIDDEN, "window": WINDOW,
                "variants": [asdict(v) for v in VARIANTS], "early_stop": asdict(supplement.STOP),
                "select": "minimum train-independent validation objective",
                "task_loss": "feature MSE + correct department cross-entropy (weight 1 each)"},
        "raw_trace_axes": ["observation", "scenario", "method", "test schedule/episode", "step"],
        "analytic": "Bayesian category/age filter with an eight-step lookback, posterior mean CNN feature",
    })
    fitting, trace, frozen = {}, [], {}
    for pair in profile.pairs:
        agent, prototypes, reference, record = frozen_policy(pair, holdout)
        seed = run.SEEDS[pair]
        rows, times = train_pair(profile, pair, agent, prototypes, arrays, output)
        if baseline.fingerprint(agent) != record["state_sha256"]:
            raise RuntimeError("A frozen CPPO parameter or normalization buffer changed")
        fitting[str(seed)] = times
        trace.extend(rows)
        frozen[seed] = (agent, prototypes, reference, record)
    write_csv(output / "training.csv", trace)
    test_start = perf_counter()
    categories = np.tile(arrays["test_category"], (TEST_REPEATS, 1))
    masks = arrays["test_mask"]
    predictions, calibration = analytic_evidence(categories, masks)
    write_csv(output / "analytic_calibration.csv", calibration)
    np.savez_compressed(output / "analytic_posteriors.npz",
                        **{s.key: q for s, q in zip(SCENARIOS, predictions, strict=True)})
    metrics, probes, audits = [], [], []
    for seed, (agent, prototypes, reference, record) in frozen.items():
        models = load_compensators(output, seed)
        raw, rows = evaluate_pair(agent, prototypes, reference, categories, masks, predictions, models, seed)
        np.savez_compressed(output / f"seed-{seed}" / "test_steps.npz", **raw)
        probes.extend(duration_probe(models, prototypes, seed))
        metrics.extend(rows)
        record["frozen_state_unchanged"] = baseline.fingerprint(agent) == record["state_sha256"]
        if not record["frozen_state_unchanged"]:
            raise RuntimeError("A frozen policy changed during test")
        audits.append(record)
        print(f"seed={seed}: archived test scores for {len(SCENARIOS)} conditions × {len(OBSERVATIONS)} observations",
              flush=True)
    for name, rows in aggregate(metrics).items():
        write_csv(output / f"{name}.csv", rows)
    write_csv(output / "duration_probe.csv", probes)
    run.write_json(output / "audit.json", {"frozen": audits, "fitting_seconds": fitting,
                                         "test_and_reporting_seconds": perf_counter() - test_start,
                                         "elapsed_seconds": perf_counter() - start})
    print(f"Saved {len(metrics)} condition rows in {perf_counter() - start:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    execute(args.profile, args.output_dir)


if __name__ == "__main__":
    main()
