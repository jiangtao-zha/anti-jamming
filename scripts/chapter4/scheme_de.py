"""Replay the Chapter 4 office GRU controls on the fixed D and E kernels."""

import argparse
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, write_csv
from scripts.chapter4 import baseline, office_dynamics_de as dynamics, run, scheme_c as study, supplement
from scripts.chapter4 import verify_scheme_c as controls
from scripts.chapter4.observation_objective import file_sha


ENVIRONMENTS = ("D", "E")
C_BANK = Path("results/chapter4/scheme_c/formal/trajectories_and_masks.npz")
TEST_EPISODES = 191
TEST_ENTROPY = (90619, 3, 3041)


def dataset(model, profile):
    states = dynamics.sample_states(model, TEST_ENTROPY, TEST_EPISODES, LENGTH)
    masks, mask_keys = study.masks_for((TEST_EPISODES * study.TEST_REPEATS, LENGTH), [study.TEST_MASK_SEED])
    with np.load(C_BANK, allow_pickle=False) as prior:
        np.testing.assert_array_equal(masks, prior["test_mask"])
    arrays = {"test_state": states, "test_category": model.category[states].astype(np.uint8), "test_mask": masks}
    provenance = {"test": {"path_entropy": TEST_ENTROPY, "episodes": TEST_EPISODES,
                           "mask_schedule_repeats": study.TEST_REPEATS, "mask_entropy": mask_keys}}
    for pair in profile.pairs:
        seed = run.SEEDS[pair]
        provenance[str(seed)] = {}
        for index, (name, count) in enumerate(zip(("train", "validation"), profile.split_episodes, strict=True), start=1):
            path_entropy = [seed, index, 3041]
            generated = dynamics.sample_states(model, path_entropy, count, LENGTH)
            masks, keys = study.masks_for(generated.shape, [seed, index, 3042])
            prefix = f"{seed}_{name}"
            arrays[f"{prefix}_state"] = generated
            arrays[f"{prefix}_category"] = model.category[generated].astype(np.uint8)
            arrays[f"{prefix}_mask"] = masks
            provenance[str(seed)][name] = {"episodes": count, "path_entropy": path_entropy, "mask_entropy": keys}
    return arrays, provenance


def analytic(model, test, masks):
    predict = partial(study.markov_posterior, transition=model.matrix, clock_prior=model.clock_prior(LENGTH))
    return study.analytic_evidence(test, masks, predict=predict)


def flip_context_rows(raw, categories, masks, predictions, seed):
    """Score the observed histories that strictly favor leaving the latest category."""
    records = []
    for case, (scenario, mask, q) in enumerate(zip(study.SCENARIOS, masks, predictions, strict=True)):
        e, t = np.nonzero(mask)
        old_time = np.maximum(t - 1, 0)
        latest = categories[e, old_time]
        eligible = (t > 0) & ~mask[e, old_time]
        favors_move = eligible & (q.max(axis=1) > q[np.arange(len(t)), latest] + 1e-12)
        for i, observation in enumerate(study.OBSERVATIONS):
            for j, method in enumerate(study.METHODS):
                decision = raw["choice"][i, case, j, e, t]
                true_desk = CORRECT_DESK[categories[e, t]]
                records.append({"seed": seed, "observation": observation, "scenario": scenario.key,
                                "method": method, "eligible_steps": int(eligible.sum()),
                                "history_favors_move": int(favors_move.sum()),
                                "switches_on_those_steps": int((favors_move & (categories[e, t] != latest)).sum()),
                                "correct_on_those_steps": int((favors_move & (decision == true_desk)).sum())})
    return records


def run_environment(model, profile, frozen, directory):
    started = perf_counter()
    directory.mkdir()
    arrays, provenance = dataset(model, profile)
    np.savez_compressed(directory / "trajectories_and_masks.npz", **arrays)
    run.write_json(directory / "environment.json", {
        "name": model.name, "phase": model.phase_name, "states": model.states.tolist(),
        "matrix": model.matrix.tolist(), "initial": model.initial.tolist(),
        "balance": dynamics.check_kernel(model), "splits": provenance,
        "path_policy": "independent split entropies; retain naturally identical category sequences",
    })
    trace, times = [], {}
    for pair, (agent, prototypes, _, record) in zip(profile.pairs, frozen, strict=True):
        seed = run.SEEDS[pair]
        print(f"Training {model.name}, GRU seed {seed}", flush=True)
        rows, times[str(seed)] = study.train_pair(profile, pair, agent, prototypes, arrays, directory)
        controls.require(baseline.fingerprint(agent) == record["state_sha256"], "Frozen CPPO changed during training")
        trace.extend(rows)
    write_csv(directory / "training.csv", trace)

    test = np.tile(arrays["test_category"], (study.TEST_REPEATS, 1))
    masks = arrays["test_mask"]
    predictions, calibration = analytic(model, test, masks)
    np.savez_compressed(directory / "analytic_posteriors.npz",
                        **{s.key: q for s, q in zip(study.SCENARIOS, predictions, strict=True)})
    write_csv(directory / "analytic_calibration.csv", calibration)
    rows, flips = [], []
    for pair, (agent, prototypes, reference, record) in zip(profile.pairs, frozen, strict=True):
        seed = run.SEEDS[pair]
        models = study.load_compensators(directory, seed)
        raw, metrics = study.evaluate_pair(agent, prototypes, reference, test, masks, predictions, models, seed)
        controls.require(baseline.fingerprint(agent) == record["state_sha256"], "Frozen CPPO changed during replay")
        np.savez_compressed(directory / f"seed-{seed}" / "test_steps.npz", **raw)
        rows.extend(metrics)
        flips.extend(flip_context_rows(raw, test, masks, predictions, seed))
    for name, records in study.aggregate(rows).items():
        write_csv(directory / f"{name}.csv", records)
    write_csv(directory / "history_flip_context.csv", flips)
    elapsed = perf_counter() - started
    print(f"{model.name}: saved {len(rows)} condition rows in {elapsed:.2f}s", flush=True)
    return {"elapsed_seconds": elapsed, "fitting_seconds": times}


def execute(profile_name, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Select an empty D/E output directory")
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    profile = study.PROFILES[profile_name]
    metadata, hashes, holdout, _, _ = study.archive_inputs()
    frozen = [study.frozen_policy(pair, holdout) for pair in profile.pairs]
    run.write_json(output / "config.json", {
        "scope": "synthetic office tickets", "argv": shlex.join(sys.argv), "profile": profile_name,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"python": platform.python_version(), **{k: version(k) for k in ("torch", "numpy", "matplotlib")}},
        "baseline_files_sha256": hashes, "baseline_train_episodes": metadata["train_episodes"],
        "baseline_update_interval": metadata["update_interval"], "C_mask_source_sha256": file_sha(C_BANK),
        "frozen_policies": [record for _, _, _, record in frozen], "environments": ENVIRONMENTS,
        "observation": study.OBSERVATIONS, "methods": study.METHODS, "scenarios": [asdict(s) for s in study.SCENARIOS],
        "gru": {**asdict(profile), "window": study.WINDOW, "hidden": run.HIDDEN, "learning_rate": run.LEARNING_RATE,
                "variant": [asdict(v) for v in study.VARIANTS], "stop": asdict(supplement.STOP),
                "selection": "minimum validation objective", "task_objective": "MSE + department CE with unit weights"},
        "raw_trace_axes": ["observation", "scenario", "method", "mask schedule/episode", "step"],
        "evaluation": "shared masks and fixed CPPO policies; posterior mean frozen feature for analytic predictor",
    })
    audits = {name: run_environment(dynamics.kernel(name), profile, frozen, output / name) for name in ENVIRONMENTS}
    run.write_json(output / "timing.json", {**audits, "total_seconds": perf_counter() - started})


def verify_dynamics(directory):
    packed = study.read_json(directory / "dynamics.json")["reports"]
    records = supplement.read_csv(directory / "history_prediction.csv")
    durations = supplement.read_csv(directory / "run_lengths.csv")
    transitions = supplement.read_csv(directory / "empirical_transitions.csv")
    with np.load(directory / "stationary_states.npz", allow_pickle=False) as raw:
        for name in dynamics.ENVIRONMENTS:
            model = dynamics.kernel(name)
            np.testing.assert_array_equal(packed[name]["matrix"], model.matrix)
            proof = dynamics.check_kernel(model)
            np.testing.assert_allclose(packed[name]["stationary"], proof["stationary"], atol=1e-14, rtol=0)
            paths = {}
            for split, (episodes, length, entropy) in dynamics.STATIONARY_BANKS.items():
                states = raw[f"{name}_{split}"]
                np.testing.assert_array_equal(states, dynamics.sample_states(model, entropy, episodes, length,
                                                                            stationary=True))
                paths[split] = model.category[states]
            test = paths["test"]
            np.testing.assert_allclose(packed[name]["empirical_switch_rate"], (test[:, 1:] != test[:, :-1]).mean(),
                                       atol=1e-14, rtol=0)
            duration_rows, counts = dynamics.duration_rows(model, test)
            for field, value in counts.items():
                np.testing.assert_allclose(packed[name][field], value, atol=1e-13, rtol=0)
            for a, b in zip([r for r in durations if r["environment"] == name], duration_rows, strict=True):
                controls.require(a["length"] == str(b["length"]), "Archived run-length bin differs")
                for field in ("theory", "simulated"):
                    np.testing.assert_allclose(float(a[field]), b[field], atol=1e-13, rtol=0)
            for row in (r for r in transitions if r["environment"] == name):
                source, target = int(row["from_category"]), int(row["to_category"])
                old = test[:, :-1] == source
                hits = int((old & (test[:, 1:] == target)).sum())
                controls.require(hits == int(row["count"]), "Archived transition count differs")
                np.testing.assert_allclose(float(row["empirical_conditional"]), hits / old.sum(), atol=1e-13, rtol=0)
            archived = [row for row in records if row["environment"] == name]
            derived = dynamics.prediction_rows(model, paths["frequency_fit"], test)
            for a, b in zip(archived, derived, strict=True):
                for field, value in b.items():
                    if isinstance(value, float):
                        np.testing.assert_allclose(float(a[field]), value, atol=1e-13, rtol=0)
                    else:
                        controls.require(a[field] == str(value), "Stationary predictor label or count mismatch")


def verify_one(root, profile, frozen, model):
    arrays, _ = dataset(model, profile)
    with np.load(root / "trajectories_and_masks.npz", allow_pickle=False) as saved:
        controls.require(set(saved.files) == set(arrays), "Track or mask inventory differs")
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], value)
            if name.endswith("_mask"):
                controls.verify_masks(value)
    test = np.tile(arrays["test_category"], (study.TEST_REPEATS, 1))
    masks = arrays["test_mask"]
    predictions, _ = analytic(model, test, masks)
    with np.load(root / "analytic_posteriors.npz", allow_pickle=False) as archive:
        for scenario, q in zip(study.SCENARIOS, predictions, strict=True):
            np.testing.assert_allclose(archive[scenario.key], q, atol=1e-13, rtol=0)
            np.testing.assert_allclose(q.sum(axis=1), 1, atol=1e-13, rtol=0)
    metrics = supplement.read_csv(root / "metrics_by_seed.csv")
    flip_archive = supplement.read_csv(root / "history_flip_context.csv")
    result = []
    for pair, (agent, prototypes, reference, record) in zip(profile.pairs, frozen, strict=True):
        seed = run.SEEDS[pair]
        models = study.load_compensators(root, seed)
        replay, _ = study.evaluate_pair(agent, prototypes, reference, test, masks, predictions, models, seed)
        with np.load(root / f"seed-{seed}" / "test_steps.npz", allow_pickle=False) as archive:
            raw = dict(archive)
        np.testing.assert_array_equal(replay["choice"], raw["choice"])
        for field in ("p_correct", "mse"):
            np.testing.assert_allclose(replay[field], raw[field], atol=2e-7, rtol=0)
        by_case = {(r["observation"], r["scenario"], r["method"]): r for r in metrics if int(r["seed"]) == seed}
        controls.verify_metrics(raw, test, masks, by_case)
        selection = controls.verify_selection(root, seed, agent, prototypes, arrays)
        flips = flip_context_rows(raw, test, masks, predictions, seed)
        for a, b in zip([r for r in flip_archive if int(r["seed"]) == seed], flips, strict=True):
            controls.require(all(str(v) == a[k] for k, v in b.items()), "History flip context mismatch")
        controls.require(baseline.fingerprint(agent) == record["state_sha256"], "Frozen audit failed")
        result.append({"seed": seed, "score_entries": int(raw["choice"].size), "verified_checkpoints": selection,
                       "switch_after_visible_step": controls.switch_after_visible_step(raw, test, masks)})
    return result


def verify(output, stationary_output):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify_dynamics(stationary_output)
    config = study.read_json(output / "config.json")
    profile = study.PROFILES[config["profile"]]
    _, hashes, holdout, _, _ = study.archive_inputs()
    controls.require(hashes == config["baseline_files_sha256"], "Weights or simulator source differ")
    controls.require(file_sha(C_BANK) == config["C_mask_source_sha256"], "C mask archive differs")
    frozen = [study.frozen_policy(pair, holdout) for pair in profile.pairs]
    controls.require([r for _, _, _, r in frozen] == config["frozen_policies"], "Frozen scores differ")
    results = {name: verify_one(output / name, profile, frozen, dynamics.kernel(name)) for name in ENVIRONMENTS}
    return {"passed": True, "stationary_verified": dynamics.ENVIRONMENTS, "test_episodes": TEST_EPISODES,
            "mask_repeats": study.TEST_REPEATS, "environments": results, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    train = actions.add_parser("run")
    train.add_argument("--profile", required=True, choices=tuple(study.PROFILES))
    train.add_argument("output", type=Path)
    replay = actions.add_parser("verify")
    replay.add_argument("output", type=Path)
    replay.add_argument("--dynamics", required=True, type=Path)
    replay.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.profile, args.output)
    else:
        report = verify(args.output, args.dynamics)
        if args.report:
            run.write_json(args.report, report)
        print(f"PASS: C/D/E dynamics and {len(report['environments']['D'])} paired seeds per D/E environment; "
              f"{report['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
