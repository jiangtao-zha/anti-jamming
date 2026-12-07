"""Evaluate a causal residual feature GRU on fixed synthetic office-ticket data."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import sys
from time import perf_counter, perf_counter_ns, time

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS, write_csv
from scripts.chapter4 import baseline, observation_objective as reference, run, supplement
from scripts.chapter4.missing import TicketGRU, complete_with_gru, history, last_observed, observe


TASK_ID = "CH4-GRU-001"
RUN_ID = "gru-adaptation-001"
INPUT_VERSION = "e1eb10eb1e66d82ecf07565088d57b1ad8465150"
BASE_VERSION = "5a982f5"
PLAN_SHA256 = "9744ee91103c0d9cec44aaa22b58d9605d207f46e2c6695f870da9d12c941cfb"
PUBLISHED = Path("results/chapter4/observation_objective/formal")
METHODS = (*reference.METHODS, "residual_gru")
DIAGNOSTICS = ("posterior_mean", "posterior_map")
ALL_METHODS = (*METHODS, *DIAGNOSTICS)
ARMS = reference.OBSERVATIONS
VARIANT = replace(reference.ORIGINAL, key=METHODS[-1])
WINDOW = VARIANT.window
WARMUP, REPEATS = 64, 320
PAIR_PROFILES = {"smoke": (0,), "formal": run.PROFILES["formal"].pairs}
STOP = supplement.STOP
SPLIT_COUNTS = (100, 80, 160)
EXAMPLE_COUNTS = (8800, 7040, 14080)
FIRST, STAY, SWITCH = range(3)


class ResidualTicketGRU(TicketGRU):
    """Add the last valid W4 feature to the ordinary GRU's MSE prediction."""

    @staticmethod
    def anchor(inputs):
        features = inputs[..., :-2]
        valid = inputs[..., -2].bool()
        positions = torch.arange(inputs.size(1), device=inputs.device)
        latest = torch.where(valid, positions, -1).amax(dim=1)
        rows = torch.arange(inputs.size(0), device=inputs.device)
        return torch.where(latest[:, None] >= 0, features[rows, latest.clamp(min=0)], 0)

    def forward(self, inputs, available):
        return super().forward(inputs, available) + self.anchor(inputs)


def load_candidate(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["variant"] != asdict(VARIANT) or saved["hidden"] != run.HIDDEN:
        raise ValueError(f"Unexpected residual GRU architecture in {path}")
    model = ResidualTicketGRU(saved["dimension"], VARIANT, saved["hidden"])
    model.load_state_dict(saved["weights"])
    return model.eval().requires_grad_(False), int(saved["epoch"])


def environment():
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "numpy": np.__version__, "torch": str(torch.__version__), "os": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "device": "cpu",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "rss_peak_unit": "bytes" if sys.platform == "darwin" else "KiB"}


class Progress:
    def __init__(self, root, pairs, epochs):
        self.path = root / "progress.json"
        self.started = perf_counter()
        self.state = {"stage": "setup", "seed": None, "epoch": 0, "epochs_completed": 0,
                      "epochs_max": len(pairs) * epochs, "seeds_completed": 0, "seeds_total": len(pairs),
                      "methods_completed": 0, "methods_total": len(pairs) * len(ARMS) * len(METHODS),
                      "scenarios_completed": 0, "scenarios_total": len(pairs) * len(run.SCENARIOS),
                      "metrics": {}}
        self.update()

    def update(self, **fields):
        self.state.update(fields, elapsed_seconds=perf_counter() - self.started, updated_at=time())
        temp = self.path.with_suffix(".json.tmp")
        run.write_json(temp, self.state)
        temp.replace(self.path)

    def epoch(self, row):
        self.update(stage="training", seed=row["seed"], epoch=row["epoch"],
                    epochs_completed=self.state["epochs_completed"] + 1, metrics=row)
        print(f"seed={row['seed']} method={row['method']} epoch={row['epoch']} "
              f"examples={row['train_examples']}/{row['validation_examples']} "
              f"train_mse={row['train_mse']:.9g} validation_mse={row['validation_mse']:.9g} "
              f"best_epoch={row['selected_epoch']}", flush=True)

    def method(self, observation, seed, method, reward, missing_reward):
        self.update(stage="evaluation", methods_completed=self.state["methods_completed"] + 1,
                    metrics={"observation": observation, "seed": seed, "method": method,
                             "accuracy": reward, "missing_accuracy": missing_reward})
        print(f"seed={seed} observation={observation} method={method} "
              f"accuracy={reward:.6f} missing_accuracy={missing_reward:.6f}", flush=True)


def task_inputs(pairs):
    banks, masks, config, audit, files = reference.reference_inputs(pairs)
    archived_inputs = (reference.REFERENCE / "config.json", reference.REFERENCE / "verification.json",
                       PUBLISHED / "config.json", PUBLISHED / "verification.json",
                       PUBLISHED / "metrics_by_seed.csv")
    hashes = {path.as_posix(): reference.file_sha(path) for path in archived_inputs}
    for pair in pairs:
        seed = run.SEEDS[pair]
        for arm in ARMS:
            folder = reference.trial_path(PUBLISHED, arm, seed)
            path = folder / "task_gru.pt"
            files[seed][path.as_posix()] = reference.file_sha(path)
        for split, count, examples in zip(run.SPLITS, SPLIT_COUNTS, EXAMPLE_COUNTS, strict=True):
            if (banks[pair][split].shape != (count, LENGTH) or
                    masks[pair][split].shape != (len(run.SCENARIOS), count, LENGTH) or
                    np.count_nonzero(masks[pair][split]) != examples):
                raise ValueError(f"Unexpected archived shape or missing count for {seed}/{split}")
    expected = {"window": WINDOW, "hidden": run.HIDDEN, "learning_rate": run.LEARNING_RATE,
                "batch_size": 256, "max_epochs": 48, **asdict(STOP)}
    if any(config["gru"][key] != value for key, value in expected.items()):
        raise ValueError("The archived GRU fit settings differ from the approved protocol")
    return banks, masks, audit, {**hashes, **{path: sha for table in files.values() for path, sha in table.items()}}


def load_controls(pair, seed):
    folder = supplement.trial_dir(reference.REFERENCE, reference.BUDGET, reference.INTERVAL, seed)
    agent = baseline.load_frozen(folder / "complete_cppo.pt", pair)
    ordinary, ordinary_epoch = reference.frozen_gru(folder / "gru.pt", reference.ORIGINAL)
    task_aware = {arm: reference.frozen_gru(
        reference.trial_path(PUBLISHED, arm, seed) / "task_gru.pt", reference.TASK_AWARE) for arm in ARMS}
    epochs = {"gru": ordinary_epoch, "task_gru": {arm: result[1] for arm, result in task_aware.items()}}
    return agent, ordinary, {arm: result[0] for arm, result in task_aware.items()}, epochs


def prototype_audit(prototypes):
    distances = np.linalg.norm(prototypes[:, None] - prototypes[None], axis=2)
    smallest = float(distances[np.triu_indices(len(prototypes), k=1)].min())
    return {"unique_prototypes": int(len(np.unique(prototypes, axis=0))), "minimum_l2_distance": smallest,
            "prototype_labels": list(TICKETS), "diagnostic_history": "recent visible category labels"}


def analytical_fills(categories, prototypes, visible):
    """Apply the fixed Markov posterior to the most recent visible W4 position."""
    recent = np.take_along_axis(categories, visible.previous.clip(min=0), axis=1)
    recent = np.where(visible.previous >= 0, recent, -1)
    known = (recent >= 0) & (visible.age <= WINDOW)
    weight = np.where(known, (5 / 8) ** visible.age, 0.0)
    posterior = (1 - weight[..., None]) / len(TICKETS) + weight[..., None] * (
        recent[..., None] == np.arange(len(TICKETS))
    )
    posterior_mean = (posterior @ prototypes).astype(prototypes.dtype)
    posterior_map = prototypes[posterior.argmax(axis=-1)]
    values = {name: np.where(visible.missing[..., None], estimate, visible.values)
              for name, estimate in zip(DIAGNOSTICS, (posterior_mean, posterior_map), strict=True)}
    return values, recent, np.where(visible.missing, posterior.max(axis=-1), np.nan)


def record_method(raw, index, probs, features, complete, correct):
    raw["probabilities"][index] = probs
    raw["choice"][index] = probs.argmax(axis=-1)
    targets = correct[..., None]
    raw["p_correct"][index] = np.take_along_axis(probs, targets, axis=-1)[..., 0]
    without_correct = probs.copy()
    np.put_along_axis(without_correct, targets, -np.inf, axis=-1)
    raw["p_wrong"][index] = without_correct.max(axis=-1)
    raw["feature_mse"][index] = np.square(features - complete).mean(axis=-1, dtype=np.float64)


def evaluate_seed(agent, prototypes, categories, masks, ordinary, task_aware, candidate, on_scenario=None):
    """Record dense, indexed step data. Missing candidate features are stored once for both arms."""
    complete = prototypes[categories]
    correct = CORRECT_DESK[categories]
    transition = np.zeros_like(categories, dtype=np.uint8)
    transition[:, 1:] = np.where(categories[:, 1:] == categories[:, :-1], STAY, SWITCH)
    arms, scenarios, methods = len(ARMS), len(run.SCENARIOS), len(ALL_METHODS)
    shape = (arms, scenarios, methods, *categories.shape)
    raw = {"arm_ids": np.array(ARMS), "scenario_ids": np.array([s.key for s in run.SCENARIOS]),
           "method_ids": np.array(ALL_METHODS), "categories": categories, "correct_desk": correct,
           "transition": transition, "missing": masks, "history_age": np.empty(masks.shape, np.uint8),
           "recent_category": np.empty(masks.shape, np.int8), "anchor_step": np.empty(masks.shape, np.int8),
           "theoretical_map_probability": np.empty(masks.shape, np.float64),
           "observed_category": np.empty((arms, *masks.shape), dtype=np.int8),
           "probabilities": np.empty((*shape, len(DESKS)), np.float32), "choice": np.empty(shape, np.uint8),
           "p_correct": np.empty(shape, np.float32), "p_wrong": np.empty(shape, np.float32),
           "feature_mse": np.empty(shape, np.float64)}
    full = baseline.probabilities(agent, complete, categories)
    predicted = []
    for i, (scenario, missing) in enumerate(zip(run.SCENARIOS, masks, strict=True)):
        if missing.sum() != round(missing.size * scenario.rate):
            raise ValueError(f"Unexpected held-out mask quota for {scenario.key}")
        visible = observe(complete, missing)
        raw["history_age"][i] = visible.age
        raw["anchor_step"][i] = np.where(missing & (visible.age <= WINDOW), visible.previous, -1)
        diagnostic, raw["recent_category"][i], raw["theoretical_map_probability"][i] = (
            analytical_fills(categories, prototypes, visible)
        )
        residual = complete_with_gru(visible, candidate, WINDOW)
        predicted.append(residual[missing])
        shared = {"full": complete, "zero": visible.values, "locf": last_observed(visible),
                  "gru": complete_with_gru(visible, ordinary, WINDOW), "residual_gru": residual, **diagnostic}
        for a, arm in enumerate(ARMS):
            observed_categories = np.where(missing, -1, categories) if arm == "complete" else categories
            raw["observed_category"][a, i] = observed_categories
            filled = {**shared, "task_gru": complete_with_gru(visible, task_aware[arm], WINDOW)}
            for m, method in enumerate(ALL_METHODS):
                features = filled[method]
                np.testing.assert_array_equal(features[~missing], complete[~missing])
                probs = full if method == "full" else baseline.probabilities(agent, features, observed_categories)
                np.testing.assert_array_equal(probs[~missing], full[~missing])
                record_method(raw, (a, i, m), probs, features, complete, correct)
        if on_scenario is not None:
            on_scenario()
    raw["candidate_missing_features"] = np.concatenate(predicted)
    return raw


@torch.inference_mode()
def time_methods(agent, prototypes, categories, ordinary, task_aware, candidate, seed):
    """Benchmark a prepared single-query W4, including feature selection and Actor argmax."""
    e, t = np.array([0]), np.array([5])
    sample = categories[:1]
    features = prototypes[sample]
    rows = []
    for label, start in (("recent_two_missing", 3), ("window_empty", 1)):
        missing = np.zeros(sample.shape, dtype=np.bool_)
        missing[0, start:6] = True
        visible = observe(features, missing)
        recurrent = history(visible, WINDOW, e, t)
        latest = int(visible.previous[0, 5])
        source = torch.from_numpy(visible.values)
        true_values = torch.from_numpy(features[e, t])
        zero = torch.zeros_like(true_values)
        for arm in ARMS:
            actual_code = baseline.category_codes(sample[e, t])
            hidden_code = baseline.category_codes(np.array([-1])) if arm == "complete" else actual_code
            models = {"gru": ordinary, "task_gru": task_aware[arm], "residual_gru": candidate}
            for method in METHODS:
                model = models.get(method)
                code = actual_code if method == "full" else hidden_code

                def forward():
                    if model is not None:
                        signal = model(*recurrent)
                    elif method == "locf":
                        signal = source[:, latest] if latest >= 0 else zero
                    else:
                        signal = true_values if method == "full" else zero
                    return agent.actor(torch.cat((signal, code), dim=1))[0].probs.argmax(dim=1)

                for _ in range(WARMUP):
                    forward()
                parameters = sum(p.numel() for p in model.parameters()) if model is not None else 0
                # Keep allocation and record construction outside the timed region.
                times = np.empty(REPEATS, dtype=np.int64)
                for repetition in range(REPEATS):
                    before = perf_counter_ns()
                    forward()
                    times[repetition] = perf_counter_ns() - before
                rows.extend({"seed": seed, "observation": arm, "query": label, "method": method,
                             "episode": 0, "step": 5, "repetition": n, "parameters": parameters,
                             "latency_ns": int(elapsed)} for n, elapsed in enumerate(times))
    return rows


def file_manifest(root, paths):
    return {path.relative_to(root).as_posix(): reference.file_sha(path) for path in sorted(paths)}


def execute(profile_name, root, command):
    from scripts.chapter4 import gru_adaptation_metrics as metrics

    started = perf_counter()
    started_at = time()
    root.mkdir(parents=True, exist_ok=True)
    if any(path.name != "logs" for path in root.iterdir()):
        raise ValueError("Select a fresh output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pairs = PAIR_PROFILES[profile_name]
    epochs = 1 if profile_name == "smoke" else 48
    progress = Progress(root, pairs, epochs)
    banks, masks, archived, hashes = task_inputs(pairs)
    fit_profile = replace(run.PROFILES["formal"], pairs=pairs, ppo_episodes=reference.BUDGET, epochs=epochs)
    sources = ("scripts/chapter4/gru_adaptation.py", "scripts/chapter4/gru_adaptation_metrics.py",
               "scripts/chapter4/verify_gru_adaptation.py", "scripts/chapter4/run.py", "scripts/chapter4/missing.py",
               "scripts/chapter4/baseline.py", "scripts/chapter4/observation_objective.py",
               "scripts/chapter4/supplement.py", "scripts/benchmark_ticket_routing.py",
               "results/decision_training/office_600ep/run_project_models.py",
               "tests/test_chapter4_gru_adaptation.py")
    config = {
        "task_id": TASK_ID, "run_id": RUN_ID, "input_version": INPUT_VERSION,
        "implementation_base": BASE_VERSION, "producer": "executor/executor", "plan_sha256": PLAN_SHA256,
        "benchmark": "synthetic office ticket routing", "profile": profile_name, "command": command,
        "seeds": [run.SEEDS[pair] for pair in pairs], "methods": list(METHODS),
        "diagnostics": list(DIAGNOSTICS), "observations": list(ARMS), "scenarios": [asdict(s) for s in run.SCENARIOS],
        "split_episodes": dict(zip(run.SPLITS, SPLIT_COUNTS, strict=True)),
        "missing_examples": dict(zip(run.SPLITS, EXAMPLE_COUNTS, strict=True)),
        "ppo_episodes": reference.BUDGET, "ppo_update_interval": reference.INTERVAL,
        "checkpoint_selection": "Earliest epoch with minimum validation MSE. Test data used for scoring only.",
        "gru": {"variant": asdict(VARIANT), "hidden": run.HIDDEN, "objective": "feature_mse",
                "optimizer": "Adam", "learning_rate": run.LEARNING_RATE, "batch_size": fit_profile.batch_size,
                "max_epochs": epochs, "stop": asdict(STOP)},
        "latency": {"warmup": WARMUP, "repeats": REPEATS, "batch_size": 1,
                    "boundary": "Prepared feature or history through compensation, frozen Actor and argmax"},
        "raw_axes": {"probabilities": ["observation", "scenario", "method", "episode", "step", "desk"],
                     "candidate_missing_features": ["scenario-major missing position", "feature"]},
        "categories": list(TICKETS), "desks": list(DESKS), "archived_inputs_sha256": hashes,
        "source_sha256": {path: reference.file_sha(Path(path)) for path in sources}, "environment": environment(),
    }
    run.write_json(root / "config.json", config)
    timings = {"setup_seconds": perf_counter() - started, "seeds": []}
    fits, scenario_rows, group_rows, flip_rows, latency_rows, audits = [], [], [], [], [], []
    for pair in pairs:
        seed = run.SEEDS[pair]
        print(f"seed={seed} preparing archived office-ticket training and validation data", flush=True)
        progress.update(stage="preparing", seed=seed, epoch=0, metrics={})
        destination = root / f"seed-{seed}"
        destination.mkdir()
        stamp = perf_counter()
        agent, ordinary, task_aware, control_epochs = load_controls(pair, seed)
        before = baseline.fingerprint(agent)
        if before != archived[pair]["frozen_weights_sha256"]:
            raise ValueError(f"Archived frozen model fingerprint differs for {seed}")
        prototypes = baseline.complete_prototypes(agent)
        train, validation = (run.missing_examples(prototypes[banks[pair][split]], masks[pair][split], WINDOW)
                             for split in ("train", "validation"))
        preparation = perf_counter() - stamp
        stamp = perf_counter()
        epoch_boundaries = [stamp]

        def epoch_report(row):
            epoch_boundaries.append(perf_counter())
            progress.epoch({**row, "epoch_seconds": epoch_boundaries[-1] - epoch_boundaries[-2]})

        candidate, training = run.fit_gru(
            VARIANT, train, validation, fit_profile, pair, destination, stop=STOP,
            model_class=ResidualTicketGRU, on_epoch=epoch_report,
        )
        fit_seconds = perf_counter() - stamp
        for row, start, end in zip(training, epoch_boundaries[:-1], epoch_boundaries[1:], strict=True):
            row["epoch_seconds"] = end - start
        fits.extend(training)
        write_csv(root / "epochs.csv", fits)
        counts = [sum(p.numel() for p in model.parameters()) for model in (candidate, ordinary)]
        if counts != [36480, 36480]:
            raise ValueError(f"Unexpected compensation parameter counts {counts}")
        progress.update(stage="evaluation")
        stamp = perf_counter()
        holdout = banks[pair]["test"]
        raw = evaluate_seed(agent, prototypes, holdout, masks[pair]["test"], ordinary, task_aware, candidate,
                            lambda: progress.update(scenarios_completed=progress.state["scenarios_completed"] + 1))
        seed_rows, seed_groups, seed_flips = metrics.collect(seed, raw)
        archived_controls = metrics.check_archived(seed_rows)
        scenario_rows.extend(seed_rows)
        group_rows.extend(seed_groups)
        flip_rows.extend(seed_flips)
        for arm in ARMS:
            for method in METHODS:
                subset = [row for row in seed_rows if row["observation"] == arm and row["method"] == method
                          and row["rate"] > 0]
                progress.method(arm, seed, method, float(np.mean([r["reward"] for r in subset])),
                                float(np.mean([r["missing_reward"] for r in subset])))
        np.savez_compressed(destination / "raw_steps.npz", **raw)
        eval_seconds = perf_counter() - stamp
        progress.update(stage="latency")
        stamp = perf_counter()
        latency_rows.extend(time_methods(agent, prototypes, holdout, ordinary, task_aware, candidate, seed))
        latency_seconds = perf_counter() - stamp
        after = baseline.fingerprint(agent)
        frozen = all(not module.training and all(not p.requires_grad for p in module.parameters())
                     for module in (agent.feature_extractor, agent.actor, agent.critic))
        if before != after or not frozen:
            raise ValueError(f"Frozen office-ticket model changed for {seed}")
        audits.append({"seed": seed, "frozen_before_sha256": before, "frozen_after_sha256": after,
                       "frozen_eval_no_grad": frozen, "control_epochs": control_epochs,
                       "archived_controls": archived_controls,
                       "prototype_audit": prototype_audit(prototypes), "candidate_parameters": counts[0],
                       "candidate_epoch": training[-1]["selected_epoch"],
                       "candidate_sha256": reference.file_sha(destination / "residual_gru.pt"),
                       "time_rows": len(ARMS) * raw["missing"].size,
                       "actions": len(ARMS) * raw["missing"].size * len(METHODS),
                       "missing_per_arm": int(raw["missing"].sum())})
        timings["seeds"].append({"seed": seed, "prepare_seconds": preparation, "fit_seconds": fit_seconds,
                                 "epochs": len(training), "evaluation_seconds": eval_seconds,
                                 "latency_seconds": latency_seconds})
        progress.update(seeds_completed=progress.state["seeds_completed"] + 1)
    progress.update(stage="writing")
    stamp = perf_counter()
    metrics.write_tables(root, scenario_rows, group_rows, flip_rows, latency_rows)
    run.write_json(root / "audit.json", audits)
    timings.update({"table_seconds": perf_counter() - stamp, "started_at": started_at,
                    "elapsed_seconds": perf_counter() - started,
                    "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "peak_rss_unit": config["environment"]["rss_peak_unit"]})
    run.write_json(root / "runtime.json", timings)
    artifacts = [path for path in root.rglob("*") if path.is_file()
                 and path.name != "progress.json" and "logs" not in path.relative_to(root).parts]
    run.write_json(root / "manifest.json", file_manifest(root, artifacts))
    progress.update(stage="complete", metrics={"time_rows": sum(item["time_rows"] for item in audits),
                                                "actions": sum(item["actions"] for item in audits)})
    print(f"{profile_name} office-ticket evaluation complete in {perf_counter() - started:.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PAIR_PROFILES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    command = shlex.join([os.path.relpath(sys.executable), "-B", "-m", "scripts.chapter4.gru_adaptation", *sys.argv[1:]])
    execute(options.profile, options.output_dir, command)
