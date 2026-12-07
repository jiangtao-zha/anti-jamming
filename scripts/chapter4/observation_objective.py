"""Compare observation redundancy and training objectives on archived office-ticket trajectories."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from scripts.benchmark_ticket_routing import CORRECT_DESK, write_csv
from scripts.chapter4 import baseline, run, supplement
from scripts.chapter4.missing import VARIANTS, TicketGRU


BUDGET, INTERVAL = 1000, 8
OBSERVATIONS = ("partial", "complete")
ORIGINAL = next(v for v in VARIANTS if v.key == "gru")
TASK_AWARE = replace(ORIGINAL, key="task_gru")
COMPENSATORS = (ORIGINAL, TASK_AWARE)
METHODS = ("full", "zero", "locf", *(v.key for v in COMPENSATORS))
REFERENCE = Path("results/chapter4/supplement/formal")
SPLIT_ROOT = Path("results/chapter4/formal")
METRICS = ("reward", "missing_reward", "missing_mse", "expected_reward", "episode_reward",
           "observed_reward", "missing_switch_reward", "missing_stay_reward")
CURVE_FIELDS = ("seed", "method", "window", "epoch", "train_examples", "validation_examples",
                "train_mse", "validation_mse", "train_task_loss", "validation_task_loss",
                "train_loss", "validation_loss", "selected_epoch", "stop_reason")


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def trial_path(root, observation, seed):
    return root / observation / f"seed-{seed}"


def frozen_gru(path, variant):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["variant"] != asdict(variant):
        raise ValueError(f"Unexpected GRU architecture in {path}")
    model = TicketGRU(saved["dimension"], variant, saved["hidden"])
    model.load_state_dict(saved["weights"])
    return model.eval().requires_grad_(False), int(saved["epoch"])


def masked_decision_data(categories, masks, *, hide_category):
    """Use hidden labels as supervision only, in the order of missing_examples."""
    actual = np.concatenate([categories[mask] for mask in masks[1:]])
    available = np.full_like(actual, -1) if hide_category else actual
    return baseline.category_codes(available), torch.from_numpy(CORRECT_DESK[actual])


def classification_loss(actor, categories, masks, *, hide_category):
    if actor.training or any(parameter.requires_grad for parameter in actor.parameters()):
        raise ValueError("The ticket classifier must be frozen")
    labels, correct_desk = masked_decision_data(categories, masks, hide_category=hide_category)

    def loss(features, batch):
        distribution, _, _ = actor(torch.cat((features, labels[batch]), dim=1))
        return -distribution.log_prob(correct_desk[batch]).mean()

    return loss


@torch.no_grad()
def score_validation(model, examples, decision_loss, batch_size):
    x, available, truth = examples
    squared_error, class_error = 0.0, 0.0
    for index in range(0, len(truth), batch_size):
        batch = slice(index, index + batch_size)
        predicted = model(x[batch], available[batch])
        size = len(predicted)
        squared_error += (predicted - truth[batch]).square().mean().item() * size
        class_error += decision_loss(predicted, batch).item() * size
    return squared_error / len(truth), class_error / len(truth)


def curves(observation, rows):
    for row in rows:
        record = {"observation": observation, **{key: row.get(key) for key in CURVE_FIELDS}}
        if row["method"] == ORIGINAL.key:
            record["train_loss"] = row["train_mse"]
            record["validation_loss"] = row["validation_mse"]
        yield record


def mean_cases(rows, group, *, include_zero=False):
    grouped = {}
    for row in rows:
        if include_zero or row["rate"]:
            key = tuple(row[item] for item in group)
            grouped.setdefault(key, []).append(row)
    output = []
    for key, records in grouped.items():
        metrics = {}
        for metric in METRICS:
            values = [row[metric] for row in records if row[metric] is not None]
            metrics[metric] = float(np.mean(values)) if values else None
        output.append({**dict(zip(group, key, strict=True)), "conditions": len(records), **metrics})
    return output


def paired(rows):
    pairs = {(r["observation"], r["seed"], r["method"]): r for r in rows}

    def change(new, ref, comparison):
        return {"comparison": comparison, "observation": new["observation"],
                "reference_observation": ref["observation"], "seed": new["seed"],
                "method": new["method"], "reference_method": ref["method"],
                **{f"{key}_delta": new[key] - ref[key] for key in METRICS}}

    result = []
    for row in rows:
        observation, seed, method = (row[k] for k in ("observation", "seed", "method"))
        if observation == "complete":
            result.append(change(row, pairs["partial", seed, method], "hide_category"))
        if method in (ORIGINAL.key, TASK_AWARE.key):
            references = ("zero", "locf", ORIGINAL.key) if method == TASK_AWARE.key else ("zero", "locf")
            for ref in references:
                result.append(change(row, pairs[observation, seed, ref], "compare_methods"))
    return result


def write_tables(root, rows, trace, validations, audit):
    by_seed = mean_cases(rows, ("observation", "seed", "method"))
    by_rate = mean_cases(rows, ("observation", "seed", "rate", "method"), include_zero=True)
    changes = paired(by_seed)
    write_csv(root / "metrics_by_seed.csv", rows)
    write_csv(root / "condition_summary.csv", run.summarize(
        rows, ("observation", "scenario", "mode", "rate", "block", "method"), METRICS))
    write_csv(root / "overall_by_seed.csv", by_seed)
    write_csv(root / "summary.csv", run.summarize(by_seed, ("observation", "method"), METRICS))
    write_csv(root / "rate_summary.csv", run.summarize(by_rate, ("observation", "rate", "method"), METRICS))
    write_csv(root / "paired_by_seed.csv", changes)
    write_csv(root / "paired_summary.csv", run.summarize(
        changes, ("comparison", "observation", "reference_observation", "method", "reference_method"),
        tuple(f"{m}_delta" for m in METRICS)))
    write_csv(root / "training.csv", trace)
    write_csv(root / "selected_validation.csv", validations)
    run.write_json(root / "verification.json", audit)


def reference_inputs(pairs):
    banks, masks, hashes = supplement.fixed_banks(SPLIT_ROOT, pairs)
    config = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8"))
    archive = {}
    for audit in json.loads((REFERENCE / "verification.json").read_text(encoding="utf-8")):
        if audit["episodes"] == BUDGET and audit["interval"] == INTERVAL:
            archive[audit["pair"]] = audit
    records = {}
    for pair in pairs:
        seed = run.SEEDS[pair]
        folder = supplement.trial_dir(REFERENCE, BUDGET, INTERVAL, seed)
        if archive[pair]["seed"] != seed or hashes[str(seed)] != config["archived_split_sha256"][str(seed)]:
            raise RuntimeError(f"Archived seed or split mismatch for {seed}")
        files = (SPLIT_ROOT / f"seed-{seed}" / "trajectories_and_masks.npz",
                 *(folder / name for name in ("complete_cppo.pt", "gru.pt", "gru_training.csv")))
        records[seed] = {file.as_posix(): file_sha(file) for file in files}
    return banks, masks, config, archive, records


def check_original_metrics(metrics, prior, observation):
    """Reproduce the already reported partial-observation control scores."""
    if observation != "partial":
        return
    for row in metrics:
        if row["method"] == TASK_AWARE.key:
            continue
        old = prior[row["seed"], row["scenario"], row["method"]]
        for key in METRICS:
            if row[key] is None:
                assert old[key] == "", (row["scenario"], key)
            else:
                np.testing.assert_allclose(row[key], float(old[key]), rtol=0, atol=1e-9,
                                           err_msg=f"Archived partial check: {row['seed']}/{row['method']}/{key}")


def execute(profile_name, root):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Select an empty output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pairs = run.PROFILES["formal"].pairs if profile_name == "formal" else (0,)
    banks, masks, archived_cfg, audits, input_files = reference_inputs(pairs)
    cfg = archived_cfg["gru"]
    if (cfg["window"], cfg["hidden"], cfg["learning_rate"]) != (ORIGINAL.window, run.HIDDEN, run.LEARNING_RATE):
        raise ValueError("The study must reuse the archived GRU architecture and learning rate")
    epochs = cfg["max_epochs"] if profile_name == "formal" else 1
    profile = replace(run.PROFILES["formal"], pairs=pairs, ppo_episodes=BUDGET,
                      epochs=epochs, batch_size=cfg["batch_size"])
    stop = run.ValidationStop(cfg["min_epochs"], cfg["patience"], cfg["relative_improvement"])
    run.write_json(root / "config.json", {
        "benchmark": "office ticket routing", "profile": profile_name,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "ppo_episodes": BUDGET, "ppo_update_interval": INTERVAL, "seed_pairs": list(pairs),
        "seed_ids": [run.SEEDS[p] for p in pairs], "methods": METHODS, "observation": OBSERVATIONS,
        "scenarios": [asdict(s) for s in run.SCENARIOS],
        "gru": {**cfg, "max_epochs": epochs, "objective": "feature_mse + correct_desk_cross_entropy",
                "feature_coefficient": 1.0, "classification_coefficient": 1.0},
        "archived_inputs_sha256": input_files, "torch": str(torch.__version__), "numpy": np.__version__,
        "slices": "use all archived training, validation and testing episodes for each chosen seed",
        "checkpoint_selection": "minimum validation objective; no test-based selection",
    })
    prior = {(int(r["seed"]), r["scenario"], r["method"]): r for r in
             supplement.read_csv(REFERENCE / "metrics_by_seed.csv")
             if int(r["episodes"]) == BUDGET and int(r["interval"]) == INTERVAL and r["method"] in METHODS}
    rows, trace, validation, proof = [], [], [], []
    for pair in pairs:
        seed = run.SEEDS[pair]
        archived = supplement.trial_dir(REFERENCE, BUDGET, INTERVAL, seed)
        ppo = baseline.load_frozen(archived / "complete_cppo.pt", pair)
        digest = baseline.fingerprint(ppo)
        if digest != audits[pair]["frozen_weights_sha256"]:
            raise RuntimeError(f"Archived CPPO fingerprint mismatch for {seed}")
        complete = baseline.complete_prototypes(ppo)
        original, best_original = frozen_gru(archived / "gru.pt", ORIGINAL)
        previous_rows = supplement.read_csv(archived / "gru_training.csv")
        previous_val = next(float(r["validation_mse"]) for r in previous_rows if int(r["epoch"]) == best_original)
        trace.extend(curves("shared", previous_rows))
        fit_set, val_set = (run.missing_examples(complete[banks[pair][split]], masks[pair][split], ORIGINAL.window)
                            for split in ("train", "validation"))
        for observation in OBSERVATIONS:
            destination = trial_path(root, observation, seed)
            destination.mkdir(parents=True)
            hide_category = observation == "complete"
            task_losses = tuple(classification_loss(ppo.actor, banks[pair][split], masks[pair][split],
                                                    hide_category=hide_category)
                                for split in ("train", "validation"))
            task, fit_rows = run.fit_gru(TASK_AWARE, fit_set, val_set, profile, pair, destination,
                                         stop=stop if profile_name == "formal" else None, task_losses=task_losses)
            trace.extend(curves(observation, fit_rows))
            models = {ORIGINAL.key: original, TASK_AWARE.key: task}
            for key, model in models.items():
                mse, ce = score_validation(model, val_set, task_losses[1], cfg["batch_size"])
                if key == ORIGINAL.key:
                    np.testing.assert_allclose(mse, previous_val, rtol=0, atol=1e-9)
                validation.append({"seed": seed, "observation": observation, "method": key,
                                   "validation_mse": mse, "validation_task_loss": ce,
                                   "selected_epoch": best_original if key == ORIGINAL.key else fit_rows[-1]["selected_epoch"]})
            results = run.evaluate(ppo, complete, banks[pair]["test"], masks[pair]["test"], models,
                                   seed, destination, variants=COMPENSATORS, hide_category=hide_category)
            check_original_metrics(results, prior, observation)
            rows.extend({"observation": observation, **item} for item in results)
            frozen = baseline.fingerprint(ppo) == digest
            if not frozen:
                raise RuntimeError("Frozen CPPO parameter or normalization buffer changed")
            proof.append({"seed": seed, "pair": pair, "observation": observation,
                          "reference_weights_sha256": digest, "frozen_weights_unchanged": frozen,
                          "zero_missing_bitwise_equal": True, "observed_bitwise_equal": True,
                          "archived_partial_controls_matched": observation == "partial",
                          "task_stop_reason": fit_rows[-1].get("stop_reason", "smoke"),
                          "task_epochs": fit_rows[-1]["epoch"], "task_selected_epoch": fit_rows[-1]["selected_epoch"]})
            print(f"Seed {seed}, {observation}: task GRU selected {fit_rows[-1]['selected_epoch']} "
                  f"of {fit_rows[-1]['epoch']} epochs, fixed holdout complete", flush=True)
    write_tables(root, rows, trace, validation, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="formal", choices=("smoke", "formal"))
    parser.add_argument("--output-dir", required=True, type=Path)
    options = parser.parse_args()
    execute(options.profile, options.output_dir)
