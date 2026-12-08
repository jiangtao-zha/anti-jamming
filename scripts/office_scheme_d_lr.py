"""Compare the sealed Scheme D cadence study with 18 new fits at LR 0.0001."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from shutil import copyfile
import shlex
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from rl_framework.config import Config
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import write_csv
from scripts.chapter4 import baseline
from scripts import office_scheme_d_3000ep as cadence


reference, replay, prior = cadence.reference, cadence.replay, cadence.prior
ARCHIVE = Path("results/workflow/office-d-3000-001/formal")
ARCHIVE_SHA = "e6ae84eb730e1806b265290ca141b7564c36c3ed0f6ed376b660914b2add2fce"
HIGH, LOW = 0.0003, 0.0001
RATES = (HIGH, LOW)
PHASE = cadence.PHASE
SOURCES = (*cadence.SOURCES, "scripts/office_scheme_d_lr.py")


def archived(name, inventory):
    key = Path(name).as_posix()
    return prior.checked_file(ARCHIVE / key, inventory[key])


def inputs():
    manifest = read_json(prior.checked_file(ARCHIVE / "manifest.json", ARCHIVE_SHA))
    require(manifest["stage"] == "formal", "Use the sealed 3000-episode comparison")
    inventory = manifest["files"]
    settings = read_json(archived("metadata.json", inventory))
    require(settings["train_episodes"] == PHASE * 3 and settings["intervals"] == list(cadence.INTERVALS)
            and settings["inherited_ppo_settings"]["ppo_parameters"]["lr"] == HIGH, "Unexpected baseline setup")
    replay.compare(settings["sources"], reference.file_hashes(Path.cwd(), cadence.SOURCES), "Locked cadence trainer")
    return settings, inventory


def low_config():
    # Inject only the configuration factory for the reused, archive-pinned fit.
    cfg = Config()
    require(cfg.lr == HIGH, "Unrecognized default learning rate")
    cfg.lr = LOW
    return cfg


def cadenced_fits(settings):
    for interval in settings["intervals"]:
        for pair in settings["train_pairs"]:
            for policy in reference.MODES:
                yield interval, tuple(pair), policy


def initial_state_checks(pairs, signals, labels):
    receipts = []
    for init, _ in pairs:
        for policy, mode in reference.MODES.items():
            base = reference.archive.make_agent(mode, signals, labels, init)
            with patch.object(reference.archive, "Config", low_config):
                low = reference.archive.make_agent(mode, signals, labels, init)
            sha = baseline.fingerprint(base)
            replay.compare(baseline.fingerprint(low), sha, "Identical initial parameters")
            replay.compare(low.optimizer.state_dict()["param_groups"],
                           [{**g, "lr": LOW} for g in base.optimizer.state_dict()["param_groups"]],
                           "Only optimizer LR changes at initialization")
            receipts.append({"policy": policy, "seed": init, "initial_model_sha256": sha,
                             "lr_before": HIGH, "lr_after": LOW, "optimizer_updates": 0})
    return receipts


def copy_input_paths(settings):
    return ["prototypes.npz", settings["holdout"]["path"],
            *(f"tracks/scheme-d--train-{p[1]}.npz" for p in settings["train_pairs"])]


def optimizer_groups(folder, policy):
    checkpoint = torch.load(folder / reference.CHECKPOINTS[policy], map_location="cpu", weights_only=True)
    return checkpoint["optimizer"]["param_groups"]


def check_lr_groups(output, settings, inventory, *, verify_low):
    receipts = []
    for interval, pair, policy in cadenced_fits(settings):
        source = cadence.fit_dir(ARCHIVE, interval, policy, pair[1])
        rel = source.relative_to(ARCHIVE)
        archived(rel / reference.CHECKPOINTS[policy], inventory)
        old = optimizer_groups(source, policy)
        require(all(g["lr"] == HIGH for g in old), f"Wrong archived effective LR in {source}")
        receipt = {"interval": interval, "policy": policy, "seed": pair[0], "archived_rates": [g["lr"] for g in old]}
        if verify_low:
            new = optimizer_groups(output / rel, policy)
            replay.compare(new, [{**g, "lr": LOW} for g in old], "Only Adam learning rate changed")
            receipt["new_rates"] = [g["lr"] for g in new]
        receipts.append(receipt)
    return receipts


def typed_rows(path):
    rows = replay.read_csv(path)
    integers = ("interval", "init_seed", "path_seed", "episode", "classes_correct")
    reals = ("overall", "stay", "switch", "reward_last100")
    return [row | {k: int(row[k]) for k in integers} | {k: float(row[k]) for k in reals}
            | ({"learning_rate": float(row["learning_rate"])} if "learning_rate" in row else {}) for row in rows]


def descriptives(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def compare_rates(rows):
    groups, late = [], []
    for rate in RATES:
        data = [r for r in rows if r["learning_rate"] == rate]
        stats = cadence.analyze(data, PHASE)
        for row in stats["checkpoints"]:
            matching = [r for r in data if all(r[k] == row[k] for k in ("interval", "policy", "episode"))]
            drops = [r["drop_from_sampled_peak"] for r in stats["late_seed_trajectories"]
                     if (r["interval"], r["policy"]) == (row["interval"], row["policy"])]
            groups.append({"learning_rate": rate, **row,
                           "minimum_seed_accuracy": min(r["overall"] for r in matching),
                           "end_accuracy_by_seed": {str(r["init_seed"]): r["overall"] for r in matching},
                           "late_peak_drop": descriptives(drops) if row["episode"] == 3 * PHASE else None,
                           "seeds_below_late_peak": sum(x > 1e-12 for x in drops) if row["episode"] == 3 * PHASE else None})
        late.extend({"learning_rate": rate, **r} for r in stats["late_seed_trajectories"])

    final = {(r["learning_rate"], r["interval"], r["policy"], r["init_seed"]): r
             for r in rows if r["episode"] == 3 * PHASE}
    seeds = sorted({key[-1] for key in final})
    lr_effect, advantage = [], []
    for interval in cadence.INTERVALS:
        for policy in reference.MODES:
            delta = [final[LOW, interval, policy, seed]["overall"] - final[HIGH, interval, policy, seed]["overall"]
                     for seed in seeds]
            lr_effect.append({"interval": interval, "policy": policy, "low_minus_archive": descriptives(delta),
                              "by_seed": dict(zip(map(str, seeds), delta, strict=True))})
        for rate in RATES:
            delta = [final[rate, interval, "CPPO", seed]["overall"] - final[rate, interval, "Standard PPO", seed]["overall"]
                     for seed in seeds]
            advantage.append({"interval": interval, "learning_rate": rate, "cppo_minus_standard": descriptives(delta),
                              "by_seed": dict(zip(map(str, seeds), delta, strict=True)),
                              "cppo_wins": sum(v > 1e-12 for v in delta), "ties": sum(abs(v) <= 1e-12 for v in delta)})
    return {"checkpoints": groups, "late_seed_trajectories": late, "learning_rate_effect": lr_effect,
            "cppo_minus_standard": advantage}


def execute(output):
    started = perf_counter()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Choose an empty run directory")
    settings, inventory = inputs()
    prior_proof = cadence.verify(ARCHIVE)
    require(prior_proof["passed"] and len(prior_proof["fits"]) == 18, "Baseline not verified")
    prior_groups = check_lr_groups(output, settings, inventory, verify_low=False)
    write_json(output / "archive_verification.json", {"source_manifest_sha256": ARCHIVE_SHA, "recomputed": prior_proof,
                                                    "optimizer_groups": prior_groups})
    for name in copy_input_paths(settings):
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(archived(name, inventory), destination)
    for interval in cadence.INTERVALS:
        (output / "fits" / f"{interval:02d}").mkdir(parents=True)
    signals, labels = replay.prototypes()
    receipts = initial_state_checks(settings["train_pairs"], signals, labels)
    write_json(output / "metadata.json", {
        "scope": "synthetic office tickets", "learning_rate": LOW, "archive_learning_rate": HIGH,
        "train_episodes": settings["train_episodes"], "train_pairs": settings["train_pairs"],
        "intervals": settings["intervals"], "holdout": settings["holdout"], "environment": settings["environment"],
        "locked_ppo_settings": settings["inherited_ppo_settings"], "rng": settings["rng"],
        "milestones": settings["milestones"], "archive_manifest_sha256": ARCHIVE_SHA,
        "initialization": receipts,
        "versions": {"python": platform.python_version(), **{k: version(k) for k in ("numpy", "torch", "matplotlib")}},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "argv": shlex.join([sys.executable, "-B", "-m", "scripts.office_scheme_d_lr", *sys.argv[1:]]),
        "sources": reference.file_hashes(Path.cwd(), SOURCES),
    })
    seed = settings["holdout"]["seed"]
    test = replay.arrays(output / settings["holdout"]["path"], reference.TRACK_FIELDS)
    tracks = {path: replay.arrays(prior.track_file(output, "train", path), reference.TRACK_FIELDS)
              for _, path in settings["train_pairs"]}

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)

    log(f"Verified {len(prior_proof['fits'])} archived fits at LR {HIGH}; training only LR {LOW}")
    fits = []
    for interval, pair, policy in cadenced_fits(settings):
        with patch.object(reference.archive, "Config", low_config):
            row = cadence.fit(output, interval, policy, pair, tracks[pair[1]], signals, labels, {seed: test["category"]}, PHASE)
        fits.append(row)
        log(f"{interval:02d} steps | {policy} | {pair[0]}/{pair[1]} | {row['ppo_updates']} PPO, {row['adam_updates']} Adam "
            f"| reward {row['training_reward_rate']:.5f} | {row['seconds']:.2f}s")
    old_rows = typed_rows(archived("milestone_scores.csv", inventory))
    new_rows = cadence.score_rows(output, PHASE, fits, test)
    rows = [{"learning_rate": rate, **row} for rate, subset in ((HIGH, old_rows), (LOW, new_rows)) for row in subset]
    write_csv(output / "milestone_scores.csv", rows)
    write_json(output / "summary.json", compare_rates(rows))
    elapsed = perf_counter() - started
    log(f"Saved {len(fits)} new fits in {elapsed:.2f}s")
    write_json(output / "timing.json", {"elapsed_seconds": elapsed, "fitting_seconds": sum(r["seconds"] for r in fits)})
    write_json(output / "manifest.json", {"learning_rate": LOW, "files": reference.files_under(output)})


def verify(output):
    started = perf_counter()
    torch.set_num_threads(1)
    settings, inventory = inputs()
    own = read_json(output / "metadata.json")
    replay.compare(read_json(output / "manifest.json"), {"learning_rate": LOW, "files": reference.files_under(output)},
                   "Sealed run artifacts")
    replay.compare(own["sources"], reference.file_hashes(Path.cwd(), SOURCES), "Implementation hashes")
    replay.compare(own["locked_ppo_settings"], settings["inherited_ppo_settings"], "Locked PPO settings")
    replay.compare(own["environment"], settings["environment"], "Unchanged Scheme D")
    replay.compare(own["rng"], settings["rng"], "Unchanged paired streams")
    records = read_json(output / "archive_verification.json")
    replay.compare(records["source_manifest_sha256"], ARCHIVE_SHA, "Archive verification identity")
    require(records["recomputed"]["passed"] and len(records["recomputed"]["fits"]) == 18, "Archive verification failed")
    for name in copy_input_paths(settings):
        replay.compare(digest(output / name), inventory[name], "Identical training tracks, holdout and prototypes")
    optimizer = check_lr_groups(output, settings, inventory, verify_low=True)
    signals, labels = replay.prototypes()
    replay.compare(own["initialization"], initial_state_checks(settings["train_pairs"], signals, labels),
                   "Initial weights fixed across learning rates")
    seed = settings["holdout"]["seed"]
    test = replay.arrays(output / settings["holdout"]["path"], reference.TRACK_FIELDS)
    tracks = {path: replay.arrays(prior.track_file(output, "train", path), reference.TRACK_FIELDS)
              for _, path in settings["train_pairs"]}
    fits, checkpoints = [], []
    for interval, pair, policy in cadenced_fits(settings):
        folder = cadence.fit_dir(output, interval, policy, pair[1])
        track = tracks[pair[1]]
        raw = replay.arrays(folder / "rollout.npz", cadence.ROLLOUT_FIELDS)
        updates = replay.read_csv(folder / "updates.csv")
        cuts, internal = cadence.check_rollout(raw, updates, track, interval, pair, PHASE)
        rel = folder.relative_to(output)
        with np.load(archived(rel / "rollout.npz", inventory), allow_pickle=False) as earlier:
            replay.same_array(raw["draw"], earlier["draw"], "Identical float32 action uniforms")
        slot = reference.archive.INIT_SEEDS.index(pair[0])
        table, weights = replay.checkpoint(folder, policy, pair, slot, track["category"], raw, updates, signals, labels, False)
        with np.load(folder / "milestone_probabilities.npz", allow_pickle=False) as snapshots:
            replay.compare(snapshots.files, [str(e) for e in settings["milestones"]], "Read-only evaluation schedule")
            replay.same_array(snapshots[str(PHASE * 3)], table, "Frozen final probabilities", 1e-7)
        row = read_json(folder / "summary.json")
        size = track["category"].size
        proof = {"interval": interval, "policy": policy, "init_seed": pair[0], "path_seed": pair[1],
                 "episodes": PHASE * 3, "steps": size, "ppo_updates": size // interval,
                 "adam_updates": size // cadence.MINIBATCH * cadence.EPOCHS, "nonterminal_cuts": cuts,
                 "internal_terminals": internal, "seconds": row["seconds"], "reward_total": int(raw["reward"].sum()),
                 "training_reward_rate": float(raw["reward"].mean()), **weights,
                 "heldout": replay.check_routes(folder / "routes", {seed: test}, policy, table)}
        replay.compare(row, proof, "Low-LR weights and scores")
        fits.append(proof)
        checkpoints.append({"interval": interval, "policy": policy, "pair": list(pair), **weights["checkpoint"],
                            "ppo_updates": proof["ppo_updates"], "adam_updates": proof["adam_updates"]})
    existing = typed_rows(archived("milestone_scores.csv", inventory))
    new = cadence.score_rows(output, PHASE, fits, test)
    rows = [{"learning_rate": rate, **row} for rate, cases in ((HIGH, existing), (LOW, new)) for row in cases]
    replay.compare(typed_rows(output / "milestone_scores.csv"), rows, "Paired decision metrics")
    replay.compare(read_json(output / "summary.json"), compare_rates(rows), "Joint analysis")
    return {"passed": True, "archive_fits_reused": 18, "new_fits": checkpoints, "optimizer_groups": optimizer,
            "test_steps": test["category"].size, "holdout_sha256": digest(output / settings["holdout"]["path"]),
            "manifest_sha256": digest(output / "manifest.json"), "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    train = actions.add_parser("run")
    train.add_argument("output", type=Path)
    check = actions.add_parser("verify")
    check.add_argument("output", type=Path)
    check.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.output)
    else:
        proof = verify(args.output)
        if args.report:
            require(not args.report.resolve().is_relative_to(args.output.resolve()), "Put verification beside sealed outputs")
            write_json(args.report, proof)
        print(f"PASS: {proof['archive_fits_reused']} archived and {len(proof['new_fits'])} new fits, "
              f"{proof['test_steps']} fixed test steps, {proof['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
