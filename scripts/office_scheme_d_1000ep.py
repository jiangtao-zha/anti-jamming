"""Run and replay Scheme D office PPO using the fixed Scheme C training protocol."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from rl_framework.config import Config
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS
from scripts.chapter4 import office_dynamics_de as dynamics
from scripts.office_markov_dynamics import policy_slug, track_fields
from scripts import office_scheme_c_1000ep as reference
from scripts import verify_office_scheme_c_1000ep as replay


C_RUN = Path("results/workflow/office-c-1000-001/formal")
C_MANIFEST_SHA = "c8fa715a2327ec760331d76b9bb4dd80c0d265aaab22456f6acaa60ba8f709a5"
D_SOURCE = Path("results/chapter4/office_d_e/formal/D")
D_INPUTS = {
    "environment.json": "d39d3c3bb81cdbe8891a994307282aa515c33309eb806726446734401ac95cf7",
    "trajectories_and_masks.npz": "eab17d8aa01d04a83f8d9f3b7a727f1aa941bcb87a82c72c4c48ce35a483eeed",
}
SOURCES = (*reference.REVIEW_SOURCES, "scripts/chapter4/office_dynamics_de.py",
           "scripts/office_scheme_d_1000ep.py")
ROLLOUT_WINDOWS = ((1, 100), (801, 900), (901, 1000))


def checked_file(path, sha):
    require(digest(path) == sha, f"Frozen source differs: {path}")
    return path


def c_reference():
    inventory = read_json(checked_file(C_RUN / "manifest.json", C_MANIFEST_SHA))["files"]
    cfg = read_json(checked_file(C_RUN / "metadata.json", inventory["metadata.json"]))
    for name, sha in cfg["sources"].items():
        checked_file(Path(name), sha)
    return cfg, inventory


def run_settings(stage):
    episodes, pairs = reference.SCHEDULE[stage]
    config = Config()
    return {
        "train_pairs": [list(pair) for pair in pairs], "train_episodes": episodes, "episode_length": LENGTH,
        "update_interval": reference.INTERVAL, "minibatch": reference.archive.MINIBATCH,
        "ppo_epochs": reference.archive.EPOCHS, "device": "cpu", "torch_threads": 1,
        "modes": reference.MODES, "continuous_action": False,
        "ppo_parameters": {name: getattr(config, name) for name in reference.PPO_FIELDS},
        "tickets": list(TICKETS), "desks": list(DESKS), "correct_desk_index": CORRECT_DESK.tolist(),
        "rng": {"train": ["path_seed", episodes, 1], "action": ["init_seed", "path_seed", episodes, 2],
                "action_draw_dtype": "float32"},
    }


def make_track(model, states):
    track = track_fields(model.category[states])
    np.testing.assert_array_equal(track["age"], model.states[states, 1])
    return track


def holdout(model, stage):
    for name, sha in D_INPUTS.items():
        checked_file(D_SOURCE / name, sha)
    archived = read_json(D_SOURCE / "environment.json")
    replay.compare(model.states.tolist(), archived["states"], "D augmented states")
    replay.compare(model.matrix.tolist(), archived["matrix"], "D transition probabilities")
    replay.compare(model.initial.tolist(), archived["initial"], "D episode reset")
    if stage == "smoke":
        seed, episodes, entropy = 19101, 16, 19101
        states = dynamics.sample_states(model, entropy, episodes, LENGTH)
    else:
        source = archived["splits"]["test"]
        entropy, episodes = source["path_entropy"], source["episodes"]
        seed = entropy[0]
        with np.load(D_SOURCE / "trajectories_and_masks.npz", allow_pickle=False) as data:
            states = data["test_state"]
            np.testing.assert_array_equal(model.category[states], data["test_category"])
        np.testing.assert_array_equal(states, dynamics.sample_states(model, entropy, episodes, LENGTH))
        require((episodes, seed) == (191, 90619), "Unexpected Chapter 4 D holdout")
    return seed, entropy, make_track(model, states)


def track_file(output, partition, seed):
    return output / "tracks" / f"scheme-d--{partition}-{seed}.npz"


def check_track(actual, expected):
    for key in reference.TRACK_FIELDS:
        replay.same_array(actual[key], expected[key], f"track {key}")


def curve_windows(folder):
    with np.load(folder / "rollout.npz", allow_pickle=False) as roll:
        reward = roll["reward"]
    return {f"{lo}-{hi}": float(reward[lo - 1:hi].mean()) for lo, hi in ROLLOUT_WINDOWS}


def compare_with_c(output, inventory, holdouts, d_fits, d_summary, *, verify):
    c_own = read_json(checked_file(C_RUN / "summary.json", inventory["summary.json"]))
    c_on_d, windows = [], []
    if not verify:
        (output / "c-on-d").mkdir()
    for d_fit in d_fits:
        policy, path_seed = d_fit["policy"], d_fit["path_seed"]
        name = f"{policy_slug(policy)}--{path_seed}"
        rel = Path("fits") / name
        old_fit = read_json(checked_file(C_RUN / rel / "summary.json", inventory[str(rel / "summary.json")]))
        table = np.load(checked_file(C_RUN / rel / "policy_probabilities.npy",
                                     inventory[str(rel / "policy_probabilities.npy")]), allow_pickle=False)
        checked_file(C_RUN / rel / "rollout.npz", inventory[str(rel / "rollout.npz")])
        replay.compare(old_fit["init_seed"], d_fit["init_seed"], "Comparison initialization seed")
        folder = output / "c-on-d" / name
        if verify:
            rerouted = replay.check_routes(folder, holdouts, policy, table)
        else:
            rerouted = reference.evaluate(folder, {k: t["category"] for k, t in holdouts.items()}, table)
        c_on_d.append(old_fit | {"heldout": rerouted})
        for flow, root in (("C", C_RUN), ("D", output)):
            windows.append({"training_environment": flow, "policy": policy, "init_seed": d_fit["init_seed"],
                            "path_seed": path_seed, **curve_windows(root / rel)})
    paired = {}
    for policy in reference.MODES:
        rows = []
        for old, new in zip(c_on_d, d_fits, strict=True):
            if new["policy"] == policy:
                a, b = reference.fit_rates(old), reference.fit_rates(new)
                rows.append({"init_seed": new["init_seed"], "path_seed": new["path_seed"],
                             **{metric: b[metric] - a[metric] for metric in reference.METRICS}})
        paired[policy] = {"by_pair": rows, "across_pairs": reference.summarize_samples(rows)}
    return {"C_on_C": c_own, "D_on_D": d_summary,
            "C_on_D": reference.summarize(c_on_d, d_summary["fixed"]),
            "paired_D_minus_C_on_D": paired, "training_reward_windows": windows}


def execute(stage, output):
    started = perf_counter()
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), "Select an empty run folder")
    c_cfg, inventory = c_reference()
    settings = run_settings(stage)
    if stage == "formal":
        replay.compare(settings, {k: c_cfg[k] for k in settings}, "Inherited Scheme C PPO settings")
    model = dynamics.kernel("D")
    balance = dynamics.check_kernel(model)
    seed, entropy, holdout_track = holdout(model, stage)
    heldout = {seed: holdout_track["category"]}
    for name in ("tracks", "fits", "fixed"):
        (output / name).mkdir()
    test_path = track_file(output, "holdout", seed)
    np.savez_compressed(test_path, **holdout_track)
    signals, onehot = reference.archive.observation_prototypes()
    np.savez_compressed(output / "prototypes.npz", signal=signals, onehot=onehot)
    argv = shlex.join([sys.executable, "-B", "-m", "scripts.office_scheme_d_1000ep", *sys.argv[1:]])
    write_json(output / "metadata.json", {
        "stage": stage, "argv": argv, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "scope": "synthetic office tickets", **settings, "observations": c_cfg["observations"], "axes": c_cfg["axes"],
        "environment": {"flow": "D", "states": model.states.tolist(), "matrix": model.matrix.tolist(),
                        "initial": model.initial.tolist(), "balance": balance},
        "holdout": {"seed": seed, "entropy": entropy, "episodes": len(holdout_track["category"]),
                    "path": test_path.relative_to(output).as_posix(), "sha256": digest(test_path),
                    "prior_archive": str(D_SOURCE / "trajectories_and_masks.npz") if stage == "formal" else None},
        "prior_D_inputs_sha256": D_INPUTS, "comparison_C_manifest_sha256": C_MANIFEST_SHA,
        "versions": {"python": platform.python_version(), **{name: version(name) for name in ("torch", "numpy", "matplotlib")}},
        "sources": reference.file_hashes(Path.cwd(), SOURCES),
    })

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as file:
            print(message, file=file)

    episodes = settings["train_episodes"]
    log(argv)
    log(f"D {stage}: {len(settings['train_pairs'])} paired seeds, {episodes} episodes, {heldout[seed].size} holdout steps")
    fits = []
    for init_seed, path_seed in settings["train_pairs"]:
        states = dynamics.sample_states(model, [path_seed, episodes, 1], episodes, LENGTH)
        track = make_track(model, states)
        np.savez_compressed(track_file(output, "train", path_seed), **track)
        for policy in reference.MODES:
            fit = reference.fit(output, policy, (init_seed, path_seed), track["category"], track["terminal"],
                                signals, onehot, heldout)
            fits.append(fit)
            log(f"{policy}, {init_seed}/{path_seed}: {fit['ppo_updates']} PPO updates, "
                f"reward {fit['training_reward_rate']:.5f}, {fit['seconds']:.2f}s")
    fixed = {policy: reference.evaluate(output / "fixed" / policy_slug(policy), heldout, None,
                                        delay=policy == reference.FIXED[1]) for policy in reference.FIXED}
    summary = reference.summarize(fits, fixed)
    write_json(output / "summary.json", summary)
    if stage == "formal":
        write_json(output / "comparison.json",
                   compare_with_c(output, inventory, {seed: holdout_track}, fits, summary, verify=False))
    elapsed = perf_counter() - started
    log(f"Saved {len(fits)} fits in {elapsed:.2f}s")
    write_json(output / "timing.json", {"elapsed_seconds": elapsed, "fitting_seconds": sum(f["seconds"] for f in fits)})
    write_json(output / "manifest.json", {"stage": stage, "files": reference.files_under(output)})


def verify(output):
    started = perf_counter()
    torch.set_num_threads(1)
    info = read_json(output / "metadata.json")
    stage = info["stage"]
    settings = run_settings(stage)
    episodes, pairs = settings["train_episodes"], settings["train_pairs"]
    replay.compare(read_json(output / "manifest.json"), {"stage": stage, "files": reference.files_under(output)},
                   "Run archive integrity")
    replay.compare(info["sources"], reference.file_hashes(Path.cwd(), SOURCES), "Implementation source hashes")
    c_cfg, inventory = c_reference()
    replay.compare({k: info[k] for k in settings}, settings, "Run settings")
    if stage == "formal":
        replay.compare(settings, {k: c_cfg[k] for k in settings}, "Same PPO parameters as C")
    model = dynamics.kernel("D")
    dynamics.check_kernel(model)
    replay.compare(info["environment"]["matrix"], model.matrix.tolist(), "D transition matrix")
    seed, _, test_track = holdout(model, stage)
    test_path = track_file(output, "holdout", seed)
    replay.compare(info["holdout"]["sha256"], digest(test_path), "Held-out track hash")
    check_track(replay.arrays(test_path, reference.TRACK_FIELDS), test_track)
    heldout = {seed: test_track}
    signals, labels = replay.prototypes()
    saved = replay.arrays(output / "prototypes.npz", ("signal", "onehot"))
    replay.same_array(saved["signal"], signals, "Frozen prototype signals")
    replay.same_array(saved["onehot"], labels, "Category codes")
    fits, counterexamples = [], []
    for slot, pair in enumerate(pairs):
        init_seed, path_seed = pair
        expected = make_track(model, dynamics.sample_states(model, [path_seed, episodes, 1], episodes, LENGTH))
        train = replay.arrays(track_file(output, "train", path_seed), reference.TRACK_FIELDS)
        check_track(train, expected)
        category = train["category"]
        for policy in reference.MODES:
            folder = output / "fits" / f"{policy_slug(policy)}--{path_seed}"
            raw, updates = replay.check_rollout(folder, pair, category)
            table, weights = replay.checkpoint(folder, policy, pair, slot, category, raw, updates, signals, labels,
                                               stage == "smoke")
            stored = read_json(folder / "summary.json")
            expected_fit = {"policy": policy, "init_seed": init_seed, "path_seed": path_seed, "episodes": episodes,
                            "steps": raw["reward"].size, "ppo_updates": episodes * 2, "adam_updates": episodes * 6,
                            "truncated_rollouts": episodes, "seconds": stored["seconds"],
                            "reward_total": int(raw["reward"].sum()), "training_reward_rate": float(raw["reward"].mean()),
                            **weights, "heldout": replay.check_routes(folder / "routes", heldout, policy, table)}
            require(np.isfinite(stored["seconds"]) and stored["seconds"] > 0, "Invalid training time")
            replay.compare(stored, expected_fit, "Recomputed fit and holdout scores")
            fits.append(expected_fit)
            if stage == "smoke" and policy == "CPPO":
                wrong_update = [updates[0] | {"next_position": "10"}, *updates[1:]]
                counterexamples.append(replay.assert_rejected("midpoint next position", replay.check_updates, wrong_update,
                                                              category, raw["reward"], raw["target_reward"]))
                wrong_switch = train["switched"].copy()
                wrong_switch[1, 0] = True
                counterexamples.append(replay.assert_rejected("track switched", check_track,
                                                              train | {"switched": wrong_switch}, expected))
    fixed = {policy: replay.check_routes(output / "fixed" / policy_slug(policy), heldout, policy)
             for policy in reference.FIXED}
    summary = replay.expected_summary(fits, fixed, pairs)
    replay.compare(read_json(output / "summary.json"), summary, "Paired mean and sample SD")
    if stage == "formal":
        comparison = compare_with_c(output, inventory, heldout, fits, summary, verify=True)
        replay.compare(read_json(output / "comparison.json"), comparison, "C/D comparison and shared D evaluation")
    replay.compare(read_json(output / "timing.json")["fitting_seconds"], sum(r["seconds"] for r in fits),
                   "Fitting seconds")
    return {"passed": True, "stage": stage, "fits": len(fits), "episodes_per_fit": episodes,
            "ppo_updates_per_fit": episodes * 2, "adam_updates_per_fit": episodes * 6,
            "checkpoint_fingerprints": {f"{r['policy']}/{r['init_seed']}": r["checkpoint"] for r in fits},
            "heldout_denominators": {k: fixed[reference.FIXED[0]]["pooled"][k]["tickets"] for k in reference.STRATA},
            "manifest_sha256": digest(output / "manifest.json"), "boundary_mutations_rejected": counterexamples,
            "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    train = actions.add_parser("run")
    train.add_argument("--stage", required=True, choices=tuple(reference.SCHEDULE))
    train.add_argument("output", type=Path)
    check = actions.add_parser("verify")
    check.add_argument("output", type=Path)
    check.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        execute(args.stage, args.output)
    else:
        report = verify(args.output)
        if args.report:
            require(not args.report.resolve().is_relative_to(args.output.resolve()),
                    "Place verification beside the sealed run directory")
            write_json(args.report, report)
        print(f"PASS: {report['fits']} {report['stage']} fits, {report['heldout_denominators']['overall']} test steps, "
              f"{report['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
