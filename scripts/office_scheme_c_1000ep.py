"""Fit the archived PPO policies on capped-age office tickets at a fixed budget."""

import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import shlex
from shutil import copyfile
import sys
from time import perf_counter, time

import numpy as np
import torch

from results.decision_training.office_600ep import run_project_models as archive
from rl_framework.config import Config
from rl_framework.utils import RolloutBuffer
from scripts.agent_workflow import Workflow, WorkflowError, digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, DESKS, LENGTH, TICKETS, write_csv
from scripts.chapter4 import baseline
from scripts.office_markov_dynamics import (
    RESERVE_SECONDS, flow_paths, model_probabilities, optimizer_steps, policy_slug, projection_digest,
    score_routes, track_fields,
)


TASK_ID = "OFFICE-C-1000"
PRODUCER = "executor/scheme_c_executor"
PLAN_SHA256 = "9a8dcc6ef6bb3fd8a383f017d5ad328ea667d08443b940864d181c6c7f6ab367"
FLOW = "capped_age"
INTERVAL = 8
MODES = dict(archive.MODES)
FIXED = ("Current category", "One-ticket delay")
STRATA = ("overall", "first", "stay", "switch")
METRICS = ("training_reward_rate", *STRATA)
SCHEDULE = {
    "smoke": (16, ((142, 11701),)),
    "formal": (1000, tuple(zip(archive.INIT_SEEDS, archive.TRAIN_PATH_SEEDS, strict=True))),
}
HOLDOUTS = {
    "smoke": {19101: ((16, 172, 68), "83a3134916b5cdd178ef33de2218eb7ce4cf823afb4e1fe58db6b75e9d94581f")},
    "formal": {
        9101: ((64, 667, 293), "7e5e3eb0c7d43bd88285cfbc7e1849daead4e8b13797ec17f610a2113799169d"),
        9102: ((64, 687, 273), "9c2d8ff888d4265de4fc0734afd2f821e95677ee35a36afb8437673c8bd03089"),
        9103: ((64, 688, 272), "3e1656705e2044516bdf4ec98bf074bddddda048767ed73a0266d79611ecfed5"),
    },
}
TRACK_FIELDS = ("category", "age", "switched", "terminal")
CHECKPOINTS = {"CPPO": "complete_cppo.pt", "Standard PPO": "standard_ppo.pt"}
PPO_FIELDS = ("lr", "gamma", "gae_lambda", "eps_clip", "entropy_coef", "value_clip", "value_clip_eps",
              "max_grad_norm", "conv_out_dim", "fc_hidden_dim")
SOURCES = (
    "scripts/office_scheme_c_1000ep.py",
    "scripts/plot_office_scheme_c_1000ep.py",
    "scripts/office_markov_dynamics.py",
    "scripts/plot_office_markov_dynamics.py",
    "scripts/benchmark_ticket_routing.py",
    "scripts/chapter4/baseline.py",
    "results/decision_training/office_600ep/run_project_models.py",
    "rl_framework/config.py",
    "rl_framework/ppo_agent.py",
    "rl_framework/utils.py",
)
REVIEW_SOURCES = (*SOURCES, "scripts/verify_office_markov_dynamics.py", "scripts/verify_office_scheme_c_1000ep.py")
COUNTEREXAMPLES = ("midpoint next position", "track switched")


def assert_plan(workflow):
    require(workflow.context()["task_id"] == TASK_ID and workflow.approved() == PLAN_SHA256,
            "The fixed Scheme C office plan must be active and approved")


def file_hashes(root, names):
    return {name: digest(root / name) for name in names}


def files_under(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "manifest.json"}


def manifest_subjects(workflow, directory, stage):
    require(directory.is_relative_to(workflow.root / workflow.run_dir) and directory != workflow.root / workflow.run_dir,
            "Evidence directory must be inside this run")
    path = directory / "manifest.json"
    manifest = read_json(path)
    expected = {**workflow.context(), "stage": stage, "producer": PRODUCER, "plan_sha256": PLAN_SHA256}
    require(all(manifest[key] == value for key, value in expected.items()), "Manifest identity mismatch")
    files = files_under(directory)
    require(files and files == manifest["files"], "Manifest does not match the evidence files")
    reference = workflow.artifact(path.relative_to(workflow.root), in_run=True)
    subjects = {(directory / name).relative_to(workflow.root).as_posix(): sha for name, sha in files.items()}
    return reference, subjects | {reference["path"]: reference["sha256"]}


def track_name(partition, seed):
    return f"{FLOW}--{partition}-{seed}.npz"


def holdout_source(stage, seed):
    return Path("results/workflow/office-markov-001") / stage / "tracks" / track_name("holdout", seed)


def copy_holdouts(root, stage, output):
    tracks = {}
    for seed, (counts, sha) in HOLDOUTS[stage].items():
        source_ref = holdout_source(stage, seed)
        source, target = root / source_ref, output / "tracks" / source_ref.name
        require(digest(source) == sha, f"Archive SHA-256 differs for held-out seed {seed}")
        copyfile(source, target)
        require(digest(target) == sha, f"Copy SHA-256 differs for held-out seed {seed}")
        with np.load(target, allow_pickle=False) as data:
            require(set(data.files) == set(TRACK_FIELDS), f"Unexpected fields for held-out seed {seed}")
            actual = {key: data[key] for key in TRACK_FIELDS}
        expected = track_fields(actual["category"])
        require(all(np.array_equal(actual[key], expected[key]) for key in TRACK_FIELDS),
                f"Invalid episode boundaries or ages for held-out seed {seed}")
        first, stay, switch = counts
        require(actual["category"].shape == (first, LENGTH) and int(actual["switched"].sum()) == switch
                and first * (LENGTH - 1) - switch == stay, f"Unexpected strata for held-out seed {seed}")
        tracks[seed] = actual["category"]
    return tracks


def measure(hits, tickets):
    return {"hits": hits, "tickets": tickets, "accuracy": hits / tickets}


def evaluate(folder, tracks, table, *, delay=False):
    folder.mkdir()
    by_holdout = {}
    for seed, categories in tracks.items():
        truth = CORRECT_DESK[categories]
        if table is None:
            action = truth.copy()
            if delay:
                action[:, 1:] = truth[:, :-1]
            probabilities = np.eye(len(DESKS), dtype=np.float32)[action]
        else:
            probabilities = table[categories]
            action = probabilities.argmax(axis=-1)
        np.savez_compressed(folder / f"holdout-{seed}.npz", action=action, reward=(action == truth))
        score = score_routes(categories, action, probabilities)
        by_holdout[str(seed)] = {"overall": measure(score["hits"], score["tickets"])} | {
            name: measure(hits, count) for name, (count, hits) in score["strata_counts_and_hits"].items()
        }
    pooled = {key: measure(*(sum(row[key][field] for row in by_holdout.values()) for field in ("hits", "tickets")))
              for key in STRATA}
    return {"by_holdout": by_holdout, "pooled": pooled}


def fit(output, policy, pair, category, terminal, signals, onehot, holdouts):
    started = perf_counter()
    init_seed, path_seed = pair
    episodes = len(category)
    states, ends = category.ravel(), terminal.ravel()
    draws = np.random.default_rng([init_seed, path_seed, episodes, 2]).random(states.size, dtype=np.float32)
    roll_signals = torch.from_numpy(signals[states])
    roll_labels = torch.from_numpy(onehot[states])
    uniforms = torch.from_numpy(draws)
    action = np.empty(states.size, dtype=np.int64)
    reward = np.empty(states.size, dtype=np.int8)
    target_reward = np.empty(states.size, dtype=np.float32)
    probability = np.empty((states.size, len(DESKS)), dtype=np.float32)
    log_probability = np.empty(states.size, dtype=np.float32)
    values = np.empty(states.size, dtype=np.float32)
    agent = archive.make_agent(MODES[policy], signals, onehot, init_seed)
    projection_initial = projection_digest(agent) if policy == "CPPO" else None
    buffer = RolloutBuffer()
    updates = []
    for end in range(INTERVAL, len(states) + 1, INTERVAL):
        start = end - INTERVAL
        block = slice(start, end)
        with torch.no_grad():
            feature = agent.feature_extractor(roll_signals[block], roll_labels[block])
            dist, _, _ = agent.actor(feature)
            selected = (dist.probs.cumsum(-1) < uniforms[block, None]).sum(-1).clamp_(max=len(DESKS) - 1)
            action[block] = selected.numpy()
            probability[block] = dist.probs.numpy()
            log_probability[block] = dist.log_prob(selected).numpy()
            values[block] = agent.critic(feature).squeeze(-1).numpy()
        reward[block] = action[block] == CORRECT_DESK[states[block]]
        for i in range(start, end):
            buffer.store(signals[states[i]], onehot[states[i]], int(action[i]), archive.EMPTY_ACTION,
                         float(log_probability[i]), float(reward[i]), bool(ends[i]), float(values[i]))
        cut_position = (end - 1) % LENGTH + 1
        done = bool(ends[end - 1])
        require(len(buffer) == INTERVAL and done == (cut_position == LENGTH), "Invalid office rollout boundary")
        bootstrap = 0.0
        if not done:
            bootstrap = archive.critic_at_cut(agent, roll_signals[end:end + 1], roll_labels[end:end + 1])
            buffer.rewards[-1] += agent.gamma * bootstrap
        target_reward[block] = buffer.rewards
        cut_reward = buffer.rewards[-1]
        agent.update(buffer)
        ppo_step = end // INTERVAL
        adam_step = optimizer_steps(agent, agent.actor.discrete_head.weight)
        require(len(buffer) == 0 and adam_step == ppo_step * archive.EPOCHS, "Unexpected PPO or Adam update count")
        updates.append({"episode": (end - 1) // LENGTH + 1, "cut_position": cut_position, "steps": end,
                        "ppo_updates": ppo_step, "adam_updates": adam_step, "terminal": int(done),
                        "next_position": None if done else cut_position + 1,
                        "next_category": None if done else int(states[end]), "bootstrap_value": bootstrap,
                        "cut_target_reward": cut_reward, "reward_total": int(reward[block].sum()),
                        "actor_loss": agent.actor_loss_val, "critic_loss": agent.critic_loss_val})

    seconds = perf_counter() - started
    projection_steps = [optimizer_steps(agent, p) for p in agent.feature_extractor.fc.parameters()] \
        if policy == "CPPO" else []
    require(all(step == adam_step for step in projection_steps), "CPPO projection skipped an Adam step")
    table = model_probabilities(agent, signals, onehot)
    name = f"{policy_slug(policy)}--{path_seed}"
    folder = output / "fits" / name
    pending = folder.with_name(f".{name}.in-progress")
    pending.mkdir()
    agent.save(str(pending / CHECKPOINTS[policy]))
    checkpoint = {"file": CHECKPOINTS[policy], "frozen_weights_sha256": baseline.fingerprint(agent)}
    if policy == "CPPO":
        loader_pair = archive.INIT_SEEDS.index(init_seed) if init_seed in archive.INIT_SEEDS else 0
        reloaded = baseline.load_frozen(pending / CHECKPOINTS[policy], loader_pair)
        restored = baseline.probabilities(reloaded, baseline.complete_prototypes(reloaded), np.arange(len(TICKETS)))
        require(np.allclose(restored, table, rtol=0, atol=1e-7), "Chapter 4 CPPO reload changed probabilities")
        require(baseline.fingerprint(reloaded) == checkpoint["frozen_weights_sha256"], "Chapter 4 CPPO weights differ")
        checkpoint["chapter4_load_frozen_pair"] = loader_pair
    np.save(pending / "policy_probabilities.npy", table, allow_pickle=False)
    np.savez_compressed(pending / "rollout.npz", action=action.reshape(category.shape),
                        reward=reward.reshape(category.shape), target_reward=target_reward.reshape(category.shape),
                        draw=draws.reshape(category.shape), log_probability=log_probability.reshape(category.shape),
                        value=values.reshape(category.shape), probability=probability.reshape(*category.shape, len(DESKS)))
    write_csv(pending / "updates.csv", updates)
    result = {"policy": policy, "init_seed": init_seed, "path_seed": path_seed, "episodes": episodes,
              "steps": int(states.size), "ppo_updates": len(updates), "adam_updates": adam_step,
              "truncated_rollouts": sum(not row["terminal"] for row in updates), "seconds": seconds,
              "reward_total": int(reward.sum()), "training_reward_rate": float(reward.mean()),
              "projection_adam_steps": projection_steps, "projection_initial_sha256": projection_initial,
              "projection_final_sha256": projection_digest(agent) if policy == "CPPO" else None,
              "checkpoint": checkpoint, "heldout": evaluate(pending / "routes", holdouts, table)}
    write_json(pending / "summary.json", result)
    pending.rename(folder)
    return result


def fit_rates(row):
    return {"training_reward_rate": row["training_reward_rate"]} | {
        key: row["heldout"]["pooled"][key]["accuracy"] for key in STRATA
    }


def summarize_samples(rows):
    return {metric: {"n": len(rows), "mean": float(np.mean(values)),
                     "sample_sd": float(np.std(values, ddof=1)) if len(rows) > 1 else None}
            for metric in METRICS if (values := [row[metric] for row in rows])}


def summarize(fits, fixed):
    metrics = {policy: [fit_rates(row) for row in fits if row["policy"] == policy] for policy in MODES}
    pairs = [{"init_seed": row["init_seed"], "path_seed": row["path_seed"], **{
        metric: cppo[metric] - standard[metric] for metric in METRICS
    }} for row, cppo, standard in zip((row for row in fits if row["policy"] == "CPPO"),
                                      metrics["CPPO"], metrics["Standard PPO"], strict=True)]
    return {"sample_unit": "one fitted policy after pooling its fixed holdout tracks",
            "policies": {name: summarize_samples(rows) for name, rows in metrics.items()},
            "paired_cppo_minus_standard": {"by_pair": pairs, "across_pairs": summarize_samples(pairs)}, "fixed": fixed}


def require_smoke_review(workflow, review_path):
    _, review = workflow.review(review_path.resolve().relative_to(workflow.root), "smoke")
    require(review["producer"] == PRODUCER and review["plan_sha256"] == PLAN_SHA256,
            "Smoke review must cover this Scheme C plan and producer")
    manifest = workflow.root / review["manifest"]["path"]
    require(manifest.name == "manifest.json", "Smoke review must cite its manifest")
    reference, subjects = manifest_subjects(workflow, manifest.parent, "smoke")
    require(review["manifest"] == reference and review["subjects"] == subjects and
            review["implementation_sha256"] == file_hashes(workflow.root, REVIEW_SOURCES), "Smoke review is stale")
    require([row["field"] for row in review["counterexamples"]] == list(COUNTEREXAMPLES),
            "Smoke review must reject both in-memory boundary counterexamples")
    timing = read_json(manifest.parent / "timing.json")
    needed = timing["estimated_formal_fit_seconds"] + timing["generation_and_review_reserve_seconds"]
    remaining = workflow.state["started_at"] + workflow.state["wall_budget_seconds"] - time()
    require(0 < needed < remaining, "Remaining wall budget is below the reviewed formal estimate")


def run_experiment(workflow, stage, output):
    from scripts.plot_office_scheme_c_1000ep import plot_evidence

    started = perf_counter()
    torch.set_num_threads(1)
    require((LENGTH, INTERVAL, archive.MINIBATCH, archive.EPOCHS) == (16, 8, 8, 3), "Office PPO configuration changed")
    episodes, pairs = SCHEDULE[stage]
    for name in ("tracks", "fits", "fixed", "plots"):
        (output / name).mkdir(parents=True)
    command = shlex.join([sys.executable, "-B", "-m", "scripts.office_scheme_c_1000ep", *sys.argv[1:]])

    def log(message):
        print(message, flush=True)
        with (output / "run.log").open("a", encoding="utf-8") as handle:
            print(message, file=handle)

    log(command)
    log(f"Scheme C {stage}, {len(MODES) * len(pairs)} fits of {episodes} episodes")
    holdouts = copy_holdouts(workflow.root, stage, output)
    signals, onehot = archive.observation_prototypes()
    np.savez_compressed(output / "prototypes.npz", signal=signals, onehot=onehot)
    config = Config()
    write_json(output / "metadata.json", {
        **workflow.context(), "stage": stage, "producer": PRODUCER, "plan_sha256": PLAN_SHA256, "argv": command,
        "flow": FLOW, "train_episodes": episodes, "train_pairs": pairs, "episode_length": LENGTH,
        "update_interval": INTERVAL, "minibatch": archive.MINIBATCH, "ppo_epochs": archive.EPOCHS,
        "device": "cpu", "torch_threads": torch.get_num_threads(), "modes": MODES, "continuous_action": False,
        "ppo_parameters": {name: getattr(config, name) for name in PPO_FIELDS},
        "tickets": TICKETS, "desks": DESKS, "correct_desk_index": CORRECT_DESK.tolist(),
        "observations": {"CPPO": ["current category one-hot", "current category 2 × 64 prototype"],
                         "Standard PPO": ["current category one-hot"]},
        "rng": {"train": ["path_seed", episodes, 1], "action": ["init_seed", "path_seed", episodes, 2],
                "action_draw_dtype": "float32"},
        "axes": {"tracks": ["episode", "position"], "rollout": ["episode", "position", "desk for probability"],
                 "policy_probabilities": ["current category", "desk"], "update_coordinates": "one-based"},
        "holdouts": {str(seed): {"source": holdout_source(stage, seed).as_posix(), "sha256": sha,
                                 "strata": dict(zip(STRATA[1:], counts, strict=True))}
                     for seed, (counts, sha) in HOLDOUTS[stage].items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                     "matplotlib": version("matplotlib")},
        "sources": file_hashes(workflow.root, SOURCES),
    })
    fits = []
    for init_seed, path_seed in pairs:
        track = track_fields(flow_paths(FLOW, [path_seed, episodes, 1], episodes))
        np.savez_compressed(output / "tracks" / track_name("train", path_seed), **track)
        for policy in MODES:
            workflow.require_budget()
            result = fit(output, policy, (init_seed, path_seed), track["category"], track["terminal"],
                         signals, onehot, holdouts)
            fits.append(result)
            log(f"{policy}, seeds {init_seed}/{path_seed}: {result['adam_updates']} Adam updates in "
                f"{result['seconds']:.3f}s, rollout reward {result['training_reward_rate']:.4f}")
    fixed = {policy: evaluate(output / "fixed" / policy_slug(policy), holdouts, None, delay=policy == FIXED[1])
             for policy in FIXED}
    summary = summarize(fits, fixed)
    write_json(output / "summary.json", summary)
    plot_evidence(output, stage, fits, summary)
    fit_seconds = sum(row["seconds"] for row in fits)
    formal_episodes, formal_pairs = SCHEDULE["formal"]
    estimate = fit_seconds * len(formal_pairs) * formal_episodes / episodes if stage == "smoke" else None
    elapsed = perf_counter() - started
    log(f"{stage} complete in {elapsed:.3f}s, of which {fit_seconds:.3f}s was fitting")
    write_json(output / "timing.json", {"elapsed_seconds": elapsed, "fitting_seconds": fit_seconds,
                                        "estimated_formal_fit_seconds": estimate,
                                        "generation_and_review_reserve_seconds": RESERVE_SECONDS})
    workflow.require_budget()
    write_json(output / "manifest.json", {**workflow.context(), "stage": stage, "producer": PRODUCER,
                                          "plan_sha256": PLAN_SHA256, "files": files_under(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke").add_argument("--output-dir", type=Path, required=True)
    formal = sub.add_parser("run")
    formal.add_argument("--smoke-review", type=Path, required=True)
    formal.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        workflow = Workflow(Path.cwd())
        workflow.settled()
        workflow.require_budget()
        assert_plan(workflow)
        output = args.output_dir.resolve()
        boundary = workflow.root / workflow.run_dir
        require(output.is_relative_to(boundary) and output != boundary, "Output must be inside the office run directory")
        require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Choose an empty output directory")
        stage = "smoke" if args.command == "smoke" else "formal"
        if stage == "formal":
            require_smoke_review(workflow, args.smoke_review)
        run_experiment(workflow, stage, output)
    except (WorkflowError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
