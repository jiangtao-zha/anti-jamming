"""Compare three ways of training a policy to route office service tickets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


TICKETS = ("expense", "leave", "building access", "contract", "account")
DESKS = ("facilities", "finance", "IT", "legal", "people")
CORRECT_DESK = np.array([1, 4, 0, 3, 2])
N_TICKETS = len(TICKETS)
LENGTH = 16
TRAIN_EPISODES = 42
ROLLOUT = TRAIN_EPISODES * LENGTH
UPDATES = 24
EXTENDED_UPDATES = 96
EPOCHS = 3
MINIBATCH = 96
STAY_PROBABILITY = 0.7
GAMMA = 0.99
GAE_LAMBDA = 0.95
LEARNING_RATE = 0.01
CLIP = 0.2
INIT_SEEDS = (42, 43, 44)
TRAIN_PATH_SEEDS = (1701, 1702, 1703)
HOLDOUT_SEEDS = (9101, 9102, 9103)
HOLDOUT_EPISODES = 64
ARMS = ("shuffled_one_step", "ordered_one_step", "ordered_episode")


def tickets(rng, episodes):
    paths = np.empty((episodes, LENGTH), dtype=np.int64)
    paths[:, 0] = rng.integers(N_TICKETS, size=episodes)
    for t in range(1, LENGTH):
        same = rng.random(episodes) < STAY_PROBABILITY
        offset = rng.integers(1, N_TICKETS, size=episodes)
        paths[:, t] = np.where(same, paths[:, t - 1], (paths[:, t - 1] + offset) % N_TICKETS)
    return paths


def position_masks(paths):
    switched = np.zeros_like(paths, dtype=bool)
    stayed = np.zeros_like(switched)
    switched[:, 1:] = paths[:, 1:] != paths[:, :-1]
    stayed[:, 1:] = ~switched[:, 1:]
    return switched, stayed


def score_choices(paths, choices):
    correct = choices == CORRECT_DESK[paths]
    switch, stay = position_masks(paths)
    return {
        "greedy_hit": float(correct.mean()),
        "macro_hit": float(np.mean([correct[paths == k].mean() for k in range(N_TICKETS)])),
        "switch_hit": float(correct[switch].mean()),
        "stay_hit": float(correct[stay].mean()),
        "greedy_perfect_episode": float(correct.all(axis=1).mean()),
    }


@torch.no_grad()
def assess(logits, paths):
    p = logits.softmax(-1).numpy()
    decisions = p.argmax(axis=1)
    correct_probability = p[paths, CORRECT_DESK[paths]].astype(np.float64)
    return {
        **score_choices(paths, decisions[paths]),
        "expected_sample_reward": float(correct_probability.mean()),
        "expected_sample_perfect_episode": float(correct_probability.prod(axis=1).mean()),
        "matching_categories": int(np.count_nonzero(decisions == CORRECT_DESK)),
        "distinct_desks": int(np.unique(decisions).size),
    }


def advantages(reward, old_value, full_episode):
    delta = reward - old_value
    if full_episode:
        per_step = delta.reshape(-1, LENGTH)
        per_step[:, :-1] += GAMMA * old_value.reshape(-1, LENGTH)[:, 1:]
        for t in reversed(range(LENGTH - 1)):
            per_step[:, t] += GAMMA * GAE_LAMBDA * per_step[:, t + 1]
    return delta


def train(arm, init_seed, path_seed, holdout, banks, updates):
    generator = torch.Generator().manual_seed(init_seed)
    logits = torch.nn.Parameter(torch.randn(N_TICKETS, len(DESKS), generator=generator) * 0.30)
    value = torch.nn.Parameter(torch.zeros(N_TICKETS))
    optimizer = torch.optim.Adam([logits, value], lr=LEARNING_RATE)
    run = {"arm": arm, "init_seed": init_seed, "path_seed": path_seed}
    trace = [{**run, "update": 0, "steps": 0, "rollout_reward": None, **assess(logits, holdout)}]
    for update in range(1, updates + 1):
        path_rng = np.random.default_rng([path_seed, update, 1])
        canonical = tickets(path_rng, TRAIN_EPISODES).ravel()
        order_rng = np.random.default_rng([path_seed, update, 2])
        order = order_rng.permutation(ROLLOUT) if arm == "shuffled_one_step" else np.arange(ROLLOUT)
        state = torch.from_numpy(canonical[order])
        action_rng = np.random.default_rng([init_seed, path_seed, update, 3])
        uniforms = torch.from_numpy(action_rng.random(ROLLOUT).astype(np.float32)[order])
        with torch.no_grad():
            old_logp = logits[state].log_softmax(-1)
            action = (old_logp.exp().cumsum(-1) < uniforms[:, None]).sum(-1).clamp(max=len(DESKS) - 1)
            selected_logp = old_logp.gather(1, action[:, None]).squeeze(1)
            old_value = value[state]
            reward = (action.numpy() == CORRECT_DESK[canonical[order]]).astype(np.float32)
            adv = torch.from_numpy(advantages(reward, old_value.numpy(), arm == "ordered_episode"))
            returns = adv + old_value
            normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        batch_rng = np.random.default_rng([init_seed, path_seed, update, 4])
        for _ in range(EPOCHS):
            batches = batch_rng.permutation(ROLLOUT).reshape(-1, MINIBATCH)
            for batch in batches:
                idx = torch.from_numpy(batch)
                new_logp = logits[state[idx]].log_softmax(-1).gather(1, action[idx, None]).squeeze(1)
                ratio = (new_logp - selected_logp[idx]).exp()
                clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
                actor_loss = -torch.minimum(ratio * normalized[idx], clipped * normalized[idx]).mean()
                value_loss = (value[state[idx]] - returns[idx]).square().mean()
                optimizer.zero_grad()
                (actor_loss + 0.5 * value_loss).backward()
                optimizer.step()
        trace.append({**run, "update": update, "steps": update * ROLLOUT,
                      "rollout_reward": float(reward.mean()), **assess(logits, holdout)})
    adam_steps = int(optimizer.state[logits]["step"].item())
    assert adam_steps == updates * EPOCHS * (ROLLOUT // MINIBATCH)
    final = [{**run, "holdout_seed": seed, "adam_updates": adam_steps, **assess(logits, paths)}
             for seed, paths in banks.items()]
    return trace, final


def write_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot(trace, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    colors = ("#27699a", "#c16a25", "#00775b")
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", "Heiti TC")
                 if f in available), None)
    if font:
        plt.rcParams["font.family"] = [font, "DejaVu Sans"]
    names = (("A  打乱顺序，逐步结算", "B  保留顺序，逐步结算", "C  保留顺序，回合结算") if font else
             ("A  Shuffled / one step", "B  Ordered / one step", "C  Ordered / episode"))
    titles = (("按策略采样时的每步期望奖励", "类别切换后的首步命中率（前 6 次更新）") if font else
              ("Expected reward per ticket", "Hit rate after a switch (first 6 updates)"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
    for ax, metric, title, last in zip(axes, ("expected_sample_reward", "switch_hit"),
                                       titles, (UPDATES, 6), strict=True):
        for arm, name, color, style in zip(ARMS, names, colors, ("solid", "dashed", "dashdot"), strict=True):
            curves = np.array([[r[metric] for r in trace
                                if (r["arm"], r["init_seed"], r["path_seed"]) == (arm, i, p)]
                               for i in INIT_SEEDS for p in TRAIN_PATH_SEEDS])
            steps = np.arange(UPDATES + 1) * ROLLOUT
            ax.fill_between(steps, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.09)
            ax.plot(steps, curves.mean(axis=0), linestyle=style, color=color, label=name, linewidth=2)
        ax.set(title=title, xlabel="训练交互步数" if font else "Training interactions",
               ylim=(-0.025, 1.035), xlim=(0, last * ROLLOUT))
        tick_steps = [0, 4000, 8000, 12000, last * ROLLOUT] if last == UPDATES else [i * ROLLOUT for i in (0, 2, 4, 6)]
        ax.set_xticks(tick_steps, [f"{n:,}" for n in tick_steps])
        ax.get_xticklabels()[-1].set_ha("right")
        ax.grid(axis="y", color="#dce2e6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("留出集得分" if font else "Held-out score")
    fig.suptitle("办公工单分派的多轮训练表现" if font else "Office ticket routing on held-out sequences", x=0.065, ha="left",
                 fontsize=15, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.24, wspace=0.14)
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extended-episode", action="store_true",
                        help="Repeat only the full-episode control for four times the training budget.")
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Please select an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    arms = ("ordered_episode",) if args.extended_episode else ARMS
    updates = EXTENDED_UPDATES if args.extended_episode else UPDATES
    torch.set_num_threads(1)
    banks = {seed: tickets(np.random.default_rng(seed), HOLDOUT_EPISODES) for seed in HOLDOUT_SEEDS}
    holdout = np.concatenate(list(banks.values()))
    switch, stay = position_masks(holdout)
    reference = CORRECT_DESK[holdout]
    lagged = reference.copy()
    lagged[:, 1:] = reference[:, :-1]
    config = {
        "tickets": TICKETS, "desks": DESKS, "correct_desk_index": CORRECT_DESK.tolist(),
        "stay_probability": STAY_PROBABILITY, "episode_length": LENGTH,
        "train_episodes_per_update": TRAIN_EPISODES, "arms": arms, "updates": updates, "epochs": EPOCHS,
        "minibatch": MINIBATCH, "gamma": GAMMA, "gae_lambda": GAE_LAMBDA, "clip": CLIP,
        "learning_rate": LEARNING_RATE, "initialization_seeds": INIT_SEEDS, "path_seeds": TRAIN_PATH_SEEDS,
        "holdout_seeds": HOLDOUT_SEEDS, "episodes_per_holdout_seed": HOLDOUT_EPISODES,
        "holdout_steps": int(holdout.size), "holdout_switch_steps": int(switch.sum()),
        "holdout_stay_steps": int(stay.sum()), "holdout_episode_starts": len(holdout),
        "one_ticket_delay_control": score_choices(holdout, lagged),
        "oracle_control": score_choices(holdout, reference),
        "pytorch": str(torch.__version__), "numpy": np.__version__,
    }
    all_trace, all_final = [], []
    for arm in arms:
        for init_seed in INIT_SEEDS:
            for path_seed in TRAIN_PATH_SEEDS:
                trace, final = train(arm, init_seed, path_seed, holdout, banks, updates)
                all_trace.extend(trace)
                all_final.extend(final)
        print(f"Completed {arm}: {len(INIT_SEEDS) * len(TRAIN_PATH_SEEDS)} fits", flush=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    write_csv(output / "training.csv", all_trace)
    write_csv(output / "heldout.csv", all_final)
    if not args.extended_episode:
        plot(all_trace, output / "ticket_learning.png")


if __name__ == "__main__":
    main()
