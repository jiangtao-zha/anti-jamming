"""Plot matched budgets and late five-class performance for the three cadences."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap

from scripts.agent_workflow import read_json
from scripts.chapter4.plot import label, plt, save, style
from scripts.office_scheme_d_3000ep import INTERVALS, fit_dir, reference, replay


COLORS = {8: "#216695", 16: "#a45516", 32: "#08775d"}


def reward_curves(root, out, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.8), sharey=True)
    label(fig, "Scheme D learning curves over 3,000 episodes",
          "Lines are 50-episode moving averages. Bands show the range across three paired seeds.")
    window = 50
    for ax, policy in zip(axes, reference.MODES, strict=True):
        for interval in INTERVALS:
            trials = []
            for _, path_seed in seeds:
                with np.load(fit_dir(root, interval, policy, path_seed) / "rollout.npz", allow_pickle=False) as trace:
                    sampled_reward = trace["reward"].mean(axis=1)
                trials.append(np.convolve(sampled_reward, np.full(window, 1 / window), mode="valid"))
            values = np.stack(trials)
            index = np.arange(window, window + values.shape[1])
            ax.fill_between(index, values.min(axis=0), values.max(axis=0), color=COLORS[interval], alpha=0.09)
            ax.plot(index, values.mean(axis=0), color=COLORS[interval], label=f"Every {interval} steps", lw=1.55)
        for episode in (1000, 2000):
            ax.axvline(episode, color="#778393", ls="--", lw=0.75)
        ax.set(title=policy, xlabel="Training episodes", xlim=(0, 3000), ylim=(0, 1.04))
        style(ax, percent=True)
    axes[0].set_ylabel("Mean sampled reward")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.77, bottom=0.23, wspace=0.14)
    save(out, "01_training_by_cadence", fig)


def holdout_accuracy(out, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.0), sharex=True, sharey=True)
    label(fig, "Holdout accuracy at the three training budgets",
          "All plots use the same D test trajectories. Whiskers are sample SD across three fitted seeds.")
    budgets = (1000, 2000, 3000)
    rows = {(r["policy"], r["interval"], r["episode"]): r for r in summary["checkpoints"]}
    for i, policy in enumerate(reference.MODES):
        for j, (metric, name) in enumerate((("overall", "All tickets"), ("switch", "Category switches"))):
            ax = axes[i, j]
            for interval, shift in zip(INTERVALS, (-45, 0, 45), strict=True):
                values = [rows[policy, interval, n][metric] for n in budgets]
                ax.errorbar(np.array(budgets) + shift, [r["mean"] for r in values],
                            yerr=[r["sd"] for r in values], fmt="o-", lw=1.35, capsize=3,
                            color=COLORS[interval], label=f"Every {interval} steps")
            ax.set(title=f"{policy} · {name}", xticks=budgets, xticklabels=["1,000", "2,000", "3,000"],
                   xlim=(810, 3190), ylim=(0, 1.19), yticks=np.linspace(0, 1, 6))
            if i == 1:
                ax.set_xlabel("Training episodes")
            if j == 0:
                ax.set_ylabel("Correct dispatches")
            style(ax, percent=True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.095, right=0.97, top=0.82, bottom=0.16, hspace=0.38, wspace=0.20)
    save(out, "02_accuracy_by_budget", fig)


def classes(out, evidence, seeds):
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 5.9), sharex=True, sharey=True)
    label(fig, "Number of correctly dispatched categories",
          "Each cell scores one policy snapshot by its most probable department. Dark green marks all five.")
    stats = {(r["policy"], int(r["interval"]), int(r["init_seed"]), int(r["episode"])): int(r["classes_correct"])
             for r in evidence}
    episodes = sorted({key[-1] for key in stats})
    cmap = ListedColormap(["#fae7dc", "#f2cfb9", "#eed1a7", "#f1e5b8", "#c5e3d8", "#1a755d"])
    for i, policy in enumerate(reference.MODES):
        for j, interval in enumerate(INTERVALS):
            ax = axes[i, j]
            grid = np.array([[stats[policy, interval, seed, n] for n in episodes] for seed, _ in seeds])
            ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto")
            for a, b in np.ndindex(grid.shape):
                ax.text(b, a, str(grid[a, b]), ha="center", va="center",
                        color="white" if grid[a, b] == 5 else "#203044", fontsize=9)
            ax.set(title=f"{policy} · {interval} steps", yticks=range(len(seeds)),
                   yticklabels=[f"Seed {seed}" for seed, _ in seeds])
            indices = [k for k, ep in enumerate(episodes) if ep % 500 == 0]
            ax.set_xticks(indices, labels=[f"{episodes[k]:,}" for k in indices])
            ax.set_xticks(np.arange(-0.5, len(episodes), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(seeds), 1), minor=True)
            ax.spines[:].set_visible(False)
            ax.grid(which="minor", color="white", lw=1.15)
            ax.tick_params(axis="both", which="both", length=0)
            if i == 1:
                ax.set_xlabel("Training episodes")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.15, wspace=0.14, hspace=0.37)
    save(out, "03_five_class_learning", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = read_json(args.run_dir / "metadata.json")["train_pairs"]
    reward_curves(args.run_dir, args.output, seeds)
    holdout_accuracy(args.output, read_json(args.run_dir / "summary.json"))
    classes(args.output, replay.read_csv(args.run_dir / "milestone_scores.csv"), seeds)


if __name__ == "__main__":
    main()
