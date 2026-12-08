"""Plot matched-budget Scheme D training, paired accuracy, and five-class decisions."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from scripts.agent_workflow import read_json
from scripts.benchmark_ticket_routing import DESKS, TICKETS
from scripts.chapter4.plot import label, plt, save, style
from scripts.office_markov_dynamics import policy_slug
from scripts.office_scheme_d_2000ep import ARCHIVE, PREFIX, reference
from scripts.plot_office_markov_dynamics import COLORS, POLICIES


SEED_COLORS = ("#216695", "#a45516", "#187560")


def fit_dir(root, policy, seed):
    return root / "fits" / f"{policy_slug(policy)}--{seed}"


def convergence(root, out, pairs):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True)
    label(fig, "Scheme D training through 2,000 episodes",
          "The first 1,000 episodes reproduce the archived run. Lines show a 20-episode moving average.")
    window = 20
    for ax, policy, color in zip(axes, POLICIES[:2], COLORS[:2], strict=True):
        rewards = []
        for _, seed in pairs:
            with np.load(fit_dir(root, policy, seed) / "rollout.npz", allow_pickle=False) as data:
                rewards.append(np.convolve(data["reward"].mean(axis=1), np.full(window, 1 / window), mode="valid"))
        values = np.stack(rewards)
        ticks = np.arange(window, window + values.shape[1])
        ax.fill_between(ticks, values.min(axis=0), values.max(axis=0), color=color, alpha=0.16,
                        label="Range across seeds")
        ax.plot(ticks, values.mean(axis=0), color=color, label="Mean across seeds", linewidth=1.55)
        ax.axvline(PREFIX, color="#687485", linestyle="--", linewidth=1.05, label="Original endpoint")
        ax.set(title=policy, xlabel="Training episode", ylim=(0, 1.03), xlim=(0, 2000))
        style(ax, percent=True)
    axes[0].set_ylabel("Sampled reward rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.105, right=0.965, top=0.78, bottom=0.23, wspace=0.16)
    save(out, "01_reward_curves", fig)


def accuracy(root, out, pairs, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7), sharex=True, sharey=True)
    label(fig, "Decision accuracy at the two training budgets",
          "Each line connects one paired seed on the same 191 test trajectories. Fixed rules are constant references.")
    budgets = (PREFIX, 2 * PREFIX)
    labels = (("overall", "All held-out tickets"), ("switch", "Category switches"))
    for i, policy in enumerate(POLICIES[:2]):
        for j, (metric, title) in enumerate(labels):
            ax = axes[i, j]
            for (init, seed), color in zip(pairs, SEED_COLORS, strict=True):
                rates = [reference.fit_rates(read_json(fit_dir(base, policy, seed) / "summary.json"))[metric]
                         for base in (ARCHIVE, root)]
                ax.plot(budgets, rates, color=color, marker="o", ms=6, linewidth=1.35, label=f"Seed {init}")
            for name, linestyle in zip(reference.FIXED, ("--", ":"), strict=True):
                rate = summary["fixed"][name]["pooled"][metric]["accuracy"]
                ax.axhline(rate, color="#657184", linestyle=linestyle, linewidth=1.0)
            ax.set(title=f"{policy} · {title}", xlim=(880, 2120), ylim=(-0.03, 1.04))
            ax.set_xticks(budgets, labels=["1,000", "2,000"])
            style(ax, percent=True)
            if i == 1:
                ax.set_xlabel("Training episodes")
            if j == 0:
                ax.set_ylabel("Correct dispatches")
    handles, names = axes[0, 0].get_legend_handles_labels()
    handles.extend([Line2D([0], [0], color="#657184", linestyle=s) for s in ("--", ":")])
    names.extend(reference.FIXED)
    fig.legend(handles, names, loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.82, bottom=0.17, hspace=0.40, wspace=0.2)
    save(out, "02_paired_accuracy", fig)


def categories(out, pairs, comparison):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.05))
    label(fig, "Five-category dispatch audit",
          "Cells show the greedy department. Green is correct. Orange marks a misrouted category.")
    class_rows = {(r["policy"], r["init_seed"], r["episode"]): r for r in comparison["five_category_checks"]}
    rows = [(seed, endpoint) for seed, _ in pairs for endpoint in (PREFIX, 2 * PREFIX)]
    ticks = ["Expense", "Leave", "Access", "Contract", "Account"]
    palette = ListedColormap(["#f7ddc5", "#d0ece1"])
    for ax, policy in zip(axes, POLICIES[:2], strict=True):
        selected = [class_rows[(policy, seed, endpoint)] for seed, endpoint in rows]
        ax.imshow([entry["correct"] for entry in selected], cmap=palette, vmin=0, vmax=1, aspect="auto")
        for i, row in enumerate(selected):
            for j, desk in enumerate(row["selected_desk_index"]):
                ax.text(j, i, DESKS[desk].title() if DESKS[desk] != "IT" else "IT",
                        ha="center", va="center", color="#172a3c", fontsize=8.5)
        ax.set(title=policy)
        ax.set_xticks(np.arange(len(TICKETS)), labels=ticks)
        ax.set_yticks(np.arange(len(rows)), labels=[f"{seed} · {endpoint:,}" for seed, endpoint in rows])
        ax.tick_params(axis="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(TICKETS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.7)
        ax.tick_params(which="minor", length=0)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.77, bottom=0.13, wspace=0.28)
    save(out, "03_five_category_audit", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = read_json(args.run_dir / "metadata.json")["train_pairs"]
    comparison = read_json(args.run_dir / "comparison.json")
    convergence(args.run_dir, args.output, pairs)
    accuracy(args.run_dir, args.output, pairs, comparison["at_2000"])
    categories(args.output, pairs, comparison)


if __name__ == "__main__":
    main()
