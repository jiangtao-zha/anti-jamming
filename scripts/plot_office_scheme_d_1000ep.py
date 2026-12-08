"""Plot the D training traces, seed stability, and fixed C/D comparisons."""

import argparse
from pathlib import Path

import numpy as np

from scripts.agent_workflow import read_json
from scripts.chapter4.plot import label, plt, save, style
from scripts.office_markov_dynamics import policy_slug
from scripts.office_scheme_d_1000ep import C_RUN, reference
from scripts.plot_office_markov_dynamics import COLORS, POLICIES


def fit_folder(root, policy, seed):
    return root / "fits" / f"{policy_slug(policy)}--{seed}"


def training(root, out, pairs):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.7), sharey=True)
    label(fig, "Office PPO learning curves on C and D",
          "A 20-episode moving average of sampled rewards. Bands show the range across the three runs.")
    window = 20
    for axis, name, folder in zip(axes, ("C", "D"), (C_RUN, root), strict=True):
        for policy, color in zip(POLICIES[:2], COLORS[:2], strict=True):
            curves = []
            for _, seed in pairs:
                with np.load(fit_folder(folder, policy, seed) / "rollout.npz", allow_pickle=False) as raw:
                    rates = raw["reward"].mean(axis=1)
                curves.append(np.convolve(rates, np.full(window, 1 / window), mode="valid"))
            rewards = np.stack(curves)
            x = np.arange(window, window + rewards.shape[1])
            axis.plot(x, rewards.mean(axis=0), color=color, label=policy, linewidth=1.6)
            axis.fill_between(x, rewards.min(axis=0), rewards.max(axis=0), color=color, alpha=0.14)
        axis.set(title=f"Scheme {name}", xlabel="Training episode", ylim=(0, 1.035))
        style(axis, percent=True)
    axes[0].set_ylabel("Mean reward rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.77, bottom=0.23, wspace=0.14)
    save(out, "01_training_reward", fig)


def performance(out, summary):
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    label(fig, "Scheme D · full-observation test performance",
          "Means ± sample SD across three fits. Fixed rules are evaluated once on the same trajectories.")
    steps = np.arange(len(reference.STRATA))
    for j, (policy, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
        if policy in summary["policies"]:
            values = summary["policies"][policy]
            rates = [values[s]["mean"] for s in reference.STRATA]
            errors = [values[s]["sample_sd"] for s in reference.STRATA]
        else:
            values = summary["fixed"][policy]["pooled"]
            rates, errors = [values[s]["accuracy"] for s in reference.STRATA], None
        ax.errorbar(steps + (j - 1.5) * 0.15, rates, yerr=errors, color=color, label=policy,
                    fmt="o", ms=6, capsize=3.5, linewidth=1.45)
    ax.set(xticks=steps, xticklabels=("Overall", "First ticket", "Same category", "Category switch"),
           ylabel="Correct dispatches", ylim=(-0.035, 1.15), yticks=np.linspace(0, 1, 6))
    style(ax, percent=True)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.83, bottom=0.21)
    save(out, "02_algorithm_metrics", fig)


def paired(root, out, pairs):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.3), sharey=True)
    label(fig, "Scheme D · results for each paired seed",
          "Seeds were reused from Scheme C. Each policy is scored on the same D test set.")
    rows = {(p, seed): read_json(fit_folder(root, p, seed) / "summary.json")
            for p in POLICIES[:2] for _, seed in pairs}
    x = np.arange(len(pairs))
    for ax, metric, title in zip(axes, ("training_reward_rate", "overall", "switch"),
                                 ("Training reward", "Overall test accuracy", "Switch test accuracy"), strict=True):
        for j, (policy, color) in enumerate(zip(POLICIES[:2], COLORS[:2], strict=True)):
            rates = [reference.fit_rates(rows[policy, seed])[metric] for _, seed in pairs]
            ax.scatter(x + (j - 0.5) * 0.20, rates, label=policy, s=43, color=color)
        ax.set(title=title, xlabel="Initialization / trajectory seed", xticks=x,
               xticklabels=[f"{a} / {b}" for a, b in pairs], ylim=(0, 1.065))
        style(ax, percent=True)
    axes[0].set_ylabel("Correct dispatches")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.25, wspace=0.25)
    save(out, "03_seed_stability", fig)


def compare_flows(out, comparison):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharey=True)
    label(fig, "Scheme C and D policies on archived holdouts",
          "The last two columns in each panel share exactly the same D trajectories. Error bars show sample SD.")
    keys = ("C_on_C", "C_on_D", "D_on_D")
    positions = np.arange(len(keys))
    for ax, metric, title in zip(axes, ("overall", "switch"), ("All tickets", "Category switches"), strict=True):
        for j, (policy, color) in enumerate(zip(POLICIES[:2], COLORS[:2], strict=True)):
            measures = [comparison[key]["policies"][policy][metric] for key in keys]
            ax.errorbar(positions + (j - 0.5) * 0.18, [r["mean"] for r in measures],
                        yerr=[r["sample_sd"] for r in measures], color=color, label=policy,
                        fmt="o", ms=6, capsize=3)
        ax.set(title=title, xticks=positions,
               xticklabels=["C on C", "C on D", "D on D"], ylim=(0, 1.16), yticks=np.linspace(0, 1, 6))
        style(ax, percent=True)
    axes[0].set_ylabel("Correct dispatches")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.19, wspace=0.16)
    save(out, "04_scheme_c_d_comparison", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = read_json(args.run_dir / "metadata.json")["train_pairs"]
    training(args.run_dir, args.output, pairs)
    performance(args.output, read_json(args.run_dir / "summary.json"))
    paired(args.run_dir, args.output, pairs)
    compare_flows(args.output, read_json(args.run_dir / "comparison.json"))


if __name__ == "__main__":
    main()
