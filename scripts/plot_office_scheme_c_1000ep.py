"""Plot sampled training rewards and greedy held-out Scheme C results."""

import numpy as np

from scripts.office_markov_dynamics import policy_slug
from scripts.plot_office_markov_dynamics import COLORS, POLICIES


STRATA = ("overall", "first", "stay", "switch")


def plot_evidence(output, stage, fits, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def style(axis):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e1e5eb", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    def save(fig, name):
        fig.savefig(output / "plots" / name, dpi=160, facecolor="white")
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.3, 4.2), layout="constrained")
    window = 4 if stage == "smoke" else 20
    for policy, color in zip(POLICIES[:2], COLORS[:2], strict=True):
        curves = []
        for row in fits:
            if row["policy"] == policy:
                folder = output / "fits" / f"{policy_slug(policy)}--{row['path_seed']}"
                with np.load(folder / "rollout.npz", allow_pickle=False) as raw:
                    reward = raw["reward"].mean(axis=1)
                curves.append(np.convolve(reward, np.ones(window) / window, mode="valid"))
        values = np.stack(curves)
        x = np.arange(window, window + values.shape[1])
        axis.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.14)
        axis.plot(x, values.mean(axis=0), color=color, linewidth=1.7, label=policy)
    axis.set(title=f"Scheme C training reward · {stage}", xlabel="Training episode",
             ylabel=f"Correct dispatches · {window}-episode rolling mean", ylim=(0, 1.03))
    axis.legend(frameon=False, loc="lower right")
    style(axis)
    save(fig, "training-reward.png")

    fig, axis = plt.subplots(figsize=(8.3, 4.2), layout="constrained")
    strata_x = np.arange(len(STRATA))
    for j, (policy, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
        if policy in summary["policies"]:
            measures = summary["policies"][policy]
            rates = [measures[key]["mean"] for key in STRATA]
            errors = [measures[key]["sample_sd"] or 0 for key in STRATA]
        else:
            measures = summary["fixed"][policy]["pooled"]
            rates = [measures[key]["accuracy"] for key in STRATA]
            errors = None
        axis.errorbar(strata_x + (j - 1.5) * 0.15, rates, yerr=errors, fmt="o", capsize=3,
                      color=color, label=policy)
    axis.set(title=f"Scheme C final held-out accuracy · {stage}", ylabel="Correct dispatches",
             xticks=strata_x, xticklabels=("Overall", "First ticket", "Same category", "Category switch"),
             ylim=(-0.05, 1.08))
    axis.legend(frameon=False, loc="lower left", ncols=2)
    style(axis)
    save(fig, "algorithm-metrics.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained", sharey=True)
    pairs = sorted({(row["init_seed"], row["path_seed"]) for row in fits})
    for axis, metric, title in zip(axes, ("training_reward_rate", "overall", "switch"),
                                  ("Training reward", "Held-out overall", "Held-out switches"), strict=True):
        for j, (policy, color) in enumerate(zip(POLICIES[:2], COLORS[:2], strict=True)):
            rows = {(row["init_seed"], row["path_seed"]): row for row in fits if row["policy"] == policy}
            rates = [rows[pair][metric] if metric == "training_reward_rate"
                     else rows[pair]["heldout"]["pooled"][metric]["accuracy"] for pair in pairs]
            axis.scatter(np.arange(len(pairs)) + (j - 0.5) * 0.18, rates, color=color, label=policy, zorder=3)
        axis.set(title=title, xlabel="Initialization seed / path seed", xticks=np.arange(len(pairs)),
                 xticklabels=[f"{init} / {path}" for init, path in pairs], ylim=(0, 1.06))
        style(axis)
    axes[0].set_ylabel("Correct dispatches")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.suptitle(f"Scheme C paired runs · {stage}")
    save(fig, "seed-comparison.png")
